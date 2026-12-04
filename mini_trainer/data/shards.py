"""Sequential loading from indexed, uncompressed TAR shards (opt-in; an input directory holding ``manifest.json``).

A shard set is ``manifest.json`` plus, per shard, ``<name>.tar`` (uncompressed ustar, one member ``<key>.jpg`` per
sample, original encoded bytes) and ``<name>.parquet`` (one row per member in tar order: ``key``, ``offset`` of the
image bytes, ``size``, ``crc32``, and the manifest's ``label_columns``, finest rank first). Build sets with
``ShardWriter`` and check them with ``python -m mini_trainer.data.shards verify ROOT``.

Each epoch has one deterministic plan from ``(seed, epoch)``: shards are permuted, the concatenated sample stream is
cut into equal contiguous parts per rank, and each rank's part into per-worker parts of whole batches. Every sample
is therefore read at most once per epoch and resuming from an epoch boundary replays the same plan. Workers read
their shards sequentially and mix samples in a bounded buffer; the mixing across species comes from shuffling when
the set is built. Training drops only what equal batches on every rank require (fewer than ``world_size`` samples
plus one partial batch per rank); evaluation keeps every sample. Missing or corrupt data and labels outside the class
specification raise ``ShardError`` instead of skipping samples.

``virtual_epochs=V`` cuts each real epoch into ``V`` equal training epochs of one permuted stream, so a run of ``E``
real epochs is trained with ``epochs=E*V`` and checkpoints every ``1/V`` of a real epoch; the per-step schedule needs
no change, but epoch-denominated options (such as ``warmup_epochs``) count virtual epochs. Up to ``V - 1`` samples per
real epoch are left out so the parts are equal. Evaluation reads the same fixed first ``1/V`` of the split every time,
so its metrics stay comparable between virtual epochs; score the full split with prediction.

``extra`` (training only, opt-in) adds rows from outside the shard set, such as pseudo-labelled crops: a parquet with
``path`` (an image file, absolute or relative to the parquet's folder), the label columns of the manifest and an
integer ``weight``, the row's copies per real epoch. The copies are shuffled once and cut into chunks of
``extra_chunk`` samples, which join the epoch plan as small shards, so they mix into the stream like real shards.

``class_sampling_power=p`` (training only, opt-in; 0 keeps the plan above exactly) draws each real epoch's samples
with replacement, a sample of a class with ``n`` training samples in proportion to ``n ** -p`` (0.5: square-root
sampling; as the folder path's ``class_sampling_power``), the same number of draws as samples. The draw is made per
shard: ``(seed, real epoch)`` fixes how many draws each shard receives (multinomial in its total weight), and
``(seed, real epoch, shard)`` which of its samples they are (kept in shard order, repeats read once). These counts
replace the shard sizes in the epoch plan, so ranks, workers and virtual epochs take disjoint parts of one global draw
and a resumed epoch replays it. Not combined with ``extra``.

``draw_order="spread"`` (opt-in, with ``class_sampling_power``) keeps those draws but orders them as one uniform
permutation of the real epoch's whole draw, seeded by ``(seed, real epoch)``, instead of shard by shard: a repeated
sample's copies then land at independent points of the epoch, as with a global weighted sampler, rather than within
one worker's shuffle buffer (by default they are adjacent in their shard's draw and leave the buffer within about
two thousand of that worker's samples). Each worker reads its contiguous part of the permuted stream in consecutive
rounds of ``spread_round`` samples (default 16 buffers); within a round its rows are read grouped by shard (one index
read per shard and round) in a random order of shards, mixing in the same buffer, so only copies drawn into the same
worker and round stay close. Reads merge only rows less than ``read_gap`` bytes apart, so sparse rows are not
fetched with the unused bytes between them.

``label_columns`` (opt-in) names the manifest columns the class specification's ranks read, finest first, instead
of the manifest's first ones (for instance ``family`` to ``kingdom`` of a set labelled from species up).

``drop_unknown`` (opt-in) leaves out every row whose leaf label is not in the class specification, instead of raising:
a training split then draws only the other rows (it needs ``class_sampling_power``; a real epoch holds as many draws as
kept rows, and the left-out classes have weight 0), an evaluation split reads only the other rows (as ``positions``;
not with virtual epochs). Prediction (``with_keys``) keeps every row. A set without such rows is read exactly as without
the option. Higher ranks of a kept row must still be in the specification.

``positions`` (evaluation only, opt-in) reads a fixed subset of a split instead: sorted row numbers of the split's
shard stream (manifest order), cut into equal parts per rank and contiguous parts per worker, each sample read
individually (for instance a species-stratified sample of the training split scored in evaluation mode).

Pickling (spawned loader workers) leaves the large static state, the class maps above all, in a side file in the
temporary directory, written once per dataset and removed with it; the pickle holds its path. Each worker start then
writes kilobytes to the worker instead of megabytes it can read only after its imports, so workers start in parallel.

With ``MT_PHASE_TRACEBACK_SECONDS`` set (opt-in phase-start diagnostics, see ``mini_trainer.trainer``), each iteration
writes one stderr line per start-up event: iteration started, the plan (samples, reads and a digest of the rows in read
order, equal across a resume of the same epoch), first shard index read, shuffle buffer filled, first batch's samples
yielded, each with the wall time and the seconds since the iteration started; and one line when the iteration ends
(samples, index reads and their time, reads and bytes).
"""

import argparse
import hashlib
import json
import os
import pickle
import sys
import tarfile
import tempfile
import time
import weakref
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from mini_trainer import get_logger
from mini_trainer.utils import get_rank, get_world_size, phase_traceback_seconds

FORMAT, VERSION = "mt-shards", 1
_DRAW_TAG = 0x5A3D  # separates class-weighted draws from the plan's other random streams
_SPREAD_TAG = 0x5A3E  # the spread draw order's permutation
HEADER = 512
INDEX_COLUMNS = ("key", "offset", "size", "crc32")
SIDE_STATE = ("levels", "shards", "counts", "extra", "positions", "_class_weight", "_shard_weight", "_leaf")  # pickled by file


class _StartTrace:
    """Start-up timing lines of one worker's iteration (opt-in), one stderr line per event."""

    def __init__(self, split: str, epoch: int, rank: int, worker: int, num_workers: int):
        self.prefix = f"shard trace {split} epoch {epoch} rank {rank} worker {worker}/{num_workers} pid {os.getpid()}"
        self.start, self.index_read = time.monotonic(), False
        self.index_reads, self.index_seconds, self.reads, self.read_bytes = 0, 0.0, 0, 0
        self.line("iteration started")

    def line(self, event: str) -> None:
        now = time.time()
        stamp = f"{time.strftime('%H:%M:%S', time.localtime(now))}.{int(now % 1 * 1000):03d}"
        print(f"[{stamp}] {self.prefix}: {event} (+{time.monotonic() - self.start:.2f} s)", file=sys.stderr, flush=True)


class ShardError(RuntimeError):
    """A shard set is missing, inconsistent or corrupt."""


def _parquet():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError("Shard sets require the optional dependency: pyarrow. Install with `pip install mt-trainer[recommended]`.") from e
    return pa, pq


def is_shard_root(path: str | os.PathLike | None) -> bool:
    """Whether ``path`` is a directory holding a shard-set manifest."""
    return path is not None and os.path.isfile(os.path.join(path, "manifest.json"))


def load_manifest(root: str | os.PathLike) -> dict:
    """Read and validate ``root/manifest.json``."""
    path = os.path.join(root, "manifest.json")
    try:
        with open(path) as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ShardError(f"Cannot read shard manifest {path}: {e}") from e
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        raise ShardError(
            f"{path}: expected format {FORMAT!r} version {VERSION}, found {manifest.get('format')!r} {manifest.get('version')!r}."
        )
    for name, split in manifest["splits"].items():
        counted = sum(s["n_samples"] for s in split["shards"])
        if counted != split["n_samples"]:
            raise ShardError(f"{path}: split {name!r} declares {split['n_samples']} samples, its shards hold {counted}.")
    return manifest


def worker_range(
    low: int, high: int, *, rank: int, world: int, worker: int, num_workers: int, batch_size: int, drop_last: bool
) -> tuple[int, int]:
    """One worker's ``[begin, end)`` positions of the ``[low, high)`` part of an epoch's sample stream."""
    first, stop = rank_range(high - low, rank, world, batch_size, drop_last)
    first, stop = first + low, stop + low
    batches, partial = divmod(stop - first, batch_size)
    share, extra = divmod(batches, num_workers)
    begin = first + batch_size * (worker * share + min(worker, extra))
    end = begin + batch_size * (share + (worker < extra)) + (partial if worker == num_workers - 1 else 0)
    return begin, end


def epoch_plan(
    counts: list[int],
    *,
    epoch: int,
    seed: int,
    shuffle: bool,
    rank: int,
    world: int,
    worker: int,
    num_workers: int,
    batch_size: int,
    drop_last: bool,
    window: tuple[int, int] | None = None,
) -> list[tuple[int, int, int]]:
    """Return one worker's ``(shard, first, stop)`` segments for an epoch; see the module docstring.

    ``window`` restricts the plan to ``[low, high)`` of the epoch's permuted sample stream (a virtual epoch).
    """
    low, high = window if window is not None else (0, sum(counts))
    begin, end = worker_range(
        low, high, rank=rank, world=world, worker=worker, num_workers=num_workers, batch_size=batch_size, drop_last=drop_last
    )
    order = np.random.default_rng([seed, epoch]).permutation(len(counts)) if shuffle else np.arange(len(counts))
    segments, position = [], 0
    for shard in order.tolist():
        start, finish = max(begin, position), min(end, position + counts[shard])
        if start < finish:
            segments.append((shard, start - position, finish - position))
        position += counts[shard]
    return segments


class _SideFile(NamedTuple):
    path: str
    values: tuple
    pid: int
    remove: weakref.finalize


def _plan_digest(segments: list[tuple]) -> str:
    """Short digest of a worker's plan: each read's shard and rows (or row range), in read order."""
    digest = hashlib.blake2b(digest_size=8)
    for shard, *rows in segments:
        digest.update(np.int64(shard).tobytes())
        for part in rows:
            digest.update(np.asarray(part, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _remove_side_file(path: str, pid: int) -> None:
    if os.getpid() == pid:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def rank_range(total: int, rank: int, world: int, batch_size: int, drop_last: bool) -> tuple[int, int]:
    """The ``[first, stop)`` positions of one rank in the epoch's sample stream."""
    if not drop_last:
        return rank * total // world, (rank + 1) * total // world
    per_rank = total // world
    return rank * per_rank, rank * per_rank + per_rank // batch_size * batch_size


class ShardDataset(IterableDataset):
    """Samples of one split, as ``(image, label)``, streamed from a shard set; see the module docstring.

    ``reader`` decodes encoded bytes; ``cls2idx`` is flat or per rank (``{"0": {...}, ...}``). With ``multilabel``, the
    label holds one class index per rank of ``cls2idx``. With ``with_keys`` (prediction), samples are
    ``(image, raw label(s), key)``: labels stay the shard's own strings, so ground truth outside the vocabulary is kept.
    """

    def __init__(  # noqa: D107
        self,
        root: str | os.PathLike,
        split: str,
        reader: Callable[[bytes], torch.Tensor],
        cls2idx: dict,
        batch_size: int,
        *,
        train: bool,
        multilabel: bool = False,
        hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
        seed: int = 0,
        shuffle_buffer: int = 2048,
        read_chunk: int = 16 * 2**20,
        verify_crc: bool = True,
        virtual_epochs: int = 1,
        with_keys: bool = False,
        extra: str | os.PathLike | None = None,
        extra_chunk: int = 64,
        positions: np.ndarray | None = None,
        class_sampling_power: float = 0.0,
        draw_order: str = "shard",
        read_gap: int = 256 * 2**10,
        spread_round: int | None = None,
        label_columns: list[str] | tuple[str, ...] | None = None,
        drop_unknown: bool = False,
    ):
        if virtual_epochs < 1:
            raise ValueError(f"virtual_epochs must be at least 1, not {virtual_epochs}.")
        self.virtual_epochs, self.with_keys = virtual_epochs, with_keys
        self.root, self.split = os.fspath(root), split
        manifest = load_manifest(root)
        if split not in manifest["splits"]:
            raise ShardError(f"Shard set {root} has no split {split!r}; it has {sorted(manifest['splits'])}.")
        self.shards = manifest["splits"][split]["shards"]
        self.counts = [s["n_samples"] for s in self.shards]
        self.label_columns = manifest["label_columns"]
        if label_columns is not None:
            missing = [c for c in label_columns if c not in self.label_columns]
            if missing or not label_columns:
                raise ShardError(f"{root} has no label columns {missing or label_columns}; it has {self.label_columns}.")
            self.label_columns = list(label_columns)
        self.reader, self.hook, self.batch_size, self.multilabel = reader, hook, batch_size, multilabel
        self.train, self.seed, self.read_chunk, self.verify_crc = train, seed, read_chunk, verify_crc
        self.shuffle_buffer = shuffle_buffer if train else 0
        self.levels = [cls2idx[str(i)] for i in range(len(cls2idx))] if isinstance(next(iter(cls2idx.values())), dict) else [cls2idx]
        if len(self.levels) > len(self.label_columns):
            raise ShardError(f"The class specification has {len(self.levels)} ranks; {root} has labels for {len(self.label_columns)}.")
        self._rows = list(self.counts)  # rows per shard as stored (``counts`` holds the kept rows when rows are dropped)
        self._unknown, self.dropped, leaf = False, 0, None
        if drop_unknown and not with_keys:
            self._unknown = True  # leaf labels outside the specification read as -1 instead of raising
            leaf = [self._leaf_labels(shard) for shard in range(len(self.shards))]
            kept = [int((labels >= 0).sum()) for labels in leaf]
            self.dropped = sum(self.counts) - sum(kept)
            if self.dropped == 0:
                self._unknown = False
            elif train:
                if not class_sampling_power or extra is not None:
                    raise ValueError("Dropping unknown classes from a shard training split needs class_sampling_power and no extra rows.")
                self.counts = kept
            else:
                if positions is not None or virtual_epochs != 1:
                    raise ValueError("Dropping unknown classes from a shard evaluation split excludes positions and virtual epochs.")
                positions = np.flatnonzero(np.concatenate(leaf) >= 0)
        self.extra = None
        if extra is not None:
            if not train:
                raise ValueError("Extra rows are for training only.")
            self.extra = self._load_extra(extra, extra_chunk, seed)
            self.counts = self.counts + [len(chunk) for chunk in self.extra["chunks"]]
        self.rank, self.world, self.epoch = get_rank(), get_world_size(), 0
        self._trace: _StartTrace | None = None
        self.total_samples = sum(self.counts) // virtual_epochs  # samples of one pass of this loader
        first, stop = rank_range(self.total_samples, self.rank, self.world, batch_size, train)
        self._length = stop - first
        self.class_sampling_power = float(class_sampling_power or 0.0)
        self._class_weight = self._shard_weight = self._leaf = None
        if draw_order not in ("shard", "spread"):
            raise ValueError(f"draw_order must be 'shard' or 'spread', not {draw_order!r}.")
        if draw_order == "spread" and not self.class_sampling_power:
            raise ValueError("draw_order 'spread' orders class-weighted draws; it needs class_sampling_power.")
        self.draw_order, self.read_gap = draw_order, read_gap
        self.spread_round = spread_round or 16 * max(self.shuffle_buffer, 1)
        if self.class_sampling_power:
            if not train or self.extra is not None:
                raise ValueError("Class-weighted sampling applies to a training split without extra rows.")
            leaf = leaf or [self._leaf_labels(shard) for shard in range(len(self.shards))]
            every = np.concatenate(leaf)
            n = np.bincount(every[every >= 0], minlength=len(self.levels[0])).astype(np.float64)
            self._class_weight = np.where(n > 0, np.maximum(n, 1.0) ** -self.class_sampling_power, 0.0)
            if self._unknown:  # label -1 (left out) reads this weight 0
                self._class_weight = np.append(self._class_weight, 0.0)
            self._shard_weight = np.array([self._class_weight[labels].sum() for labels in leaf])
            if draw_order == "spread":  # every worker draws every shard's rows: keep the labels (side file)
                self._leaf = [labels.astype(np.int32) for labels in leaf]
        self.positions = None
        if positions is not None:
            if train or self.extra is not None or virtual_epochs != 1:
                raise ValueError("A fixed subset of positions is read in evaluation mode, without extra rows or virtual epochs.")
            self.positions = np.unique(np.asarray(positions, dtype=np.int64))
            if len(self.positions) and (self.positions[0] < 0 or self.positions[-1] >= sum(self._rows)):
                raise ShardError(f"Positions outside split {split!r} of {root} ({sum(self.counts):,} samples).")
            self.total_samples = len(self.positions)
            first, stop = rank_range(self.total_samples, self.rank, self.world, batch_size, False)
            self._length = stop - first
        if self.dropped and self.rank == 0:
            get_logger().info(
                f"Shards {split}: {self.dropped:,} of {sum(self._rows):,} samples have a leaf class outside the class "
                f"specification and are left out ({sum(self._rows) - self.dropped:,} kept)."
            )
        if train and self.rank == 0:
            get_logger().info(
                f"Shards {split}: {sum(self.counts):,} samples in {len(self.shards):,} shards, "
                f"{self.total_samples:,} per epoch ({virtual_epochs} virtual per real epoch); "
                f"{self._length * self.world:,} used per epoch "
                f"on {self.world} rank(s), {self.total_samples - self._length * self.world:,} dropped for equal batches."
            )
            if self.extra is not None:
                get_logger().info(
                    f"Shards {split}: {self.extra['copies']:,} of these are copies of {len(self.extra['paths']):,} extra rows "
                    f"from {extra} (weights {self.extra['weights'].min()}-{self.extra['weights'].max()})."
                )

    def _load_extra(self, path: str | os.PathLike, chunk: int, seed: int) -> dict:
        """Read the extra rows, map their labels and lay out their shuffled copies in chunks."""
        _, pq = _parquet()
        columns = ["path", *self.label_columns[: len(self.levels)], "weight"]
        try:
            table = pq.read_table(path, columns=columns).to_pydict()
        except Exception as e:
            raise ShardError(f"Cannot read extra rows {path} (columns {columns}): {e}") from e
        weights = np.asarray(table["weight"])
        if len(weights) == 0 or not np.issubdtype(weights.dtype, np.integer) or weights.min() < 1:
            raise ShardError(f"{path}: extra rows need integer weights of at least 1.")
        labels = np.empty((len(weights), len(self.levels)), dtype=np.int64)
        for level, (column, mapping) in enumerate(zip(self.label_columns, self.levels)):
            try:
                labels[:, level] = [mapping[str(v)] for v in table[column]]
            except KeyError as e:
                raise ShardError(f"{path}: label {e.args[0]!r} of {column} is not in the class specification.") from e
        folder = os.path.dirname(os.path.abspath(path))
        copies = np.random.default_rng([seed, 1]).permutation(np.repeat(np.arange(len(weights)), weights))
        return {
            "paths": [os.path.join(folder, p) for p in table["path"]],
            "labels": labels,
            "weights": weights,
            "copies": len(copies),
            "chunks": [copies[i : i + chunk] for i in range(0, len(copies), chunk)],
        }

    def __getstate__(self) -> dict:
        """The pickled state: the large static attributes (``SIDE_STATE``) are replaced by the path of a side file."""
        state = {k: v for k, v in self.__dict__.items() if k not in SIDE_STATE and k not in ("_side", "_trace")}
        state["_side_path"] = self._side_file()
        return state

    def __setstate__(self, state: dict) -> None:
        path = state.pop("_side_path", None)
        self.__dict__.update(state)
        self._trace = None
        if path is not None:
            try:
                with open(path, "rb") as f:
                    self.__dict__.update(pickle.load(f))
            except OSError as e:
                raise ShardError(f"Cannot read {path}, the side file of a pickled shard dataset of {self.root}: {e}") from e

    def _side_file(self) -> str:
        """Write the ``SIDE_STATE`` attributes to a temporary file once (again if one was replaced or the file is gone)."""
        values = tuple(getattr(self, k) for k in SIDE_STATE)
        side = self.__dict__.get("_side")
        if side is not None and side.pid == os.getpid() and all(a is b for a, b in zip(side.values, values)) and os.path.exists(side.path):
            return side.path
        if side is not None:
            side.remove()
        fd, path = tempfile.mkstemp(prefix="mt-shards-", suffix=".pkl")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(dict(zip(SIDE_STATE, values)), f, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            os.unlink(path)
            raise
        self._side = _SideFile(path, values, os.getpid(), weakref.finalize(self, _remove_side_file, path, os.getpid()))
        return path

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch whose plan the next iteration follows."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        info = get_worker_info()
        worker, num_workers = (info.id, info.num_workers) if info is not None else (0, 1)
        self._trace = None
        if phase_traceback_seconds() > 0:
            self._trace = _StartTrace(self.split, self.epoch, self.rank, worker, num_workers)
        samples = self._iter_positions(worker, num_workers) if self.positions is not None else self._iter_plan(worker, num_workers)
        if self._trace is None:
            yield from samples
            return
        for n, sample in enumerate(samples, 1):
            if n == self.batch_size:
                self._trace.line(f"first batch's {n} samples yielded")
            yield sample

    def _iter_plan(self, worker: int, num_workers: int) -> Iterator[tuple]:
        real_epoch, part = divmod(self.epoch, self.virtual_epochs) if self.train else (0, 0)
        counts, read = self.counts, self._read_segment
        window = (part * self.total_samples, (part + 1) * self.total_samples)
        if self._shard_weight is not None and self.draw_order == "spread":
            segments = self._spread_plan(
                real_epoch, window, worker, num_workers, rng=np.random.default_rng([self.seed, self.epoch, self.rank, worker, _SPREAD_TAG])
            )
            read = lambda shard, rows: self._read_rows(shard, rows, max_gap=self.read_gap)  # noqa: E731
            sizes = [len(rows) for _, rows in segments]
        else:
            if self._shard_weight is not None:
                counts = self.draw_counts(real_epoch).tolist()
                read = lambda shard, first, stop: self._read_draws(shard, first, stop, real_epoch, counts[shard])  # noqa: E731
            segments = epoch_plan(
                counts, epoch=real_epoch, seed=self.seed, shuffle=self.train, rank=self.rank, world=self.world,
                worker=worker, num_workers=num_workers, batch_size=self.batch_size, drop_last=self.train, window=window,
            )  # fmt: skip
            sizes = [stop - first for _, first, stop in segments]
        rng = np.random.default_rng([self.seed, self.epoch, self.rank, worker])
        if self.train and self.draw_order != "spread":  # spread: rounds keep their order (shards mixed within, below)
            order = rng.permutation(len(segments))
            segments, sizes = [segments[i] for i in order], [sizes[i] for i in order]
        if self._trace is not None:
            self._trace.line(f"plan: {sum(sizes):,} samples in {len(segments):,} shard reads, digest {_plan_digest(segments)}")
        expected, seen, buffer = sum(sizes), 0, []
        for segment in segments:
            for sample in read(*segment):
                if self.shuffle_buffer <= 1:
                    seen += 1
                    yield self._decode(sample)
                    continue
                buffer.append(sample)
                if len(buffer) >= self.shuffle_buffer:
                    if seen == 0 and self._trace is not None:
                        self._trace.line(f"shuffle buffer filled ({len(buffer)} samples)")
                    seen += 1
                    yield self._decode(self._pop(buffer, rng))
        while buffer:
            seen += 1
            yield self._decode(self._pop(buffer, rng))
        if seen != expected:
            raise ShardError(f"Worker {worker} of rank {self.rank} produced {seen} samples, its plan holds {expected}.")
        if self._trace is not None:
            t = self._trace
            t.line(
                f"iteration done: {seen:,} samples (plan {expected:,}), {t.index_reads:,} index reads in {t.index_seconds:.1f} s, "
                f"{t.reads:,} reads of {t.read_bytes / 1e9:.2f} GB"
            )

    def spread_stream(self, real_epoch: int) -> tuple[np.ndarray, np.ndarray]:
        """``(shard, row)`` of every draw of a real epoch, in the spread order (one uniform permutation)."""
        counts = self.draw_counts(real_epoch)
        draws = [self.shard_draws(s, real_epoch, int(k), {"labels": self._leaf[s][:, None]}) for s, k in enumerate(counts)]
        shard_of = np.repeat(np.arange(len(draws), dtype=np.int32), [len(d) for d in draws])
        rows = np.concatenate(draws).astype(np.int64) if draws else np.empty(0, dtype=np.int64)
        order = np.arange(len(rows), dtype=np.int64)
        np.random.default_rng([self.seed, real_epoch, _DRAW_TAG, _SPREAD_TAG]).shuffle(order)
        return shard_of[order], rows[order]

    def _spread_plan(
        self, real_epoch: int, window: tuple[int, int], worker: int, num_workers: int, rng: np.random.Generator | None = None
    ) -> list[tuple[int, np.ndarray]]:
        """One worker's ``(shard, sorted rows)`` groups, round by round of its contiguous part of the spread stream;
        within a round the shard groups come in ``rng``'s order (sorted by shard without one)."""
        begin, end = worker_range(*window, rank=self.rank, world=self.world, worker=worker, num_workers=num_workers,
                                  batch_size=self.batch_size, drop_last=self.train)  # fmt: skip
        shard_of, rows = self.spread_stream(real_epoch)
        shard_of, rows = shard_of[begin:end], rows[begin:end]
        groups = []
        for start in range(0, len(rows), self.spread_round):
            s, r = shard_of[start : start + self.spread_round], rows[start : start + self.spread_round]
            order = np.lexsort((r, s))
            s, r = s[order], r[order]
            cuts = np.flatnonzero(np.diff(s)) + 1
            round_groups = [(int(g[0]), x) for g, x in zip(np.split(s, cuts), np.split(r, cuts)) if len(x)]
            if rng is not None:
                round_groups = [round_groups[i] for i in rng.permutation(len(round_groups))]
            groups += round_groups
        return groups

    def _iter_positions(self, worker: int, num_workers: int) -> Iterator[tuple]:
        first, stop = rank_range(len(self.positions), self.rank, self.world, self.batch_size, False)
        mine = self.positions[first:stop]
        mine = mine[worker * len(mine) // num_workers : (worker + 1) * len(mine) // num_workers]
        starts = np.cumsum([0, *self._rows])
        shard_of = np.searchsorted(starts, mine, side="right") - 1
        for shard in np.unique(shard_of).tolist():
            for sample in self._read_rows(shard, mine[shard_of == shard] - starts[shard]):
                yield self._decode(sample)

    def draw_counts(self, real_epoch: int) -> np.ndarray:
        """Draws per shard in a real epoch of class-weighted sampling (multinomial in the shards' total weights)."""
        rng = np.random.default_rng([self.seed, real_epoch, _DRAW_TAG])
        return rng.multinomial(sum(self.counts), self._shard_weight / self._shard_weight.sum())

    def shard_draws(self, shard: int, real_epoch: int, k: int, index: dict | None = None) -> np.ndarray:
        """The ``k`` drawn rows of ``shard`` in a real epoch of class-weighted sampling, sorted (repeats adjacent)."""
        if k == 0:  # also a shard whose rows were all left out (total weight 0)
            return np.empty(0, dtype=np.int64)
        labels = self._leaf_labels(shard) if index is None else index["labels"][:, 0]
        weight = self._class_weight[labels]
        rng = np.random.default_rng([self.seed, real_epoch, _DRAW_TAG, shard])
        return np.sort(rng.choice(len(weight), size=k, replace=True, p=weight / weight.sum()))

    def _read_draws(self, shard: int, first: int, stop: int, real_epoch: int, k: int) -> Iterator[tuple]:
        index = self._index(shard)
        yield from self._read_rows(shard, self.shard_draws(shard, real_epoch, k, index)[first:stop], index)

    def _read_rows(self, shard: int, rows: np.ndarray, index: dict | None = None, max_gap: int | None = None) -> Iterator[tuple]:
        """Samples at sorted ``rows`` of one shard (repeats yielded again), reading nearby rows in shared chunks.

        ``max_gap`` (bytes, optional) also ends a chunk where the next row starts that far past the previous one's end.
        """
        index = self._index(shard) if index is None else index
        offsets, sizes = index["offset"], index["size"]
        rows = np.asarray(rows, dtype=np.int64).tolist()
        fd, path = self._open(shard)
        try:
            i = 0
            while i < len(rows):
                base, j = offsets[rows[i]] - HEADER, i + 1
                while j < len(rows) and offsets[rows[j]] + sizes[rows[j]] - base <= self.read_chunk:
                    if max_gap is not None and offsets[rows[j]] - (offsets[rows[j - 1]] + sizes[rows[j - 1]]) > max_gap:
                        break
                    j += 1
                length = offsets[rows[j - 1]] + sizes[rows[j - 1]] - base
                try:
                    chunk = os.pread(fd, length, base)
                except OSError as e:
                    raise ShardError(f"Cannot read {length} bytes at {base} of {path}: {e}") from e
                if len(chunk) != length:
                    raise ShardError(f"{path}: short read at byte {base} ({len(chunk)} of {length}).")
                if self._trace is not None:
                    self._trace.reads += 1
                    self._trace.read_bytes += length
                view = memoryview(chunk)
                for r in rows[i:j]:
                    yield self._sample(view, base, index, r, path), index["labels"][r], index["key"][r], path
                i = j
        finally:
            os.close(fd)

    def _leaf_labels(self, shard: int) -> np.ndarray:
        """Leaf (level-0) class indices of one shard's samples, read from its index's first label column only."""
        _, pq = _parquet()
        path = os.path.join(self.root, f"{self.shards[shard]['name']}.parquet")
        column, mapping = self.label_columns[0], self.levels[0]
        try:
            encoded = pq.read_table(path, columns=[column]).column(column).combine_chunks().dictionary_encode()
        except Exception as e:
            raise ShardError(f"Cannot read shard index {path}: {e}") from e
        try:
            lookup = (lambda v: mapping.get(v, -1)) if self._unknown else mapping.__getitem__
            classes = np.array([lookup(str(v)) for v in encoded.dictionary.to_pylist()], dtype=np.int64)
        except KeyError as e:
            raise ShardError(f"{path}: label {e.args[0]!r} of {column} is not in the class specification.") from e
        return classes[encoded.indices.to_numpy(zero_copy_only=False)] if len(classes) else np.empty(0, dtype=np.int64)

    def split_labels(self, level: int = 0) -> np.ndarray:
        """Class indices at ``level`` of every sample of the split, in shard-stream order (extra rows excluded)."""
        if level == 0:
            parts = [self._leaf_labels(shard) for shard in range(len(self.shards))]
            return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        _, pq = _parquet()
        column, mapping, parts = self.label_columns[level], self.levels[level], []
        for shard in self.shards:
            path = os.path.join(self.root, f"{shard['name']}.parquet")
            try:
                values = pq.read_table(path, columns=[column]).column(column).to_pylist()
            except Exception as e:
                raise ShardError(f"Cannot read shard index {path}: {e}") from e
            lookup = (lambda v, m=mapping: m.get(v, -1)) if self._unknown else mapping.__getitem__
            try:
                parts.append(np.fromiter((lookup(str(v)) for v in values), dtype=np.int64, count=len(values)))
            except KeyError as e:
                raise ShardError(f"{path}: label {e.args[0]!r} of {column} is not in the class specification.") from e
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    @staticmethod
    def _pop(buffer: list, rng: np.random.Generator):
        i = int(rng.integers(len(buffer)))
        buffer[i], buffer[-1] = buffer[-1], buffer[i]
        return buffer.pop()

    def _decode(self, sample: tuple[bytes, np.ndarray, str, str]) -> tuple:
        data, label, key, name = sample
        try:
            image = self.reader(data)
        except Exception as e:
            raise ShardError(f"Cannot decode sample {key!r} of shard {name}: {e}") from e
        if self.hook is not None:
            image = self.hook(image)
        if self.with_keys:
            return image, label if self.multilabel else label[0], key
        if self._unknown and label[0] < 0:
            raise ShardError(f"Sample {key!r} of shard {name} has a left-out class but was read.")
        return image, torch.as_tensor(label if self.multilabel else label[0], dtype=torch.long)

    def _index(self, position: int) -> dict:
        """Load and validate the sidecar index of one shard (the first one timed under the opt-in start trace)."""
        if self._trace is None:
            return self._read_index(position)
        started = time.monotonic()
        index = self._read_index(position)
        elapsed = time.monotonic() - started
        self._trace.index_reads += 1
        self._trace.index_seconds += elapsed
        if not self._trace.index_read:
            self._trace.index_read = True
            self._trace.line(f"first shard index ({self.shards[position]['name']}) read in {elapsed:.2f} s")
        return index

    def _read_index(self, position: int) -> dict:
        _, pq = _parquet()
        shard = self.shards[position]
        path = os.path.join(self.root, f"{shard['name']}.parquet")
        wanted = [*INDEX_COLUMNS, *self.label_columns[: len(self.levels)]]
        try:
            table = pq.read_table(path, columns=wanted)
        except Exception as e:
            raise ShardError(f"Cannot read shard index {path}: {e}") from e
        if table.num_rows != shard["n_samples"]:
            raise ShardError(f"{path}: {table.num_rows} rows, the manifest declares {shard['n_samples']}.")
        columns = table.to_pydict()
        if self.with_keys:
            raw = zip(*([str(v) for v in columns[c]] for c in self.label_columns[: len(self.levels)]))
            return {**{k: columns[k] for k in INDEX_COLUMNS}, "labels": list(raw)}
        labels = np.empty((table.num_rows, len(self.levels)), dtype=np.int64)
        for level, (column, mapping) in enumerate(zip(self.label_columns, self.levels)):
            try:
                labels[:, level] = [mapping[str(v)] for v in columns[column]]
            except KeyError as e:
                if not self._unknown:
                    raise ShardError(f"{path}: label {e.args[0]!r} of {column} is not in the class specification.") from e
                labels[:, level] = [mapping.get(str(v), -1) for v in columns[column]]  # left-out rows (never read)
        if self._unknown:
            bad = (labels[:, 0] >= 0) & (labels < 0).any(axis=1)
            if bad.any():
                row = int(np.flatnonzero(bad)[0])
                raise ShardError(f"{path}: row {row} has a known leaf class and higher ranks outside the class specification.")
        return {**{k: columns[k] for k in INDEX_COLUMNS}, "labels": labels}

    def _open(self, position: int) -> tuple[int, str]:
        shard = self.shards[position]
        path = os.path.join(self.root, f"{shard['name']}.tar")
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError as e:
            raise ShardError(f"Cannot open shard {path}: {e}") from e
        size = os.fstat(fd).st_size
        if size != shard["tar_bytes"]:
            os.close(fd)
            raise ShardError(f"{path}: {size} bytes, the manifest declares {shard['tar_bytes']}.")
        return fd, path

    def _sample(self, view: memoryview, base: int, index: dict, i: int, path: str) -> bytes:
        """Return one sample's bytes from a chunk starting at file offset ``base``, after checking its header and CRC."""
        key, offset, size = index["key"][i], index["offset"][i], index["size"][i]
        start = offset - base
        header = bytes(view[start - HEADER : start])
        if (
            header[257:262] != b"ustar"
            or header[:100].split(b"\0", 1)[0].decode(errors="replace") != f"{key}.jpg"
            or int(header[124:136].split(b"\0", 1)[0].strip() or b"0", 8) != size
        ):
            raise ShardError(f"{path}: the tar header at byte {offset - HEADER} does not match sample {key!r}.")
        data = bytes(view[start : start + size])
        if self.verify_crc and zlib.crc32(data) != index["crc32"][i]:
            raise ShardError(f"{path}: CRC mismatch for sample {key!r} at byte {offset}.")
        return data

    def _read_segment(self, position: int, first: int, stop: int) -> Iterator[tuple[bytes, np.ndarray, str, str]]:
        if position >= len(self.shards):
            yield from self._read_extra(self.extra["chunks"][position - len(self.shards)][first:stop])
            return
        index = self._index(position)
        offsets, sizes = index["offset"], index["size"]
        fd, path = self._open(position)
        try:
            i = first
            while i < stop:
                base, j = offsets[i] - HEADER, i + 1
                while j < stop and offsets[j] + sizes[j] - base <= self.read_chunk:
                    j += 1
                length = offsets[j - 1] + sizes[j - 1] - base
                try:
                    chunk = os.pread(fd, length, base)
                except OSError as e:
                    raise ShardError(f"Cannot read {length} bytes at {base} of {path}: {e}") from e
                if len(chunk) != length:
                    raise ShardError(f"{path}: short read at byte {base} ({len(chunk)} of {length}).")
                if self._trace is not None:
                    self._trace.reads += 1
                    self._trace.read_bytes += length
                view = memoryview(chunk)
                for k in range(i, j):
                    yield self._sample(view, base, index, k, path), index["labels"][k], index["key"][k], path
                i = j
        finally:
            os.close(fd)

    def _read_extra(self, rows: np.ndarray) -> Iterator[tuple[bytes, np.ndarray, str, str]]:
        for row in rows.tolist():
            path = self.extra["paths"][row]
            try:
                with open(path, "rb") as f:
                    data = f.read()
            except OSError as e:
                raise ShardError(f"Cannot read extra image {path}: {e}") from e
            yield data, self.extra["labels"][row], f"extra/{row}", path

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Random access in shard order, for inspection (e.g. the augmentation preview); training iterates."""
        position = int(np.searchsorted(np.cumsum(self._rows), i, side="right"))
        first = i - sum(self._rows[:position])
        return self._decode(next(self._read_segment(position, first, first + 1)))


def collate_with_keys(samples: list[tuple]) -> tuple[torch.Tensor, list, list[str]]:
    """Batch ``with_keys`` samples: stacked images, raw labels and keys as lists."""
    images, labels, keys = zip(*samples)
    return torch.stack(images), list(labels), list(keys)


class ShardWriter:
    """Write one split of a shard set: call ``add`` per sample in the final (already shuffled) order, then ``close``."""

    def __init__(self, root: str | os.PathLike, split: str, label_columns: list[str], max_bytes: int = 2**30):  # noqa: D107
        self.root, self.split, self.label_columns, self.max_bytes = Path(root), split, label_columns, max_bytes
        (self.root / split).mkdir(parents=True, exist_ok=True)
        self.shards: list[dict] = []
        self._start()

    def _start(self) -> None:
        self.name = f"{self.split}/{len(self.shards):06d}"
        self.partial = self.root / f"{self.name}.tar.partial"
        self.tar = open(self.partial, "wb")
        self.rows: dict[str, list] = {c: [] for c in (*INDEX_COLUMNS, *self.label_columns)}
        self.position, self.digest = 0, hashlib.sha256()

    def _write(self, data: bytes) -> None:
        self.tar.write(data)
        self.digest.update(data)
        self.position += len(data)

    def add(self, key: str, data: bytes, labels: dict[str, str]) -> None:
        """Append one sample; ``labels`` maps every label column to its value."""
        info = tarfile.TarInfo(f"{key}.jpg")
        info.size = len(data)
        self._write(info.tobuf(format=tarfile.USTAR_FORMAT))
        self.rows["key"].append(key)
        self.rows["offset"].append(self.position)
        self.rows["size"].append(len(data))
        self.rows["crc32"].append(zlib.crc32(data))
        for column in self.label_columns:
            self.rows[column].append(str(labels[column]))
        self._write(data + b"\0" * (-len(data) % HEADER))
        if self.position >= self.max_bytes:
            self._finish()
            self._start()

    def _finish(self) -> None:
        pa, pq = _parquet()
        self._write(b"\0" * (2 * HEADER))
        self.tar.close()
        table = pa.table(self.rows)
        partial_index = self.root / f"{self.name}.parquet.partial"
        pq.write_table(table, partial_index)
        os.replace(partial_index, self.root / f"{self.name}.parquet")
        os.replace(self.partial, self.root / f"{self.name}.tar")
        self.shards.append({"name": self.name, "n_samples": table.num_rows, "tar_bytes": self.position, "sha256": self.digest.hexdigest()})

    def close(self) -> dict:
        """Finish the last shard and return this split's manifest entry."""
        if self.rows["key"]:
            self._finish()
        else:
            self.tar.close()
            self.partial.unlink()
        return {"n_samples": sum(s["n_samples"] for s in self.shards), "shards": self.shards}


def write_manifest(root: str | os.PathLike, splits: dict[str, dict], label_columns: list[str], source: dict | None = None) -> None:
    """Publish a complete shard set atomically: the manifest appears only after every shard exists."""
    path = os.path.join(root, "manifest.json")
    with open(f"{path}.partial", "w") as f:
        json.dump(
            {"format": FORMAT, "version": VERSION, "source": source or {}, "label_columns": label_columns, "splits": splits}, f, indent=1
        )
    os.replace(f"{path}.partial", path)


def verify(root: str | os.PathLike, full: bool = False) -> int:
    """Check a shard set and return its sample count; ``full`` also reads every sample (header, CRC) and SHA-256."""
    manifest = load_manifest(root)
    total = 0
    for split, entry in manifest["splits"].items():
        dataset = ShardDataset(root, split, lambda data: torch.empty(0), {"0": _IdentityClasses()}, 1, train=False)
        for position, shard in enumerate(entry["shards"]):
            fd, path = dataset._open(position)
            os.close(fd)
            if full:
                if sum(1 for _ in dataset._read_segment(position, 0, shard["n_samples"])) != shard["n_samples"]:
                    raise ShardError(f"{path}: wrong sample count.")
                digest = hashlib.sha256()
                with open(path, "rb") as f:
                    while chunk := f.read(2**24):
                        digest.update(chunk)
                if digest.hexdigest() != shard["sha256"]:
                    raise ShardError(f"{path}: SHA-256 mismatch.")
            else:
                dataset._index(position)
            total += shard["n_samples"]
    return total


class _IdentityClasses(dict):
    """A class map accepting every label, for verification without a class specification."""

    def __missing__(self, key):
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check a shard set.")
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("root")
    parser.add_argument("--full", action="store_true", help="Read every sample and hash every tar.")
    args = parser.parse_args()
    print(f"{args.root}: {verify(args.root, full=args.full):,} samples OK")
