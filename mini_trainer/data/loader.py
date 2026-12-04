from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler, default_collate
from torch.utils.data.distributed import DistributedSampler

from mini_trainer import get_logger
from mini_trainer.utils import is_dist_avail_and_initialized

from ._prefetch import CUDAPrefetchLoader
from ._workers import _default_worker_count
from .augmentation import sample_augmentation as make_sample_augmentation
from .io import (
    CACHE_MODE,
    LazyDataset,
    SquareCropReader,
    WeightedEpochSampler,
    _DirectBatchIndices,
    _FetchedBatch,
    class_sampling_weights,
    guess_cache_mode,
    make_read_and_resize_fn,
)
from .shards import ShardDataset, collate_with_keys


def _normalize_resize_size(resize_size, *, error_suffix=""):
    if isinstance(resize_size, int):
        resize_size = (resize_size, resize_size)
    if not (isinstance(resize_size, (tuple, list)) and len(resize_size) == 2 and all(isinstance(x, int) for x in resize_size)):
        raise TypeError(
            f"Invalid resize size passed, found {resize_size}, but expected an integer or a tuple of two integers{error_suffix}"
        )
    return resize_size


def label_to_tensor(label: int | list[int] | tuple[int, ...] | np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert label input to a LongTensor."""
    if isinstance(label, (int, tuple, list)):
        return torch.tensor(label, dtype=torch.long)
    if isinstance(label, np.ndarray):
        return torch.from_numpy(label).clone().long()
    return torch.as_tensor(label).long()


class PathLabelProcessor:
    """Processor to load images and preprocess labels, suitable for pickling in spawn context."""

    def __init__(self, reader: Callable[[str], torch.Tensor], hook: Callable[[torch.Tensor], torch.Tensor] | None, multilabel: bool):
        self.reader = reader
        self.hook = hook
        self.multilabel = multilabel

    def __call__(self, path_label: tuple[str, int | list[int] | np.ndarray | torch.Tensor]):
        path, label = path_label
        label = label_to_tensor(label)
        if not self.multilabel and label.numel() > 1:
            label = label[0]
        label = label.detach().cpu().clone().long()
        image = self.reader(path)
        if self.hook is not None:
            image = self.hook(image)
        return image, label


class HookedReader:
    """Reader wrapper to apply a hook, suitable for pickling in spawn context."""

    def __init__(self, reader: Callable[[str], torch.Tensor], hook: Callable[[torch.Tensor], torch.Tensor]):
        self.reader = reader
        self.hook = hook

    def __call__(self, x: str) -> torch.Tensor:
        return self.hook(self.reader(x))


class _DirectBatchSampler(BatchSampler):
    """Retain normal sampling while requesting stacked batches from LazyDataset."""

    def __iter__(self):
        for indices in super().__iter__():
            yield _DirectBatchIndices(indices)


def _collate_batch(samples):
    if isinstance(samples, _FetchedBatch):
        # Match default_collate's tuple-to-list convention for (image, label).
        return list(samples.data) if isinstance(samples.data, tuple) else samples.data
    return default_collate(samples)


def get_dataloader(  # noqa: D103
    dataset: torch.utils.data.Dataset,
    mode: str,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    device: torch.device,
    *,
    cuda_prefetch: bool = False,
    prefetch_factor: int | None = None,
    multiprocessing_context: str | None = None,
    sampler: torch.utils.data.Sampler | None = None,
):
    """Build a loader over ``dataset``; ``sampler`` replaces the default (distributed) sampler when given."""
    assert isinstance(mode, str)
    if mode.strip().lower() == "train":
        shuffle = drop_last = True
    else:
        shuffle = drop_last = False

    if is_dist_avail_and_initialized():
        base_sampler = DistributedSampler(dataset, shuffle=shuffle) if sampler is None else sampler
        # Use spawn in DDP to avoid CUDA context inheritance crashes
        mp_context = "spawn" if num_workers > 0 else None
    else:
        base_sampler = sampler if sampler is not None else RandomSampler(dataset) if shuffle else SequentialSampler(dataset)  # type: ignore
        mp_context = None

    if num_workers > 0 and multiprocessing_context is not None:
        mp_context = multiprocessing_context

    sampler_cls = _DirectBatchSampler if getattr(dataset, "_supports_direct_batches", False) else BatchSampler
    sampler = sampler_cls(base_sampler, batch_size=batch_size, drop_last=drop_last)

    loader_cls = CUDAPrefetchLoader if cuda_prefetch else DataLoader
    transfer_kwargs = {"device": device} if cuda_prefetch else {}
    return loader_cls(
        dataset,
        **transfer_kwargs,
        batch_sampler=sampler,
        collate_fn=_collate_batch,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        multiprocessing_context=mp_context,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )


def get_dataset_dataloader(  # noqa: D103
    *metadata: dict,
    resize_size: int | tuple[int, int],
    modes: tuple[str, ...] = ("train", "val"),
    batch_size: int = 16,
    num_workers: int | None = None,
    subsample: int | None = None,
    resample: bool | str = False,  # Enable with: "ilog1p",
    device: torch.device | str = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    cache: CACHE_MODE | str | int | None = None,
    cache_workers: int | None = None,
    multilabel: bool = False,
    cuda_prefetch: bool = False,
    prefetch_factor: int | None = None,
    multiprocessing_context: str | None = None,
    hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
    resize_method: str = "squash",
    read_size: int | None = None,
    class_sampling_power: float = 0.0,
    sampling_weights: str | None = None,
    sampling_seed: int | None = None,
    sample_augmentation: str | None = None,
):
    """Build one dataset and loader per metadata split.

    ``resize_method="squash"`` (default) resizes whole images to ``resize_size`` with nearest
    sampling. ``"crop"`` reads the largest square at ``read_size`` (default: ``resize_size``) with PIL
    bilinear filtering, at a random offset for training and centred otherwise; the model preprocessing
    is then expected to resample to the model size. Random crops cannot be cached.

    ``class_sampling_power`` (> 0) and/or ``sampling_weights`` (the name of a per-row weight column
    in the training metadata) replace uniform shuffling of the training split with
    ``WeightedEpochSampler``: one draw per training row per epoch, with replacement, with probability
    proportional to ``weight * count(leaf class) ** -class_sampling_power``.

    ``sample_augmentation`` (opt-in, e.g. ``"trivialwide"``; see ``mini_trainer.data.sample_augmentation``)
    transforms every decoded training image in the loader workers; other splits are read unchanged. Augmented
    reads cannot be cached.
    """
    resize_size = _normalize_resize_size(resize_size, error_suffix=".")
    if isinstance(device, str):
        device = torch.device(device)
    if cuda_prefetch and device.type != "cuda":
        raise ValueError("CUDA batch prefetch requires a CUDA target device.")

    if len(metadata) != len(modes):
        raise ValueError(f"Number of supplied datasets: {len(metadata)} and modes: {len(modes)} do not match!")

    log = get_logger()
    log.info(f"Building datasets with image size {resize_size}")
    if subsample is not None and subsample > 1:
        metadata = tuple([{k: v[::subsample] for k, v in md.items()} for md in metadata])

    dataset_shape = list((sum(len(md["path"]) for md in metadata), *resize_size, 3))
    cache = CACHE_MODE(cache)
    if cache is CACHE_MODE.GUESS:
        cache = guess_cache_mode(dataset_shape, dtype)

    readers = _make_readers(modes, resize_size, resize_method, read_size, sample_augmentation, cache)

    if cache is CACHE_MODE.CUDA:
        # When the entire dataset is preloaded there is no need to use multiprocessing for dataloading
        num_workers = 0
    elif num_workers is None:
        num_workers = _default_worker_count(16)

    datasets, samplers = [], []
    for mode, data in zip(modes, metadata):
        train = mode.strip().lower() == "train"
        if train and resample:
            raise NotImplementedError("Resampling is currently not supported.")
        dset = LazyDataset(
            func=PathLabelProcessor(readers[mode], hook, multilabel),
            items=(data["path"], data["class"]),
            cache=cache,
            cache_workers=cache_workers,
            pin_batches=device.type == "cuda" and cache is CACHE_MODE.CPU and num_workers == 0,
        )
        datasets.append(dset)
        weighted = train and (class_sampling_power or sampling_weights is not None)
        samplers.append(_weighted_sampler(data, class_sampling_power, sampling_weights, sampling_seed) if weighted else None)

    # Main-process CPU cache gathers are already pinned. Decoded and worker
    # batches are pinned by DataLoader before asynchronous H2D.
    pin_memory = device.type == "cuda" and cache is not CACHE_MODE.CUDA
    loaders = [
        get_dataloader(
            dataset,
            mode,
            batch_size,
            num_workers,
            pin_memory,
            device,
            cuda_prefetch=cuda_prefetch and cache is not CACHE_MODE.CUDA,
            prefetch_factor=prefetch_factor,
            multiprocessing_context=multiprocessing_context,
            sampler=sampler,
        )
        for mode, dataset, sampler in zip(modes, datasets, samplers)
    ]

    return datasets, loaders


def _make_readers(modes, resize_size, resize_method, read_size, sample_augmentation, cache) -> dict[str, Callable]:
    """One image reader per split, accepting a path or encoded bytes."""
    if resize_method == "squash":
        reader = make_read_and_resize_fn(resize_size, torch.device("cpu"), torch.uint8)
        readers = {mode: reader for mode in modes}
    elif resize_method == "crop":
        if cache is not CACHE_MODE.NONE:
            raise ValueError("Square-crop reading draws a new crop every epoch; it cannot be combined with dataset caching.")
        side = _square_read_size(resize_size, read_size)
        readers = {mode: SquareCropReader(side, train=mode.strip().lower() == "train") for mode in modes}
    else:
        raise ValueError(f'Unknown resize_method {resize_method!r}; expected "squash" or "crop".')

    if sample_augmentation:
        if cache is not CACHE_MODE.NONE:
            raise ValueError("Per-sample augmentation draws anew on every read; it cannot be combined with dataset caching.")
        transform = make_sample_augmentation(sample_augmentation)
        readers = {mode: AugmentedReader(r, transform) if mode.strip().lower() == "train" else r for mode, r in readers.items()}
    return readers


def get_shard_dataloaders(  # noqa: D103
    root: str,
    cls2idx: dict,
    resize_size: int | tuple[int, int],
    modes: tuple[str, ...] = ("train", "val"),
    batch_size: int = 16,
    num_workers: int | None = None,
    device: torch.device | str = torch.device("cpu"),
    multilabel: bool = False,
    cuda_prefetch: bool = False,
    prefetch_factor: int | None = None,
    multiprocessing_context: str | None = None,
    hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
    resize_method: str = "squash",
    read_size: int | None = None,
    sample_augmentation: str | None = None,
    shard_seed: int = 0,
    shard_shuffle_buffer: int = 2048,
    shard_virtual_epochs: int = 1,
    shard_extra: str | None = None,
    with_keys: bool = False,
    class_sampling_power: float = 0.0,
    shard_draw_order: str = "shard",
    shard_label_columns: list[str] | None = None,
    drop_unknown_classes: bool = False,
):
    """Build one streaming loader per split of a shard set (``mini_trainer.data.shards``).

    Workers restart each epoch so they receive the epoch's plan; that costs seconds against an epoch of hours.
    ``shard_extra`` adds weighted rows from outside the set to the training split (``ShardDataset``'s ``extra``).
    ``class_sampling_power`` (opt-in) draws the training split's samples in proportion to ``count(class) ** -power``;
    ``shard_draw_order="spread"`` (opt-in) orders those draws as one uniform permutation of the epoch (``ShardDataset``).
    ``shard_label_columns`` (opt-in) names the manifest columns the class specification's ranks read, finest first;
    ``drop_unknown_classes`` (opt-in) leaves out rows whose leaf class is not in the specification, except in prediction
    (``ShardDataset``'s ``label_columns`` and ``drop_unknown``).
    """
    resize_size = _normalize_resize_size(resize_size, error_suffix=".")
    device = torch.device(device) if isinstance(device, str) else device
    if cuda_prefetch and device.type != "cuda":
        raise ValueError("CUDA batch prefetch requires a CUDA target device.")
    readers = _make_readers(modes, resize_size, resize_method, read_size, sample_augmentation, CACHE_MODE.NONE)
    num_workers = _default_worker_count(16) if num_workers is None else num_workers
    context = "spawn" if is_dist_avail_and_initialized() and num_workers > 0 else None
    context = multiprocessing_context if num_workers > 0 and multiprocessing_context is not None else context
    loaders = []
    for mode in modes:
        train = mode.strip().lower() == "train" and not with_keys
        dataset = ShardDataset(
            root,
            mode,
            readers[mode],
            cls2idx,
            batch_size,
            train=train,
            multilabel=multilabel,
            hook=hook,
            seed=shard_seed,
            shuffle_buffer=shard_shuffle_buffer,
            virtual_epochs=shard_virtual_epochs,
            with_keys=with_keys,
            extra=shard_extra if train else None,
            **({"class_sampling_power": class_sampling_power} if train and class_sampling_power else {}),
            **({"draw_order": shard_draw_order} if train and shard_draw_order != "shard" else {}),
            **({"label_columns": shard_label_columns} if shard_label_columns is not None else {}),
            **({"drop_unknown": True} if drop_unknown_classes and not with_keys else {}),
        )
        loader_cls = CUDAPrefetchLoader if cuda_prefetch else DataLoader
        loaders.append(
            loader_cls(
                dataset,
                **({"device": device} if cuda_prefetch else {}),
                batch_size=batch_size,
                drop_last=train,
                num_workers=num_workers,
                pin_memory=device.type == "cuda",
                multiprocessing_context=context,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                **({"collate_fn": collate_with_keys} if with_keys else {}),
            )
        )
    return loaders


def training_leaf_labels(dataset: torch.utils.data.Dataset) -> np.ndarray:
    """Leaf (level-0) class index of every training row of a folder/parquet dataset or a shard split (extra rows excluded)."""
    if isinstance(dataset, ShardDataset):
        return dataset.split_labels(0)
    if isinstance(dataset, LazyDataset):
        classes = dataset.items[1]
        leaf = (
            classes[:, 0] if classes.ndim == 2 else np.asarray([c[0] if isinstance(c, (list, tuple, np.ndarray)) else c for c in classes])
        )
        return np.asarray(leaf, dtype=np.int64)
    raise TypeError(f"Training-frequency monitoring supports folder/parquet and shard datasets, not {type(dataset).__name__}.")


def stratified_rows(labels: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    """Sorted rows holding up to ``per_class`` rows of every class in ``labels``, drawn without replacement (seeded)."""
    if per_class < 1:
        raise ValueError(f"per_class must be at least 1, not {per_class}.")
    order = np.random.default_rng(seed).permutation(len(labels))
    shuffled = labels[order]
    by_class = np.argsort(shuffled, kind="stable")
    sorted_labels = shuffled[by_class]
    first = np.searchsorted(sorted_labels, sorted_labels, side="left")
    rank_in_class = np.arange(len(sorted_labels)) - first
    return np.sort(order[by_class[rank_in_class < per_class]])


def get_fit_sample_dataloader(
    train_dataset: torch.utils.data.Dataset,
    val_dataset: torch.utils.data.Dataset,
    rows: np.ndarray,
    batch_size: int,
    num_workers: int | None,
    device: torch.device,
    multiprocessing_context: str | None = None,
) -> DataLoader:
    """A loader over ``rows`` of the training data read as evaluation reads (the validation reader: no augmentation,
    centred crops). Folder/parquet sets reuse the validation dataset's processor; shard sets read the rows in place."""
    num_workers = _default_worker_count(16) if num_workers is None else num_workers
    if isinstance(train_dataset, ShardDataset):
        levels = train_dataset.levels
        dataset = ShardDataset(
            train_dataset.root,
            train_dataset.split,
            val_dataset.reader,
            {str(i): level for i, level in enumerate(levels)} if len(levels) > 1 else levels[0],
            batch_size,
            train=False,
            multilabel=train_dataset.multilabel,
            hook=val_dataset.hook,
            read_chunk=train_dataset.read_chunk,
            verify_crc=train_dataset.verify_crc,
            positions=rows,
        )
        context = "spawn" if is_dist_avail_and_initialized() and num_workers > 0 else None
        context = multiprocessing_context if num_workers > 0 and multiprocessing_context is not None else context
        return DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            multiprocessing_context=context,
        )
    if isinstance(train_dataset, LazyDataset) and isinstance(val_dataset, LazyDataset):
        dataset = LazyDataset(func=val_dataset.func, items=tuple(seq[rows] for seq in train_dataset.items))
        return get_dataloader(
            dataset, "val", batch_size, num_workers, device.type == "cuda", device, multiprocessing_context=multiprocessing_context
        )
    raise TypeError(f"Training-sample scoring supports folder/parquet and shard datasets, not {type(train_dataset).__name__}.")


class AugmentedReader:
    """A reader followed by a per-sample transform of its uint8 ``[C, H, W]`` output (picklable for workers)."""

    def __init__(self, reader: Callable, transform: Callable[[torch.Tensor], torch.Tensor]):  # noqa: D107
        self.reader, self.transform = reader, transform

    def __call__(self, path):
        return self.transform(self.reader(path))


def _square_read_size(resize_size: tuple[int, int], read_size: int | None) -> int:
    if read_size is not None:
        return int(read_size)
    if resize_size[0] != resize_size[1]:
        raise ValueError(f"Square-crop reading needs a square size, not {resize_size}; set read_size.")
    return resize_size[0]


def _weighted_sampler(data: dict, power: float, column: str | None, seed: int | None) -> WeightedEpochSampler:
    weights = np.ones(len(data["path"]), dtype=np.float64)
    if column is not None:
        if column not in data:
            raise KeyError(f"Sampling weight column {column!r} is missing from the training metadata.")
        weights *= np.asarray(data[column], dtype=np.float64)
    if power:
        weights *= class_sampling_weights(data["class"], power)
    return WeightedEpochSampler(weights, seed=seed)


def get_inference_dataloader(  # noqa: D103
    images: list[str],
    resize_size: int | tuple[int, int],
    batch_size: int = 16,
    num_workers: int | None = None,
    subsample: int | None = None,
    device: torch.device | str = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
    prefetch_factor: int | None = None,
    multiprocessing_context: str | None = None,
    cuda_prefetch: bool = False,
    resize_method: str = "squash",
    read_size: int | None = None,
    **kwargs,
):
    """Build an unlabelled loader; ``resize_method="crop"`` reads centred squares at ``read_size``."""
    resize_size = _normalize_resize_size(resize_size)
    if isinstance(device, str):
        device = torch.device(device)
    if cuda_prefetch and device.type != "cuda":
        raise ValueError("CUDA batch prefetch requires a CUDA target device.")

    if subsample is not None and subsample > 1:
        images = images[::subsample]

    if resize_method == "squash":
        reader = make_read_and_resize_fn(resize_size, torch.device("cpu"), torch.uint8)
    elif resize_method == "crop":
        reader = SquareCropReader(_square_read_size(resize_size, read_size), train=False)
    else:
        raise ValueError(f'Unknown resize_method {resize_method!r}; expected "squash" or "crop".')
    if hook is not None:
        reader = HookedReader(reader, hook)

    dataset = LazyDataset(func=reader, items=(images,), cache=CACHE_MODE.NONE)

    if num_workers is None:
        num_workers = _default_worker_count(32)

    loader = get_dataloader(
        dataset,
        "test",
        batch_size,
        num_workers,
        device.type == "cuda",
        device,
        cuda_prefetch=cuda_prefetch,
        prefetch_factor=prefetch_factor,
        multiprocessing_context=multiprocessing_context,
    )

    return dataset, loader
