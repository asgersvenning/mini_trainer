"""Opt-in step profile of the training loop (``profile_steps``): time per section, throughput and peak memory."""

import json
import os
import time
from collections import defaultdict

import torch
import torch.nn as nn

from mini_trainer.modeling import classification_module

SECTIONS = ("data", "h2d", "augment", "backbone", "head", "loss", "check", "backward", "optimizer", "logging")


class StepProfile:
    """Time ``measured`` training steps after ``warmup`` steps, then optionally trace ``traced`` steps; the run then ends.

    Each step is split at fixed points of ``train_one_epoch`` into ``SECTIONS``: data (waiting for the loader), h2d
    (host-to-device copy), augment (augmentation and preprocessing), backbone and head (the model's forward, split at
    its classification module when the model is not compiled), loss (criteria, distillation and regularization),
    check (zero_grad and the finite-loss check), backward, optimizer (unscale, clipping, step, scaler, EMA, scheduler)
    and logging. CPU time is wall-clock time on the host; on CUDA, device time comes from events recorded on the
    current stream at the same points (no added synchronization: they are read after the window), so it is the
    stream's elapsed time between two points, idle gaps included. Throughput is images over the window's wall time
    (synchronized at both ends). ``traced`` steps after the window run under ``torch.profiler``; the busiest kernels
    are logged and the trace is written to ``output_dir``. The loss of every step from the first one to the end of the
    window (warm-up included) is written to ``output_dir`` as ``profile_losses.json`` (``profile_losses_rank<r>.json``
    under torch.distributed; each rank's local loss), so two settings can be compared step by step on the same data
    order. Timing never changes what is computed.
    """

    def __init__(
        self, warmup: int, measured: int, traced: int = 0, device: torch.device = torch.device("cpu"), output_dir: str | None = None
    ):
        if warmup < 0 or measured < 1 or traced < 0:
            raise ValueError(f"profile_steps needs warmup >= 0, measured >= 1 and traced >= 0, not {[warmup, measured, traced]}.")
        self.warmup, self.measured, self.traced = warmup, measured, traced
        self.device, self.output_dir = device, output_dir
        self.cuda = device.type == "cuda"
        self.step = -1
        self.done = False
        self.report: dict = {}
        self._cpu: dict[str, float] = defaultdict(float)
        self._marks: list[list[tuple[str, float, torch.cuda.Event | None]]] = []
        self._hooks: list = []
        self._images = 0
        self._loss = None
        self._losses: list[torch.Tensor] = []
        self._start = self._end = 0.0
        self._start_event = None
        self._profiler = None

    @property
    def timing(self) -> bool:
        return self.warmup <= self.step < self.warmup + self.measured

    @property
    def tracing(self) -> bool:
        return self.warmup + self.measured <= self.step < self.warmup + self.measured + self.traced

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def start_step(self, model: nn.Module, step_end: float):
        """Called when a batch arrives; ``step_end`` is when the previous step ended (time.perf_counter())."""
        self.step += 1
        if self.step == self.warmup:
            self._sync()
            if self.cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            self._start = time.perf_counter()
            if self.cuda:
                self._start_event = torch.cuda.Event(enable_timing=True)
                self._start_event.record()
            self._attach_head_hooks(model)
            step_end = self._start
        if self.timing:
            self._marks.append([("start", step_end, None)])
            self.mark("data")
        elif self.step == self.warmup + self.measured and self.traced:
            self._profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if self.cuda else [])
            )
            self._profiler.__enter__()

    def mark(self, section: str):
        """Close ``section`` of the current step."""
        if not self.timing:
            return
        event = None
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
        self._marks[-1].append((section, time.perf_counter(), event))

    def end_step(self, images: int, loss) -> None:
        """Called after the logging section; ends the window or the trace when it is complete."""
        if self.step < self.warmup + self.measured:
            self._losses.append(sum(loss).detach().float() if isinstance(loss, (list, tuple)) else loss.detach().float())
        if self.timing:
            self.mark("logging")
            self._images += images
            value = self._losses[-1]
            self._loss = value if self._loss is None else self._loss + value
            if self.step == self.warmup + self.measured - 1:
                self._sync()
                self._end = time.perf_counter()
                self._detach_head_hooks()
                self._summarize()
                self._write_losses()
                self.done = not self.traced
        elif self.tracing and self.step == self.warmup + self.measured + self.traced - 1:
            self._sync()
            self._profiler.__exit__(None, None, None)
            self._write_trace()
            self.done = True

    def _attach_head_hooks(self, model: nn.Module):
        if hasattr(model, "_orig_mod") or hasattr(getattr(model, "module", None), "_orig_mod"):
            return  # compiled: hooks would break the graph; backbone and head stay one section ("backbone")
        try:
            head = classification_module(model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model)
        except RuntimeError:
            return
        self._hooks = [
            head.register_forward_pre_hook(lambda module, args: self.mark("backbone")),
            head.register_forward_hook(lambda module, args, output: self.mark("head")),
        ]

    def _detach_head_hooks(self):
        for handle in self._hooks:
            handle.remove()
        self._hooks = []

    def _summarize(self):
        cpu, gpu = defaultdict(float), defaultdict(float)
        previous_event = self._start_event
        for marks in self._marks:
            for (_, t0, e0), (name, t1, e1) in zip(marks, marks[1:]):
                cpu[name] += t1 - t0
                start = e0 if e0 is not None else previous_event
                if e1 is not None and start is not None:
                    gpu[name] += start.elapsed_time(e1) / 1000
            previous_event = marks[-1][2]
        n, wall = len(self._marks), self._end - self._start
        sections = [s for s in SECTIONS if s in cpu]
        self.report = {
            "steps": n,
            "images": self._images,
            "wall_s": wall,
            "img_per_s": self._images / wall,
            "step_ms": 1000 * wall / n,
            "loss": float(self._loss) / n,
            "cpu_ms": {s: 1000 * cpu[s] / n for s in sections},
            "gpu_ms": {s: 1000 * gpu[s] / n for s in sections if s in gpu},
        }
        if self.cuda:
            self.report["max_allocated_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
            self.report["max_reserved_gib"] = torch.cuda.max_memory_reserved(self.device) / 2**30

    def _write_losses(self):
        if self.output_dir is None:
            return
        name = "profile_losses.json"
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            name = f"profile_losses_rank{torch.distributed.get_rank()}.json"
        path = os.path.join(self.output_dir, name)
        with open(path, "w") as f:
            json.dump({"warmup": self.warmup, "measured": self.measured, "losses": torch.stack(self._losses).cpu().tolist()}, f)
        self.report["losses"] = path

    def _write_trace(self):
        sort = "self_cuda_time_total" if self.cuda else "self_cpu_time_total"
        self.report["trace_table"] = self._profiler.key_averages().table(sort_by=sort, row_limit=30)
        if self.output_dir is not None:
            path = os.path.join(self.output_dir, "profile_trace.json")
            self._profiler.export_chrome_trace(path)
            self.report["trace"] = path

    def lines(self) -> list[str]:
        """The report as log lines."""
        r = self.report
        memory = ""
        if "max_allocated_gib" in r:
            memory = f", peak memory {r['max_allocated_gib']:.2f} GiB allocated / {r['max_reserved_gib']:.2f} GiB reserved"
        out = [
            f"Step profile: {r['steps']} steps after {self.warmup} warm-up steps, {r['images']} images in {r['wall_s']:.2f} s: "
            f"{r['img_per_s']:.1f} img/s, {r['step_ms']:.2f} ms/step, mean loss {r['loss']:.4f}{memory}",
            "Step profile sections (ms/step, CPU"
            + (" | device)" if r["gpu_ms"] else ")")
            + ": "
            + ", ".join(f"{s} {r['cpu_ms'][s]:.2f}" + (f" | {r['gpu_ms'][s]:.2f}" if s in r["gpu_ms"] else "") for s in r["cpu_ms"]),
        ]
        if "trace_table" in r:
            out.append(f"Step profile trace ({self.traced} steps{', ' + r['trace'] if 'trace' in r else ''}):\n{r['trace_table']}")
        return out
