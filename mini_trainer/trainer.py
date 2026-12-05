import datetime
import faulthandler
import inspect
import os
import time
from collections.abc import Callable, Collection
from typing import Literal

import torch
import torch.nn as nn
from torch import autocast
from torch.amp.grad_scaler import GradScaler
from torch.nn.modules.loss import _Loss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from mini_trainer import get_logger
from mini_trainer.builders import EMATeacher
from mini_trainer.logging import MultiLogger
from mini_trainer.modeling import AuxiliaryLogitsContext, EmbeddingContext, SupervisionContext
from mini_trainer.training.compilation import model_compile_options
from mini_trainer.training.mixing import BatchRegularizer, mixed_loss
from mini_trainer.training.profiling import StepProfile
from mini_trainer.utils import (
    PHASE_TRACEBACK_ENV,  # noqa: F401  (re-exported: the variable's name)
    TERMINAL_WIDTH,
    TQDM,
    is_dist_avail_and_initialized,
    phase_traceback_seconds,
    reduce_across_processes,
    save_on_master,
)


def _optimizer_step(optimizer: Optimizer, scaler: GradScaler) -> bool:
    """Step and update the scaler; report a completed, non-overflow optimizer step.

    Ordinary GradScaler skips the step call on overflow. Native fused optimizers
    instead receive a transient ``found_inf`` tensor and skip inside their kernel.
    Capture that signal while the post-hook can still see it, before GradScaler
    removes it. No scale comparison (or extra scale readback) is needed.
    """
    amp_aware = scaler.is_enabled() and getattr(optimizer, "_step_supports_amp_scaling", False)
    if amp_aware and "grad_scaler" in inspect.signature(optimizer.step).parameters:
        raise NotImplementedError(
            "Legacy AMP optimizers accepting grad_scaler cannot reliably report skipped updates here. "
            "Use the current GradScaler found_inf contract or an ordinary optimizer."
        )
    completed = False
    found_inf = None

    def record_step(opt, args, kwargs):
        nonlocal completed, found_inf
        completed = True
        if amp_aware:
            # This is the PyTorch GradScaler/native fused-optimizer contract.
            # Fail explicitly if that contract changes rather than advance LR/EMA.
            found_inf = opt.found_inf

    handle = optimizer.register_step_post_hook(record_step)
    try:
        scaler.step(optimizer)
    finally:
        handle.remove()
    scaler.update()
    return completed and (found_inf is None or not bool(found_inf))


_phase_window: dict[str, float | None] = {"since": None}  # monotonic start of the open phase-start window


def _open_phase_window(seconds: float) -> None:
    """Start dumping stacks every ``seconds`` unless a window is already open (it then keeps its start)."""
    if _phase_window["since"] is None:
        faulthandler.dump_traceback_later(seconds, repeat=True)
        _phase_window["since"] = time.monotonic()


def close_phase_window() -> float | None:
    """Stop the phase-start stack dumps; return how long the window was open (None if none was)."""
    since, _phase_window["since"] = _phase_window["since"], None
    if since is None:
        return None
    faulthandler.cancel_dump_traceback_later()
    return time.monotonic() - since


def watch_phase_start(batches, phase: str = "phase"):
    """Opt-in diagnosis of slow phase starts (environment variable ``MT_PHASE_TRACEBACK_SECONDS``, unset: off).

    With ``MT_PHASE_TRACEBACK_SECONDS=10``, every thread of the main process writes its stack to stderr every 10 s
    while a phase start is pending: from the previous phase's last batch (or this call, for the first phase) until
    this phase's first batch arrives, so end-of-phase work (metrics, checkpoints) is inside the window. The first
    batch also logs the window's length. Shard loader workers log their own start-up timings under the same variable.
    """
    seconds = phase_traceback_seconds()
    if seconds <= 0:
        return batches
    _open_phase_window(seconds)
    wrapped = time.monotonic()

    def first_batch_closes_the_window():
        exhausted = False
        try:
            for i, batch in enumerate(batches):
                if i == 0:
                    arrived = time.monotonic()
                    window = close_phase_window()
                    get_logger().info(
                        f"Phase start {phase}: first batch {window or 0.0:.1f} s after the previous phase's last batch "
                        f"(or the run's first phase began), {arrived - wrapped:.1f} s after this phase's loader was wrapped."
                    )
                yield batch
            exhausted = True
        finally:
            if exhausted:
                _open_phase_window(seconds)  # the next phase's start begins at this phase's last batch
            else:
                close_phase_window()

    return first_batch_closes_the_window()


HEAD_SUMMARY_SUFFIXES = (
    "parametrizations.weight.original0",
    "linear.bias",
    "global_scale",
    "detached_linear.scale",
    "detached_linear.bias",
)


def head_parameter_summary(model: nn.Module) -> str:
    """Quantiles of a cosine head's trainable per-class magnitudes and biases (and a shared or detached head's)."""
    parts = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and name.endswith(HEAD_SUMMARY_SUFFIXES):
            values = parameter.detach().float().flatten()
            q = torch.quantile(values, torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0], device=values.device)).tolist()
            quantiles = f"min {q[0]:.4f} p05 {q[1]:.4f} median {q[2]:.4f} p95 {q[3]:.4f} max {q[4]:.4f}"
            parts.append(f"{name} {quantiles} mean {values.mean().item():.4f}")
    return "; ".join(parts) or "no trainable head magnitudes or biases"


def train_one_epoch(
    model: nn.Module,
    model_ema: EMATeacher,
    criterion: _Loss,
    optimizer: Optimizer,
    scaler: GradScaler,
    lr_scheduler: LRScheduler,
    data_loader: DataLoader,
    epoch: int,
    logger: MultiLogger,
    preprocess: Callable = lambda x: x,
    augmentation: Callable = lambda x: x,
    regularizer: Callable[[nn.Module], torch.Tensor | Literal[0]] = lambda x: 0,
    clip_grad_norm: float | None = 5,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    batch_regularizer: BatchRegularizer | None = None,
    head_summary_every: int | None = None,
    profile: StepProfile | None = None,
):
    """Run an epoch over ``(NCHW inputs, targets)`` batches and finish in eval mode.

    Apply augmentation before preprocessing. The criterion returns a scalar or
    per-level losses; regularization and optional teacher distillation are added
    before backward. Pass a disabled ``EMATeacher`` when EMA is unused.

    Scheduler and EMA updates follow successful optimizer steps only, including
    AMP overflow gating. Non-finite criterion/distillation losses skip the batch;
    five consecutive failures raise ``RuntimeError``. ``clip_grad_norm=None``
    disables clipping; ``dtype=float32`` disables autocast.

    ``batch_regularizer`` (opt-in) erases and/or mixes the preprocessed batch; a mixed batch's loss is
    ``lam * criterion(logits, target) + (1 - lam) * criterion(logits, target.flip(0))``. The logged training
    accuracy is then measured against the unflipped labels.

    Auxiliary heads (opt-in, e.g. a detached learned head) add their outputs during the forward; the criterion of
    each is added to the loss, and their parameters are clipped separately from the model's, so their gradient does
    not rescale the model's update. The logged loss stays the model's own. ``head_summary_every`` (opt-in) logs,
    every that many batches and at the epoch's end, the mean training loss since the last line (and the auxiliary
    loss) with quantiles of the head's trainable magnitudes and biases. ``profile`` (opt-in, ``StepProfile``) times the
    loop's sections over a window of steps and ends the epoch once its window (and trace) is complete.
    """
    log = get_logger()

    log.debug(f"train_one_epoch starting for epoch {epoch}.")
    model.train()
    getattr(getattr(data_loader.batch_sampler, "sampler", lambda x: x), "set_epoch", lambda x: x)(epoch)
    getattr(data_loader.dataset, "set_epoch", lambda x: x)(epoch)  # shard sets plan each epoch in the dataset
    if batch_regularizer is not None:
        batch_regularizer.set_epoch(epoch)

    n_batches = len(data_loader)
    pbar = TQDM(watch_phase_start(data_loader, f"train {epoch}"), total=n_batches, ncols=TERMINAL_WIDTH, leave=False)
    logger.update(epoch=epoch, type="train")
    logger.start_timing()

    nan_errs = 0
    distill_loss = 0
    auxiliary = [p for name, p in model.named_parameters() if "detached_linear." in name and p.requires_grad]
    auxiliary_ids = {id(p) for p in auxiliary}
    own = [p for p in model.parameters() if id(p) not in auxiliary_ids]
    summary_loss, summary_aux, summary_n = 0.0, 0.0, 0

    start_time = time.time()
    step_end = time.perf_counter()
    for i, (batch, target) in enumerate(pbar):
        if profile is not None:
            profile.start_step(model, step_end)
        if getattr(optimizer, "_mini_trainer_optimizer_cudagraphs", False):
            # Model, backward, and optimizer graphs belong to one iteration.
            # Automatic inference can otherwise retire backward's gradient buffers
            # before the separately compiled optimizer consumes them.
            torch.compiler.cudagraph_mark_step_begin()
        step = n_batches * epoch + i
        if len(batch.shape) != 4:
            raise RuntimeError(f"Incorrect {batch.shape=}, expected 4 dimensions, not {len(batch.shape)}.")
        batch, target = batch.to(device, non_blocking=True), target.to(device, non_blocking=True)
        if profile is not None:
            profile.mark("h2d")
        with (
            autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32),
            SupervisionContext(target),
            EmbeddingContext(),
            AuxiliaryLogitsContext(),
        ):
            inputs = preprocess(augmentation(batch))
            lam = 1.0
            if batch_regularizer is not None:
                inputs, lam = batch_regularizer(inputs)
            if profile is not None:
                profile.mark("augment")
            logits = model(inputs)
            if profile is not None:
                profile.mark("backbone" if not profile._hooks else "head")
            loss: list[torch.Tensor] | torch.Tensor = criterion(logits, target)
            if lam < 1.0:
                loss = mixed_loss(loss, criterion(logits, target.flip(0)), lam)
            aux_loss: torch.Tensor | Literal[0] = 0
            for aux_logits in AuxiliaryLogitsContext.get():
                term = criterion(aux_logits, target)
                if lam < 1.0:
                    term = mixed_loss(term, criterion(aux_logits, target.flip(0)), lam)
                aux_loss = aux_loss + (sum(term) if isinstance(term, (list, tuple)) else term)
            distill_loss = model_ema.teach(step=step, input=preprocess(batch), student=logits) if model_ema else 0.0
            reg = regularizer(model)
        if profile is not None:
            profile.mark("loss")

        if isinstance(loss, torch.Tensor) and loss.numel() == 1:
            loss = [loss]
        optimizer.zero_grad()
        if (
            not all([torch.isfinite(term).all() for term in loss])
            or not torch.isfinite(torch.as_tensor(distill_loss))
            or not torch.isfinite(torch.as_tensor(aux_loss)).all()
        ):
            nan_errs += 1
            if nan_errs < 5:
                continue
            else:
                raise RuntimeError("Interrupted training due to persistent nan's detected in the loss.")
        else:
            nan_errs = 0
        if profile is not None:
            profile.mark("check")
        scaler.scale(sum(loss) + reg + distill_loss + aux_loss).backward()
        if profile is not None:
            profile.mark("backward")
        scaler.unscale_(optimizer)
        if clip_grad_norm is not None:
            if auxiliary:
                nn.utils.clip_grad_norm_(own, clip_grad_norm)
                nn.utils.clip_grad_norm_(auxiliary, clip_grad_norm)
            else:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)

        # Advance dependent state only when AMP allowed the optimizer update.
        if _optimizer_step(optimizer, scaler):
            raw_model = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
            model_ema.update_parameters(step, raw_model)
            lr_scheduler.step()
        if profile is not None:
            profile.mark("optimizer")

        logger.consume(
            index=i,
            batch=batch,
            target=target,
            prediction=logits,
            loss=loss,
            optimizer=optimizer,
            start_time=start_time,
            distillation_loss=distill_loss.detach() if isinstance(distill_loss, torch.Tensor) else distill_loss,
            regularization=reg.detach() if isinstance(reg, torch.Tensor) else reg,
        )
        if i % 25 == 0:
            pbar.set_description_str(logger.status())
        if head_summary_every:
            summary_loss = summary_loss + sum(loss).detach().float()
            summary_aux = summary_aux + (aux_loss.detach().float() if isinstance(aux_loss, torch.Tensor) else 0.0)
            summary_n += 1
            if (i + 1) % head_summary_every == 0 or i + 1 == n_batches:
                aux_text = f", auxiliary loss {float(summary_aux) / summary_n:.4f}" if auxiliary else ""
                log.info(
                    f"Head summary epoch {epoch + 1} batch {i + 1}/{n_batches}: training loss {float(summary_loss) / summary_n:.4f}"
                    f" (mean of {summary_n}){aux_text}; {head_parameter_summary(model)}"
                )
                summary_loss, summary_aux, summary_n = 0.0, 0.0, 0
        start_time = time.time()
        if profile is not None:
            profile.end_step(len(batch), loss)
            step_end = time.perf_counter()
            if profile.done:
                break
    logger.stop_timing()
    logger.synchronize_between_processes()

    model.eval()


def evaluate(
    model: nn.Module,
    criterion: _Loss,
    data_loader: DataLoader,
    epoch: int,
    logger: MultiLogger,
    preprocess: Callable = lambda x: x,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
):
    """Evaluate batches and return the logger's canonical scalar, or NaN if absent.

    Preprocess under inference mode and optional autocast, synchronize metrics,
    and emit figures. Restore the incoming model training mode on normal return.
    Warn if the distributed sample count differs from the dataset length.
    """
    log = get_logger()

    training_state = model.training
    model.eval()
    batches = watch_phase_start(data_loader, f"eval {epoch}")
    pbar = TQDM(batches, desc="Evaluation", total=len(data_loader), ncols=TERMINAL_WIDTH, leave=False)
    logger.update(epoch=epoch, type="eval")
    logger.start_timing()

    num_processed_samples = 0
    start_time = time.time()
    for i, (batch, target) in enumerate(pbar):
        with torch.inference_mode():
            batch, target = batch.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
                output = model(preprocess(batch))
                loss = criterion(output, target)
            logger.consume(index=i, batch=batch, target=target, prediction=output, loss=loss, optimizer=None, start_time=start_time)
        if i % 25 == 0:
            pbar.set_description_str(logger.status())
        num_processed_samples += len(batch)
        start_time = time.time()
    logger.stop_timing()
    logger.synchronize_between_processes()

    num_processed_samples = reduce_across_processes(num_processed_samples)
    if (
        hasattr(data_loader.dataset, "__len__")
        and (dataset_len := getattr(data_loader.dataset, "total_samples", len(data_loader.dataset))) != num_processed_samples  # type: ignore
        and (not is_dist_avail_and_initialized() or torch.distributed.get_rank() == 0)
    ):
        log.warning(
            f"It looks like the dataset has {dataset_len} samples, but {num_processed_samples} "
            "samples were used for the validation, which might bias the results. "
            "Try adjusting the batch size and / or the world size. "
            "Setting the world size to 1 is always a safe bet."
            "This behavior might be improved in the future."
        )  # TODO: Fixme

    if logger.verbose:
        log.info(logger.summary_string())
    logger.figures(model)

    model.train(training_state)  # Restore model state

    global_metric = logger.canonical_scalar
    if global_metric is None:
        return float("nan")
    return float(global_metric)


def score_fit_sample(
    model: nn.Module,
    data_loader: DataLoader,
    logger: MultiLogger,
    preprocess: Callable = lambda x: x,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
):
    """Score a training sample in evaluation mode and log its leaf statistics into the current evaluation row
    (``MultiLogger.log_fit_sample``); restores the model's training mode."""
    training_state = model.training
    model.eval()
    labels, predictions = [], []
    with torch.inference_mode():
        for batch, target in data_loader:
            batch, target = batch.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
                output = model(preprocess(batch))
            leaf = output[0] if isinstance(output, (list, tuple)) else output
            labels.append((target[:, 0] if target.ndim == 2 else target).cpu())
            predictions.append(leaf.argmax(1).cpu())
    empty = torch.empty(0, dtype=torch.long)
    logger.log_fit_sample(torch.cat([empty, *labels]).numpy(), torch.cat([empty, *predictions]).numpy())
    model.train(training_state)


def wrap_ddp(model: nn.Module, device: torch.device, sync_batchnorm: bool = True) -> DDP:
    """Wrap ``model`` for DDP; on CUDA, BatchNorm layers become SyncBatchNorm unless ``sync_batchnorm=False``.

    SyncBatchNorm gathers batch statistics across ranks in every BatchNorm layer (forward and backward), which
    synchronises the host per layer; ``sync_batchnorm=False`` keeps per-GPU statistics.
    """
    device_ids: list[int] | None = None
    if device.type == "cuda":
        if sync_batchnorm:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        device_ids = [device.index]
    return DDP(model, device_ids=device_ids, find_unused_parameters=True, gradient_as_bucket_view=True, broadcast_buffers=False)


def train(
    model: nn.Module,
    model_ema: EMATeacher,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: _Loss,
    optimizer: Optimizer,
    scaler: GradScaler,
    lr_scheduler: LRScheduler,
    logger: MultiLogger,
    epochs: int,
    start_epoch: int = 0,
    preprocess: Callable = lambda x: x,
    augmentation: Callable = lambda x: x,
    regularizer: Callable[[nn.Module], torch.Tensor | Literal[0]] = lambda x: 0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    output_dir: str | None = None,
    weight_store_rate: int | None = None,
    keep_epochs: Collection[int] = (),
    compile: bool = False,
    compile_mode: str | None = None,
    fit_loader: DataLoader | None = None,
    fit_every: int = 1,
    profile_steps: Collection[int] | None = None,
    sync_batchnorm: bool = True,
    **kwargs,
):
    """Train from ``start_epoch`` up to the total ``epochs`` budget.

    Evaluate the teacher when enabled, otherwise the model, after each epoch.
    ``compile_mode`` requires ``compile=True``; DDP wrapping precedes compilation. Under DDP on CUDA, BatchNorm
    layers become SyncBatchNorm unless ``sync_batchnorm=False`` (see :func:`wrap_ddp`).
    Extra keyword arguments go to ``train_one_epoch`` (for example, clipping).

    When ``output_dir`` is set, save model/optimizer/scheduler/scaler and optional
    EMA state in ``checkpoint_last.pth``. ``weight_store_rate`` adds snapshots at
    zero-based epoch multiples and ``keep_epochs`` at those zero-based epochs, both as
    ``checkpoint_<epoch>.pth``. ``best.pt`` contains evaluation-model weights;
    the canonical metric is maximized, with ties replacing the previous best.
    Best-metric tracking restarts on each call. Close the logger on completion.

    ``fit_loader`` (opt-in) is a training sample read as evaluation reads; it is scored with the evaluation model
    after every ``fit_every``-th epoch (one-based) and after the last one (``score_fit_sample``).

    ``profile_steps`` (opt-in, ``[warmup, measured]`` or ``[warmup, measured, traced]``) profiles the training loop
    (``StepProfile``), logs the result and returns it as a dict once the window (and trace) is complete, without
    evaluation or checkpoints; the run is a benchmark. Without it, the return value is ``None``.
    """
    log = get_logger()

    compile_options = model_compile_options(compile, compile_mode)
    log.info("Start training")
    start_time = time.time()

    eval_model: nn.Module = getattr(model_ema, "module", model)

    if is_dist_avail_and_initialized():
        log.debug("Model DDP wrap starting...")

        model = wrap_ddp(model, device, sync_batchnorm)
        log.debug("DDP wrap completed.")

    if compile:
        log.info("Compiling model...")
        if is_dist_avail_and_initialized():
            # Disable DDPOptimizer graph splitting — it deadlocks on models with
            # find_unused_parameters or custom scatter ops, causing NCCL timeouts.
            torch._dynamo.config.optimize_ddp = False
        model = torch.compile(model, **compile_options)

    profile = None
    if profile_steps is not None:
        profile = StepProfile(*profile_steps, device=device, output_dir=output_dir)
        kwargs["profile"] = profile
    best_eval_metric = -float("inf")
    best_epoch = -1
    for epoch in range(start_epoch, epochs):
        train_one_epoch(
            model,
            model_ema,
            criterion,
            optimizer,
            scaler,
            lr_scheduler,
            train_loader,
            epoch,
            logger,
            preprocess,
            augmentation,
            regularizer,
            device=device,
            dtype=dtype,
            **kwargs,
        )
        if profile is not None and profile.done:
            for line in profile.lines():
                log.info(line)
            close_phase_window()
            logger.finish()
            return profile.report
        eval_metric = evaluate(eval_model, criterion, val_loader, epoch, logger, preprocess, device=device, dtype=dtype)
        if fit_loader is not None and ((epoch + 1) % fit_every == 0 or epoch + 1 == epochs):
            score_fit_sample(eval_model, fit_loader, logger, preprocess, device=device, dtype=dtype)
        for name, scale in eval_model.named_parameters():  # a cosine head's shared learned scale (opt-in)
            if name.endswith("global_scale"):
                log.info(f"Epoch {epoch + 1}: {name} s = {scale.item():.6f}")
        is_best_eval = (best_eval_metric := max(best_eval_metric, eval_metric)) == eval_metric
        if is_best_eval:
            best_epoch = epoch
        if output_dir is not None:
            raw_model = model
            # Serialize architecture state, not compile/distribution wrappers.
            # This also leaves the QT recipe at its original module path.
            seen_wrappers = set()
            while isinstance(raw_model, (nn.DataParallel, DDP)) or hasattr(raw_model, "_orig_mod"):
                if id(raw_model) in seen_wrappers:
                    raise ValueError("Cyclic model wrapper chain while saving checkpoint")
                seen_wrappers.add(id(raw_model))
                raw_model = raw_model._orig_mod if hasattr(raw_model, "_orig_mod") else raw_model.module
            assert isinstance(raw_model, nn.Module)
            checkpoint = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
            }
            if model_ema:
                checkpoint["model_ema"] = model_ema.state_dict()
            if scaler is not None:
                checkpoint["scaler"] = scaler.state_dict()
            if (weight_store_rate is not None and epoch % weight_store_rate == 0) or epoch in keep_epochs:
                save_on_master(checkpoint, os.path.join(output_dir, f"checkpoint_{epoch}.pth"))
            save_on_master(checkpoint, os.path.join(output_dir, "checkpoint_last.pth"))
            if is_best_eval:
                save_on_master(eval_model.state_dict(), os.path.join(output_dir, "best.pt"))

    close_phase_window()  # no phase follows the last one
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    if logger.verbose:
        log.info(f"Total time {total_time_str} | Best model found at epoch {best_epoch + 1}")
        log.info(logger.timings(format=True, prefix="\n\t"))
    logger.finish()
