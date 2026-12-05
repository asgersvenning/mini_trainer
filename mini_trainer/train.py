import math
import os
import random
import types
from argparse import ArgumentParser
from fnmatch import fnmatchcase
from typing import Any

import numpy as np
import torch
import torchvision
import torchvision.transforms.v2

from mini_trainer import get_logger
from mini_trainer.builders import BaseBuilder, EMATeacher
from mini_trainer.config import (
    Formatter,
    defaults_from_function,
    dump_resolved_config,
    load_yaml_config,
    merge_dicts,
    restructure_cli_args,
)
from mini_trainer.data import debug_augmentation, get_fit_sample_dataloader, stratified_rows, training_leaf_labels
from mini_trainer.logging import configure_loggers
from mini_trainer.modeling import average_checkpoints, classification_module
from mini_trainer.modeling.quantized_training import prepare_quantized_training
from mini_trainer.trainer import train
from mini_trainer.training import BatchRegularizer, MuonAuxAdamW
from mini_trainer.training.compilation import MODEL_COMPILE_MODES, model_compile_options, validate_optimizer_compilation
from mini_trainer.training.compilation import compile_optimizer as prepare_compiled_optimizer
from mini_trainer.utils import (
    broadcast_from_master,
    ddp_train_wrapper,
    get_rank,
    increment_name_dir,
    is_main_process,
    main_process_first,
    save_on_master,
    setup_device,
    setup_logging,
    validate_type,
)

# Opt-in batch regularization (``augmentation_builder_kwargs`` key -> ``BatchRegularizer`` argument)
BATCH_REGULARIZER_KEYS = {
    "random_erasing": "erase_p",
    "mixup_alpha": "mixup_alpha",
    "cutmix_alpha": "cutmix_alpha",
    "mix_prob": "mix_prob",
    "mix_switch_prob": "switch_prob",
}


@ddp_train_wrapper
def main(  # noqa: D417
    input: str,
    output: str | None = None,
    checkpoint: list[str] | str | None = None,
    class_spec: str | None = None,
    epochs: int = 15,
    size: int | None = None,
    name: str | None = None,
    device: str | torch.device = "cuda",
    dtype: str | torch.dtype = "float16",
    ema: bool = False,
    compile: bool = False,
    channels_last: bool = False,
    freeze_backbone: bool = False,
    quantized_training: bool = False,
    seed: int | None = None,
    builder: type[BaseBuilder] = BaseBuilder,
    spec_model_dataloader_kwargs: dict[str, Any] = {},
    model_builder_kwargs: dict[str, Any] = {
        "model_type": "efficientnet_v2_s",
        "weights": None,
        "fine_tune": False,
        "hidden": True,
        "droprate": 0.1,
        "normalized": True,
    },
    dataloader_builder_kwargs: dict[str, Any] = {"batch_size": 16, "train_proportion": 0.9, "resample": False},
    augmentation_builder_kwargs: dict[str, Any] = {},
    optimizer_builder_kwargs: dict[str, Any] = {
        "optimizer_cls": MuonAuxAdamW,
        "lr": 0.001,
        "weight_decay": 0.01,
    },
    scaler_builder_kwargs: dict[str, Any] = {},
    ema_builder_kwargs: dict[str, Any] = {"epoch_halflife": 1.5, "update_rate": 4, "temperature": 1.0, "distill_start": 2.0},
    criterion_builder_kwargs: dict[str, Any] = {"weighted": False, "label_smoothing": None},
    regularizer_builder_kwargs: dict[str, Any] = {"strength": 0.1},
    lr_schedule_builder_kwargs: dict[str, Any] = {"warmup_epochs": 2.0},
    logger_builder_kwargs: dict[str, Any] = {"verbose": False},
    ddp_info: dict | None = None,
    compile_optimizer: bool = False,
    compile_mode: str | None = None,
    optimizer_cudagraphs: bool = False,
    checkpoint_retention: bool = False,
    keep_checkpoints: list[int] | None = None,
    train_only: list[str] | None = None,
    head_summary_every: int | None = None,
    profile_steps: list[int] | None = None,
    sync_batchnorm: bool = True,
):
    """Build training components, restore optional state, and run the epoch loop.

    ``input`` is a class-directory dataset or a supported metadata Parquet.
    ``class_spec`` loads an existing mapping or derives it from that input; when
    omitted with ``output`` set, it is written under ``output/name``. Checkpoints
    and final weights go in that run's ``weights`` directory. Without ``output``,
    checkpoint, final-weight and resolved-config saving are disabled.

    ``size=None`` uses the model's resize metadata, falling back to 224.
    ``dtype`` controls training autocast; the model is built in float32.
    ``seed`` initializes Python, NumPy and PyTorch RNGs, but resume does not restore
    general sampler/RNG state. EMA remains unsupported and should stay disabled.

    Supply a ``BaseBuilder`` subclass and the corresponding ``*_builder_kwargs``
    dictionaries to customize components. ``spec_model_dataloader_kwargs`` goes to
    ``build_class_spec``. Quantized weights are prepared before optimizer creation;
    checkpoint state is restored before optional optimizer compilation. Model
    compilation is delegated to the training loop.

    Resume requires ``name`` and trusted checkpoint files. A list is averaged
    before restoration; ``epochs`` is the total budget, not additional epochs.

    ``lr_schedule_builder_kwargs={"schedule": "wsd", "decay_epochs": D}`` (opt-in)
    keeps the peak rate after warmup and decays over the last ``D`` epochs only.
    To extend a run or branch a cooldown, restart from a ``checkpoint`` saved
    before the new decay starts (a new ``name`` branches) with ``epochs`` = that
    checkpoint's epoch + 1 + ``D``; a restart that would change the rate at the
    restored step is refused. EMA's default half-life and distillation length
    scale with ``epochs``: set ``ema_builder_kwargs`` explicitly when extending.

    Head/tail monitoring (opt-in, ``logger_builder_kwargs``): ``frequency_bins`` (upper edges of training images
    per leaf class, e.g. ``[100, 200, 500, 1000]``) adds validation recall and per-bin macro-F1 / mean recall to
    every evaluation; ``fit_sample_per_class: n`` scores up to ``n`` training images of every class (fixed by
    ``fit_sample_seed``, default 0), read as validation reads, after every ``fit_sample_every``-th epoch (default
    1) and the last, as ``fit/...`` columns of the evaluation row. Counts come from the training rows (shard sets:
    the training split's index, extra rows excluded).

    Batch regularization (opt-in, ``augmentation_builder_kwargs``; all absent: off): ``random_erasing: p`` erases
    one box per image with probability ``p`` (timm ``RandomErasing``, per-pixel normal noise), and ``mixup_alpha`` /
    ``cutmix_alpha`` (with ``mix_prob``, default 1, and ``mix_switch_prob``, default 0.5) mix each batch with its
    reverse (timm ``Mixup``, batch mode), trained on the mixed loss of both label sets at every rank. Both act on the
    normalized training batch after the recipe's augmentation; evaluation reads clean images.

    Checkpoint retention (opt-in, ``checkpoint_retention=True``) bounds a run's storage: no periodic
    ``checkpoint_<epoch>.pth`` snapshots; ``checkpoint_last.pth`` is still replaced only once its successor is fully
    written, and it is deleted after ``last.pt`` is saved on a clean finish. ``best.pt`` and ``last.pt`` are always
    kept. ``keep_checkpoints`` (zero-based epochs, as in the snapshot names; e.g. a WSD branch point) are saved as
    ``checkpoint_<epoch>.pth`` and kept, with or without retention.

    ``train_only`` (opt-in) trains only the parameters whose names match one of its patterns (``fnmatch``, full
    names such as ``classifier.linear.bias``); every other parameter is frozen, and every module without a trainable
    parameter stays in eval mode (fixed normalisation statistics, no dropout), e.g. a frozen trunk and hidden layer
    under a head's trainable magnitudes and biases. Each pattern must match. It excludes ``freeze_backbone``.
    ``head_summary_every`` (opt-in) logs every that many training batches the mean loss and quantiles of the head's
    trainable magnitudes and biases.
    ``sync_batchnorm`` (default True): under multi-GPU DDP on CUDA, BatchNorm layers become SyncBatchNorm; False
    (``--no-sync-batchnorm``) keeps per-GPU statistics, which avoids a cross-GPU exchange per BatchNorm layer.

    ``scaler_builder_kwargs={"enabled": False}`` (opt-in) trains bfloat16 autocast without the gradient scaler (its
    range does not need loss scaling); float16 refuses it. Omitted, the scaler is on for any reduced precision.

    ``profile_steps`` (opt-in, ``[warmup, measured]`` or ``[warmup, measured, traced]``) makes the run a benchmark: after
    ``warmup`` training steps, ``measured`` steps are timed per section of the training step (data wait, host-to-device
    copy, augmentation, backbone, head, loss, backward, optimizer, logging) with throughput, peak device memory and the
    mean loss, then ``traced`` steps run under ``torch.profiler``; the run then stops without evaluation, checkpoints
    or final weights (``mini_trainer.training.profiling.StepProfile``). The window must fit in the first epoch.
    """
    orig_args = locals()
    model_compile_options(compile, compile_mode)
    validate_optimizer_compilation(compile_optimizer, optimizer_cudagraphs, device)
    if any(e < 0 for e in keep_checkpoints or ()):
        raise ValueError(f"keep_checkpoints are zero-based epochs, not {keep_checkpoints}.")
    if train_only and freeze_backbone:
        raise ValueError("Use either `train_only` or `freeze_backbone`, not both.")
    if profile_steps is not None and not 2 <= len(profile_steps) <= 3:
        raise ValueError(f"profile_steps is [warmup, measured] or [warmup, measured, traced], not {profile_steps}.")
    if head_summary_every is not None and head_summary_every < 1:
        raise ValueError(f"head_summary_every must be a positive number of batches, not {head_summary_every}.")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    if checkpoint is None:
        if name is None:
            name = "train"

        name = broadcast_from_master(increment_name_dir, name, output)
    else:
        if name is None:
            raise NotImplementedError(
                f"Restarting from a checkpoint ({checkpoint}) without supplying a name is not supported!\n"
                "The name should probably be the same as the name used in the run which created the checkpoint."
            )

    input = os.path.abspath(input)
    output_dir = None if output is None else os.path.abspath(os.path.join(output, name))
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    weight_output_dir = None if output_dir is None else os.path.abspath(os.path.join(output_dir, "weights"))
    if weight_output_dir is not None:
        os.makedirs(weight_output_dir, exist_ok=True)

    if isinstance(device, (str, int)):
        device = setup_device(device)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype.removeprefix("torch.").strip().lower())
        assert isinstance(dtype, torch.dtype)

    verbose = logger_builder_kwargs.get("verbose", False)
    assert isinstance(verbose, bool)
    setup_logging(verbose=verbose)
    log = get_logger()

    dump_resolved_config(
        output_dir=output_dir,
        fn=main,
        local_vars=orig_args,
        overrides={
            "input": input,
            "output": None if output is None else os.path.abspath(output),
            "device": device,
            "dtype": dtype,
            "name": name,
        },
        verbose=verbose,
    )

    start_epoch: int = 0

    if class_spec is None:
        if output_dir is None:
            class_spec = None
        else:
            class_spec = os.path.join(output_dir, "class_spec.json")

    log.debug("Building class spec...")
    class_spec_data = broadcast_from_master(builder.build_class_spec, path=class_spec, dir=input, **spec_model_dataloader_kwargs)

    if size is not None:
        class_spec_data["resize_size"] = size

    with main_process_first(verbose=verbose):
        # Keep parameters in float32; the training loop applies autocast.
        log.debug("Building model...")
        model_dtype = torch.float32
        nn_model, model_preprocess = builder.build_model(
            device=device,
            dtype=model_dtype,
            **{**class_spec_data, **model_builder_kwargs},
        )
        validate_type(nn_model, torch.nn.Module)
        if quantized_training or getattr(nn_model, "_quantized_training_recipe", None):
            if device.type != "cuda":
                raise ValueError("Quantized training requires a CUDA device.")
            if ddp_info and ddp_info.get("world_size", 1) > 1:
                raise NotImplementedError("Distributed INT8 training is not validated yet.")
            if ema:
                raise ValueError("EMA is not supported for quantized training.")
            coverage = getattr(nn_model, "_quantized_training_recipe", None) or prepare_quantized_training(nn_model)
            log.info(f"INT8 training coverage: {coverage}")
        log.info(f"Using model `{nn_model.__class__.__name__}` with head `{classification_module(nn_model).__class__.__name__}`")

    # Resolve input size if not explicitly set
    if size is None:
        try:
            head = classification_module(nn_model)
            size = head.metadata.get("resize_size", 224)
        except RuntimeError:
            size = 224
        log.info(f"Using dynamically inferred preferred input size: {size}")
        class_spec_data["resize_size"] = size

    log.debug("Building dataloaders...")
    train_labels, train_loader, val_loader = builder.build_dataloader(
        input_dir=input, output_dir=output_dir, device=device, dtype=dtype, **{**class_spec_data, **dataloader_builder_kwargs}
    )
    log.debug(f"Dataloaders built successfully. Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    validate_type(train_loader, torch.utils.data.DataLoader)
    validate_type(val_loader, torch.utils.data.DataLoader)

    batch_kwargs = {k: augmentation_builder_kwargs[k] for k in BATCH_REGULARIZER_KEYS if k in augmentation_builder_kwargs}
    augmentation_builder_kwargs = {k: v for k, v in augmentation_builder_kwargs.items() if k not in BATCH_REGULARIZER_KEYS}
    batch_regularizer = None
    if batch_kwargs:
        batch_regularizer = BatchRegularizer(**{BATCH_REGULARIZER_KEYS[k]: v for k, v in batch_kwargs.items()}, seed=seed)
        log.info(f"Batch regularization of the training batch: {batch_regularizer}")
    augmentation = builder.build_augmentation(dtype=dtype, **augmentation_builder_kwargs)
    validate_type(augmentation, (torchvision.transforms.Compose, torchvision.transforms.v2.Compose))
    debug_augmentation(augmentation=augmentation, dataset=train_loader.dataset, output_dir=output_dir, strict=True)

    if channels_last:
        nn_model = nn_model.to(memory_format=torch.channels_last)
        nn_model.register_forward_pre_hook(_channels_last_input)
    if freeze_backbone:
        _freeze_backbone(nn_model)
    if train_only:
        _train_only(nn_model, train_only)
    optimizer = builder.build_optimizer(model=nn_model, **optimizer_builder_kwargs)
    validate_type(optimizer, torch.optim.Optimizer)
    if criterion_builder_kwargs.get("species_margin"):
        embedding_dim = classification_module(nn_model).preclassification_size
        criterion_builder_kwargs = {"embedding_dim": embedding_dim, **criterion_builder_kwargs}
    criterion = builder.build_criterion(
        labels=train_labels, num_classes=class_spec_data["num_classes"], device=device, dtype=dtype, **criterion_builder_kwargs
    )
    validate_type(criterion, torch.nn.modules.loss._Loss)
    log.info(f"Using training criterion: `{criterion}`")

    lr_scheduler = builder.build_lr_scheduler(
        optimizer=optimizer, epochs=epochs, steps_per_epoch=len(train_loader), **lr_schedule_builder_kwargs
    )
    validate_type(lr_scheduler, torch.optim.lr_scheduler.LRScheduler)

    scaler_enabled = model_dtype == torch.float32 and dtype != torch.float32
    scaler_builder_kwargs = dict(scaler_builder_kwargs)
    if scaler_builder_kwargs.pop("enabled", True) is False:  # opt-in: bfloat16 autocast without loss scaling
        if dtype == torch.float16:
            raise ValueError("float16 training needs the gradient scaler; scaler_builder_kwargs.enabled=False is for bfloat16.")
        scaler_enabled = False
    scaler = builder.build_scaler(device=device, enabled=scaler_enabled, **scaler_builder_kwargs)
    validate_type(scaler, torch.amp.GradScaler)
    if scaler_enabled:
        log.info("AMP Gradient Scaler enabled.")

    nn_model_ema = builder.build_ema(
        enable=ema, model=nn_model, epochs=epochs, steps_per_epoch=len(train_loader), device=device, **ema_builder_kwargs
    )
    validate_type(nn_model_ema, EMATeacher, allow_none=True)
    if ema:
        log.info("EMA enabled.")

    if checkpoint is not None:
        checkpoint_files = checkpoint
        if isinstance(checkpoint_files, list) and len(checkpoint_files) == 1:
            checkpoint_files = checkpoint_files[0]
        if isinstance(checkpoint_files, str):
            # OBS: `weights_only=False` is potentially unsafe
            checkpoint_data = torch.load(checkpoint_files, map_location=device, weights_only=False)
        else:
            checkpoint_data = average_checkpoints(checkpoint_files, map_location=device, weights_only=False)
        assert checkpoint_data is not None
        if "_quantized_training" in checkpoint_data["model"] and not getattr(nn_model, "_quantized_training_recipe", None):
            raise ValueError("Resume an INT8 training checkpoint with --quantized-training enabled.")
        nn_model.load_state_dict(checkpoint_data["model"])
        optimizer.load_state_dict(checkpoint_data["optimizer"])
        lr_scheduler.load_state_dict(checkpoint_data["lr_scheduler"])
        _check_wsd_restart(lr_scheduler, checkpoint_data["lr_scheduler"], checkpoint)
        if "scaler" in checkpoint_data:
            scaler.load_state_dict(checkpoint_data["scaler"])
        if "model_ema" in checkpoint_data:
            if not nn_model_ema:
                raise RuntimeError("Restarting without EMA for training previously running with EMA is not supported.")
            nn_model_ema.load_state_dict(checkpoint_data["model_ema"])
        start_epoch = checkpoint_data["epoch"]
        if not isinstance(start_epoch, int):
            if isinstance(start_epoch, (torch.Tensor, np.ndarray)) and len(start_epoch) == 1:
                start_epoch = start_epoch.tolist()[0]
            if isinstance(start_epoch, float) and np.isclose(start_epoch % 1, 0):
                start_epoch = int(start_epoch)
            else:
                raise TypeError(f"Invalid 'start_epoch' value in {checkpoint}, found `{start_epoch}` but expected an `int`.")
        start_epoch = start_epoch + 1
        log.info(f"Training restarted from checkpoint(s): {checkpoint}")

    if compile_optimizer:
        prepare_compiled_optimizer(optimizer, cudagraphs=optimizer_cudagraphs)
        log.info("Optimizer updates compiled; scheduler and AMP step gating remain active.")

    logger_output = None if get_rank() > 0 else output
    monitor_kwargs = dict(logger_builder_kwargs)
    fit_per_class = monitor_kwargs.pop("fit_sample_per_class", None)
    fit_every = int(monitor_kwargs.pop("fit_sample_every", 1))
    fit_seed = int(monitor_kwargs.pop("fit_sample_seed", 0))
    fit_loader = None
    if monitor_kwargs.get("frequency_bins") is not None or fit_per_class:
        # Head/tail monitoring (opt-in): training images per leaf class, and a fixed species-stratified training sample.
        leaf = training_leaf_labels(train_loader.dataset)
        num_classes = class_spec_data["num_classes"]
        counts = np.bincount(leaf, minlength=num_classes[0] if isinstance(num_classes, (list, tuple)) else num_classes)
        if monitor_kwargs.get("frequency_bins") is not None:
            monitor_kwargs["class_counts"] = counts
        if fit_per_class:
            if fit_every < 1:
                raise ValueError(f"fit_sample_every must be at least 1, not {fit_every}.")
            rows = stratified_rows(leaf, int(fit_per_class), fit_seed)
            fit_loader = get_fit_sample_dataloader(
                train_loader.dataset,
                val_loader.dataset,
                rows,
                batch_size=dataloader_builder_kwargs["batch_size"],
                num_workers=dataloader_builder_kwargs.get("num_workers"),
                device=device,
                multiprocessing_context=dataloader_builder_kwargs.get("multiprocessing_context"),
            )
            monitor_kwargs["fit_sample"] = True
            log.info(
                f"Training sample: {len(rows):,} images (up to {fit_per_class} of each of {int((counts > 0).sum()):,} classes), "
                f"scored in evaluation mode every {fit_every} epoch(s)"
            )
    logger = builder.build_logger(
        train_loader=train_loader, val_loader=val_loader, epochs=epochs, output=logger_output, name=name, **monitor_kwargs
    )

    if profile_steps is not None and sum(profile_steps) > len(train_loader):
        raise ValueError(f"profile_steps {profile_steps} do not fit in one epoch of {len(train_loader)} training batches.")
    report = train(
        model=nn_model,
        model_ema=nn_model_ema,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scaler=scaler,
        lr_scheduler=lr_scheduler,
        logger=logger,
        epochs=epochs,
        start_epoch=start_epoch,
        preprocess=model_preprocess,
        augmentation=augmentation,
        regularizer=builder.build_regularizer(**regularizer_builder_kwargs),
        device=device,
        dtype=dtype,
        output_dir=weight_output_dir,
        weight_store_rate=None if checkpoint_retention else 5,
        keep_epochs=frozenset(keep_checkpoints or ()),
        compile=compile,
        compile_mode=compile_mode,
        **({"fit_loader": fit_loader, "fit_every": fit_every} if fit_loader is not None else {}),
        **({"batch_regularizer": batch_regularizer} if batch_regularizer is not None else {}),
        **({"head_summary_every": head_summary_every} if head_summary_every else {}),
        **({"profile_steps": profile_steps} if profile_steps is not None else {}),
        sync_batchnorm=sync_batchnorm,
    )
    if report is not None:  # a profile run is a benchmark: no final weights
        return

    del train_loader
    del val_loader

    nn_model.eval()
    if weight_output_dir is not None:
        last_weight_dst = os.path.abspath(os.path.join(weight_output_dir, "last.pt"))
        # TODO: ema.module might not be robust in multi-GPU setups see: '
        # https://docs.pytorch.org/docs/stable/optim.html#custom-averaging-strategies
        if nn_model_ema:
            save_on_master(nn_model_ema.module.state_dict(), last_weight_dst)
        else:
            save_on_master(nn_model.state_dict(), last_weight_dst)
        log.info(f"Final weights saved at: {last_weight_dst}")
        if checkpoint_retention and is_main_process():
            resume_checkpoint = os.path.join(weight_output_dir, "checkpoint_last.pth")
            if os.path.exists(resume_checkpoint):
                os.remove(resume_checkpoint)
                log.info(f"Checkpoint retention: removed {resume_checkpoint} after a clean finish")


def _check_wsd_restart(lr_scheduler, saved: dict[str, Any], checkpoint) -> None:
    """Refuse a WSD restart whose new schedule changes the learning rate at the restored step.

    Extending a run or branching a cooldown keeps the rate continuous only when the new decay starts at or after the
    restored step; restarting inside a decay with a changed length would jump the rate (re-warming, the failure WSD
    avoids). Unchanged restarts, such as resuming a crashed run mid-decay, pass. Other schedules are not checked.
    """
    decay_start = getattr(lr_scheduler, "decay_start_step", None)
    if decay_start is None or "_last_lr" not in saved:
        return
    step = lr_scheduler.last_epoch
    new = [base * fn(step) for base, fn in zip(lr_scheduler.base_lrs, lr_scheduler.lr_lambdas)]
    if not all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15) for a, b in zip(new, saved["_last_lr"])):
        raise ValueError(
            f"The WSD schedule changes the learning rate at the step restored from {checkpoint} (step {step}, first decay "
            f"step {decay_start}): {saved['_last_lr']} -> {new}. Branch or extend from a checkpoint saved before the new "
            "decay starts, e.g. with epochs = checkpoint epoch + 1 + decay_epochs."
        )


def _always_eval(module, mode: bool = True):
    """Replacement ``train`` for frozen subtrees: they stay in eval mode."""
    return torch.nn.Module.train(module, False)


def _freeze_backbone(model: torch.nn.Module) -> None:
    """Train only the classification head: freeze every other parameter and keep the rest in eval mode.

    Eval mode fixes the backbone's normalisation statistics and disables its dropout and stochastic depth,
    so its features do not change during training. Precision is unchanged.
    """
    head = classification_module(model)
    trainable = {id(p) for p in head.parameters()}
    for parameter in model.parameters():
        if id(parameter) not in trainable:
            parameter.requires_grad_(False)
    node = model
    for part in model._backbone_output_name.split("."):  # every sibling subtree on the path to the head is backbone
        for name, child in node.named_children():
            if name != part:
                child.eval()
                child.train = types.MethodType(_always_eval, child)
        node = getattr(node, part)


def _train_only(model: torch.nn.Module, patterns: list[str]) -> None:
    """Train only the parameters matching ``patterns``; freeze the rest and keep modules without one in eval mode."""
    names = [name for name, _ in model.named_parameters()]
    unmatched = [pattern for pattern in patterns if not any(fnmatchcase(name, pattern) for name in names)]
    if unmatched:
        raise ValueError(f"train_only patterns {unmatched} match no parameter of the model.")
    trainable = set()
    for name, parameter in model.named_parameters():
        keep = any(fnmatchcase(name, pattern) for pattern in patterns)
        parameter.requires_grad_(keep)
        if keep:
            trainable.add(id(parameter))
    for module in model.modules():
        if not any(id(parameter) in trainable for parameter in module.parameters()):
            module.eval()
            module.train = types.MethodType(_always_eval, module)
    kept = [(name, p.numel()) for name, p in model.named_parameters() if id(p) in trainable]
    get_logger().info(f"train_only: {sum(n for _, n in kept):,} trainable values in {kept}; everything else frozen")


def _channels_last_input(module, args):
    """Forward pre-hook: pass 4-D image batches in channels_last memory format."""
    if args and isinstance(args[0], torch.Tensor) and args[0].dim() == 4:
        return (args[0].contiguous(memory_format=torch.channels_last), *args[1:])
    return None


def cli(description="Train a classifier", **extra_kwargs):  # noqa: D103
    parser = ArgumentParser(prog="train", description=description, formatter_class=Formatter)

    cfg_args = parser.add_argument_group("Config [optional]")
    cfg_args.add_argument(
        "--config",
        type=str,
        default=None,
        required=False,
        help="Path to a YAML config file; values act as defaults and are overridden by explicit CLI flags.",
    )
    cfg_args.add_argument(
        "--resume",
        action="store_true",
        required=False,
        help="Only valid if `--config` is also passed, in this case the most relevant\n"
        "checkpoint is automatically detected to be used for restarting a stopped training run.",
    )

    if extra_kwargs:
        for argname, kwargs in extra_kwargs.items():
            args = []
            if None in kwargs:
                args = kwargs.pop(None)
                if not hasattr(args, "__iter__") or isinstance(args, str):
                    args = [args]
                else:
                    args = list(args)
            args.insert(0, f"--{argname}")
            parser.add_argument(*args, **kwargs)

    input_args = parser.add_argument_group("Input [mandatory]")
    input_args.add_argument(
        "-i",
        "--input",
        type=str,
        default=None,
        required=False,
        help="Path to a directory containing a subdirectory for each class,\n"
        "where the name of each subdirectory should correspond to the name of the class.",
    )

    out_args = parser.add_argument_group("Output [optional]")
    out_args.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        required=False,
        help="Run directory root; checkpoints and resolved config are not saved when omitted.",
    )
    out_args.add_argument(
        "-n",
        "--name",
        type=str,
        default=None,
        required=False,
        help="Name of the output model.\nIf not provided, a helpful name will be inferred from the other arguments.",
    )
    out_args.add_argument("-t", "--tensorboard", action="store_true", required=False, help="Enable tensorboard logging.")
    out_args.add_argument("--wandb", action="store_true", required=False, help="Enable wandb logging.")

    mod_args = parser.add_argument_group("Model [optional]")
    mod_args.add_argument(
        "-m",
        "--model",
        type=str,
        dest="model_builder_kwargs.model_type",
        default=None,
        required=False,
        help="Name of the model type from the torchvision model zoo (not case-sensitive):\n"
        "https://pytorch.org/vision/main/models.html#table-of-all-available-classification-weights)",
    )
    mod_args.add_argument(
        "-c",
        "--checkpoint",
        type=str,
        nargs="+",
        default=None,
        required=False,
        help="Path to [a] checkpoint file(s) for restarting training.\n"
        'If multiple files are supplied training is restarted from an "average" of checkpoint states.',
    )
    mod_args.add_argument(
        "-w",
        "--weights",
        type=str,
        dest="model_builder_kwargs.weights",
        default=None,
        required=False,
        help="Model weights used to initialize model before training.",
    )
    mod_args.add_argument(
        "-C",
        "--class_spec",
        type=str,
        default=None,
        required=False,
        help="Path to a JSON file containing the class name to index mapping and other\n"
        "important information for constructing models and dataloaders.\n"
        "If absent, derive the mapping from the input dataset and save it at this path.",
    )

    train_args = parser.add_argument_group("Training [optional]")
    train_args.add_argument(
        "-D",
        "--data_index",
        type=str,
        dest="dataloader_builder_kwargs.data_index",
        default=None,
        required=False,
        help='JSON file containing three arrays with keys "path", "split" and "class".\n'
        'The arrays should all have equal lengths and can be considered "columns" in a table.\n'
        'The "split" column should contain values "train", "validation" or other,\n'
        'and the "class" column should contain the the class *names* (not indices) for each file/path.',
    )
    train_args.add_argument("-e", "--epochs", type=int, default=None, required=False, help="Number of training epochs (default=15).")
    train_args.add_argument(
        "--lr",
        "--learning_rate",
        type=float,
        dest="optimizer_builder_kwargs.lr",
        default=None,
        required=False,
        help="Initial learning rate after warmup (default=0.001).",
    )
    train_args.add_argument(
        "--batch_size",
        type=int,
        dest="dataloader_builder_kwargs.batch_size",
        default=None,
        required=False,
        help="Number of images used in each mini-batch for training/validation (default=16).",
    )
    train_args.add_argument(
        "--warmup_epochs",
        type=float,
        dest="lr_schedule_builder_kwargs.warmup_epochs",
        default=None,
        required=False,
        help="Number of warmup epochs (default=2.0).",
    )
    train_args.add_argument(
        "--lr_schedule",
        type=str,
        choices=["cosine", "wsd"],
        dest="lr_schedule_builder_kwargs.schedule",
        default=None,
        required=False,
        help="Learning-rate schedule after warmup: cosine decay (default) or warmup-stable-decay ('wsd', needs --decay_epochs).",
    )
    train_args.add_argument(
        "--decay_epochs",
        type=float,
        dest="lr_schedule_builder_kwargs.decay_epochs",
        default=None,
        required=False,
        help="With --lr_schedule wsd: length of the final decay in epochs; the rate stays at its peak before it.",
    )
    train_args.add_argument(
        "--size", type=int, default=None, required=False, help="Input image size; defaults to model resize metadata, falling back to 224."
    )
    train_args.add_argument(
        "--label_smoothing",
        type=float,
        dest="criterion_builder_kwargs.label_smoothing",
        default=None,
        required=False,
        help="Label smoothing applied to training (default=1/number of classes).",
    )
    train_args.add_argument(
        "--regularization_strength",
        type=float,
        dest="regularizer_builder_kwargs.strength",
        default=None,
        required=False,
        help="Regularization term multiplier (default=0.1).\n"
        'Regularization terms are computed on the last layer weights (class prototypes) and "'
        "include a hinge loss and a distributional term which pushes "
        "the prototypes toward a orthogonal and equally spaced set.",
    )
    train_args.add_argument(
        "--ema",
        action="store_true",
        dest="ema",
        required=False,
        help="Temporarily nonfunctional/unsupported: EMA updates can fail after evaluation. Leave disabled; repair is deferred.",
    )
    train_args.add_argument(
        "--class_weighted",
        action="store_true",
        dest="criterion_builder_kwargs.weighted",
        default=None,
        required=False,
        help="Add class-weights to cross entropy loss (or other criterion) proportional to the inverse log-counts.",
    )
    train_args.add_argument(
        "--oversample",
        action="store_true",
        dest="dataloader_builder_kwargs.resample",
        default=None,
        required=False,
        help=("Request oversampling; currently unsupported by the default data loader."),
    )
    train_args.add_argument(
        "--fine_tune",
        action="store_true",
        dest="model_builder_kwargs.fine_tune",
        default=None,
        required=False,
        help="OBS: This should probably not be used. Update only the classifier weights.",
    )

    out_args.add_argument(
        "--checkpoint-retention",
        action="store_true",
        default=None,  # omitted flag: keep a config file's value
        dest="checkpoint_retention",
        help="Keep only the newest resume checkpoint (no periodic snapshots) and delete it after a clean finish;\n"
        "best.pt, last.pt and --keep-checkpoints are kept (default=False).",
    )
    out_args.add_argument(
        "--head-summary-every",
        type=int,
        default=None,
        dest="head_summary_every",
        help="Log every N training batches the mean loss and quantiles of the head's trainable magnitudes and biases.",
    )
    out_args.add_argument(
        "--profile-steps",
        type=int,
        nargs="+",
        default=None,
        dest="profile_steps",
        help="Benchmark: after WARMUP training steps, time MEASURED steps per section of the step and log throughput\n"
        "and peak memory, optionally trace TRACED more steps with torch.profiler, then stop (no evaluation or weights).",
    )
    out_args.add_argument(
        "--keep-checkpoints",
        type=int,
        nargs="+",
        default=None,
        dest="keep_checkpoints",
        help="Zero-based epochs whose full checkpoint is saved and kept as checkpoint_<epoch>.pth\n"
        "(e.g. a WSD branch point; 19 = after the 20th epoch).",
    )

    cfg_args = parser.add_argument_group("Runtime [optional]")
    cfg_args.add_argument(
        "--optimizer-cudagraphs",
        action="store_true",
        default=None,  # omitted flag: keep a config file's value
        help="Opt into CUDA graph replay for optimizer updates; requires --compile-optimizer and CUDA.",
    )
    cfg_args.add_argument(
        "--no-sync-batchnorm",
        action="store_false",
        default=None,  # omitted flag: keep a config file's value
        dest="sync_batchnorm",
        help="Under multi-GPU DDP, keep per-GPU BatchNorm statistics instead of converting BatchNorm to SyncBatchNorm\n"
        "(SyncBatchNorm synchronises every BatchNorm layer across GPUs in each step; config key sync_batchnorm).",
    )
    cfg_args.add_argument(
        "--compile-optimizer",
        action="store_true",
        default=None,  # omitted flag: keep a config file's value
        dest="compile_optimizer",
        help="Compile optimizer updates with tensor learning rates; model compilation is controlled separately.",
    )
    cfg_args.add_argument(
        "--cuda-prefetch",
        action="store_true",
        dest="dataloader_builder_kwargs.cuda_prefetch",
        help="Stage one CPU batch ahead on a CUDA transfer stream (opt-in; uses extra device memory).",
    )
    cfg_args.add_argument(
        "--subsample",
        type=int,
        dest="dataloader_builder_kwargs.subsample",
        default=None,
        required=False,
        help="Subsample the data for training and eval (useful for testing). Default is None (no subsampling).",
    )
    cfg_args.add_argument(
        "--cache",
        type=str,
        dest="dataloader_builder_kwargs.cache",
        default=None,
        required=False,
        help="Cache/Preload datasets for faster dataloading. "
        'Valid options are `None`, "disk", "cpu", "cuda" or "guess".\n'
        "Mainly relevant for inefficiently stored training data or slow filesystems.",
    )
    cfg_args.add_argument(
        "--cache-workers",
        type=int,
        default=None,
        dest="dataloader_builder_kwargs.cache_workers",
        help="Cache construction reader threads; 0 is synchronous, automatic selection is capped at 16.",
    )
    cfg_args.add_argument("--device", type=str, default=None, required=False, help='Device used for training (default="cuda").')
    cfg_args.add_argument(
        "--quantized-training",
        action="store_true",
        dest="quantized_training",
        help="Opt into CUDA INT8 linear training; reports remaining floating-point operations.",
    )
    cfg_args.add_argument(
        "--compile",
        action="store_true",
        default=None,  # omitted flag: keep a config file's value
        dest="compile",
        required=False,
        help="Compile the model using torch.compile for faster execution (default=False).",
    )
    cfg_args.add_argument(
        "--channels-last",
        action="store_true",
        default=None,  # omitted flag: keep a config file's value (None is skipped when merging)
        dest="channels_last",
        required=False,
        help="Train with weights and image batches in channels_last memory format (default=False).",
    )
    cfg_args.add_argument(
        "--freeze-backbone",
        action="store_true",
        default=None,  # omitted flag: keep a config file's value
        dest="freeze_backbone",
        required=False,
        help="Train only the classification head; the backbone stays frozen and in eval mode (default=False).",
    )
    cfg_args.add_argument(
        "--train-only",
        type=str,
        nargs="+",
        default=None,
        dest="train_only",
        help="Train only parameters whose full names match these fnmatch patterns; the rest is frozen, and modules\n"
        "without a trainable parameter stay in eval mode (e.g. classifier.linear.bias).",
    )
    cfg_args.add_argument(
        "--compile-mode",
        choices=MODEL_COMPILE_MODES,
        help="Model compilation mode; requires --compile. Optimizer compilation is configured separately.",
    )
    cfg_args.add_argument(
        "--dtype",
        type=str,
        default=None,
        required=False,
        help="PyTorch data type used for storing images for training/validation (default=float16).\n"
        "The model is always stored in float32, and training is done with autocasting.",
    )
    cfg_args.add_argument(
        "--num_workers",
        type=int,
        dest="dataloader_builder_kwargs.num_workers",
        default=None,
        required=False,
        help="DataLoader workers. Default: 0-16 based on CPUs available to this process; use 0 to load in the main process.",
    )
    cfg_args.add_argument(
        "--seed",
        type=int,
        default=None,
        required=False,
        help="Initialize Python, NumPy and PyTorch RNGs.\nThis is particularly important for reproducible train/validation splits.",
    )
    cfg_args.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        dest="logger_builder_kwargs.verbose",
        default=None,
        required=False,
        help="Print training statistics in the terminal.",
    )

    cli_args = vars(parser.parse_args())

    use_tensorboard = cli_args.pop("tensorboard", False)
    use_wandb = cli_args.pop("wandb", False)

    config_path = cli_args.pop("config")
    resume = cli_args.pop("resume")
    output_val = cli_args.get("output")
    name_val = cli_args.get("name")
    output_dir_val = os.path.abspath(os.path.join(output_val, name_val)) if (output_val and name_val) else None

    # Merge function defaults, YAML, then parsed CLI values.
    defaults_full = defaults_from_function(main)
    config_full = load_yaml_config(config_path, resume=resume, output_dir=output_dir_val)
    cli_full = restructure_cli_args(cli_args)

    args = merge_dicts(defaults_full, config_full, cli_full)

    if args.get("input") is None:
        raise SystemExit("error: the following arguments are required: --input (via CLI or config)")

    # Set reasonable default name for unspecified CLI training runs
    if args.get("name") is None:
        args["name"] = "{}_{}_e{}".format(
            args["model_builder_kwargs"]["model_type"], "fine_tune" if args["model_builder_kwargs"]["fine_tune"] else "full", args["epochs"]
        )

    args["logger_builder_kwargs"]["logger_cls"] = configure_loggers(use_tensorboard=use_tensorboard, use_wandb=use_wandb)

    return args


def run():  # noqa: D103
    main(**cli())


if __name__ == "__main__":
    run()
