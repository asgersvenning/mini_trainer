import json
import os
from collections import Counter
from collections.abc import Callable
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
import torchvision.transforms.v2 as tt
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.optim.swa_utils import get_ema_multi_avg_fn

from mini_trainer import get_logger
from mini_trainer.data import (
    SaltAndPepper,
    create_metadata,
    get_dataset_dataloader,
    get_inference_dataloader,
    get_metadata,
    get_shard_dataloaders,
    is_shard_root,
    parse_class_spec,
)
from mini_trainer.logging import MultiLogger
from mini_trainer.modeling import Classifier, EMATeacher, backbone, classification_module, ema_lambda_per_update
from mini_trainer.training import EMLACrossEntropy, class_weight_distribution_regularization
from mini_trainer.utils import (
    broadcast_from_master,
    cosine_schedule_with_warmup,
    poly_schedule_with_warmup,
)


class _WSDLambdaLR(torch.optim.lr_scheduler.LambdaLR):
    """``LambdaLR`` that keeps ``decay_start_step`` out of its state: it describes this run's schedule, so a restored
    checkpoint (perhaps from a run of another length) must not overwrite it, and checkpoints keep LambdaLR's keys."""

    def __init__(self, optimizer, lr_lambda, decay_start_step: int):  # noqa: D107
        self.decay_start_step = decay_start_step
        super().__init__(optimizer, lr_lambda)

    def state_dict(self):  # noqa: D102
        state = super().state_dict()
        state.pop("decay_start_step", None)
        return state

    def load_state_dict(self, state_dict):  # noqa: D102
        decay_start_step = self.decay_start_step
        super().load_state_dict(state_dict)
        self.decay_start_step = decay_start_step


def _wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: float,
    steps_per_epoch: int,
    min_factor: float,
    start_factor: float,
    pretrained_backbone: bool,
    decay_epochs: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup-stable-decay schedules for ``BaseBuilder.build_lr_scheduler(schedule="wsd")``.

    Warmup is the cosine schedule's (the head from ``start_factor``, a pretrained backbone at zero). Both groups then
    hold their base rate until ``decay_start_step``, and decay to ``min_factor`` with the cosine schedule's own formula,
    so a decay that starts when warmup ends reproduces that schedule exactly.
    """
    total = epochs * steps_per_epoch
    warmup_steps = round(warmup_epochs * steps_per_epoch)
    decay_start = max(warmup_steps, total - round(decay_epochs * steps_per_epoch))
    warmup = cosine_schedule_with_warmup(total, warmup_steps, start_factor, min_factor)
    decay = cosine_schedule_with_warmup(total - decay_start, 0, 1.0, min_factor)

    def head_schedule(step: int) -> float:
        if step < warmup_steps:
            return warmup(step)
        return 1.0 if step < decay_start else decay(step - decay_start)

    def backbone_schedule(step: int) -> float:
        return 0.0 if step < warmup_steps else head_schedule(step)

    lr_lambdas = [
        head_schedule if not pretrained_backbone or "head" in grp.get("name", "head") else backbone_schedule
        for grp in optimizer.param_groups
    ]
    return _WSDLambdaLR(optimizer, lr_lambdas, decay_start)


class BaseBuilder:
    """Construction hooks for training and inference.

    Subclass and override individual methods to customize components while keeping
    the entry point's construction, checkpoint and training lifecycle.
    """

    def __init__(self):  # noqa: D107
        pass

    @staticmethod
    def build_class_spec(path: str | None = None, dir: str | None = None, species: bool = False, *args, **kwargs):
        """Load a class-specification dictionary or derive one from ``dir``.

        ``dir`` accepts class directories or supported metadata Parquet files.
        When ``path`` is supplied, write the resulting specification there.
        """
        if args or kwargs:
            raise ValueError(
                f"`BaseBuilder.spec_model_dataloader` expects only `path` and `dir`, "
                f"but got {len(args)} additional positional arguments ({args}) "
                f"and {len(kwargs)} additional keyword arguments ({list(kwargs.keys())})."
            )
        return parse_class_spec(path=path, dir=dir, species=species)

    @staticmethod
    def build_model(
        fine_tune: bool = False, cls: type[Classifier] = Classifier, fine_tune_dtype: torch.dtype = torch.bfloat16, **kwargs: Any
    ) -> tuple[nn.Module, Callable[[torch.Tensor], torch.Tensor]]:
        """Build ``cls`` and return its model and preprocessing callable.

        Remaining keywords are forwarded to ``cls.build``. Fine-tuning freezes the
        backbone parameters and converts it and preprocessing to ``fine_tune_dtype``;
        it does not independently freeze running-statistic buffers.
        """
        if fine_tune:
            kwargs["preprocess_dtype"] = fine_tune_dtype
        model, model_preprocess = cls.build(**kwargs)
        if fine_tune:
            _backbone = backbone(model)
            _backbone.requires_grad_(False)
            _backbone.to(dtype=fine_tune_dtype)
            for param in _backbone.parameters():
                param.requires_grad_(False)

        return model, model_preprocess

    @staticmethod
    def build_dataloader(
        input_dir: str,
        output_dir: str | None,
        cls2idx: dict[str, int],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        resize_size: int,
        data_index: str | None = None,
        splits: tuple[str, ...] = ("train", "val"),
        num_workers: int | None = None,
        subsample: int | None = None,
        cache: int | str | None = None,
        train_proportion: float = 0.9,
        labels: Any | None = None,
        num_classes: int | None = None,
        hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
        drop_unknown_classes: bool = False,
        **kwargs,
    ):
        """Return training labels followed by one loader per requested split.

        Load ``data_index`` or derive metadata from ``input_dir`` on the primary
        rank, then broadcast it. Split names select matching prefixes in metadata.
        ``drop_unknown_classes`` removes rows whose class (at any level) is not in
        ``cls2idx``, e.g. species excluded by a class-count floor; otherwise such rows
        are kept (a shard set raises instead; with the option it leaves out rows by their leaf class).
        Remaining keywords pass to ``get_dataset_dataloader`` (``get_shard_dataloaders`` for a shard set).
        """

        if is_shard_root(input_dir):
            unsupported = {"data_index": data_index, "subsample": subsample, "cache": cache}
            unsupported |= {k: kwargs.pop(k, None) for k in ("sampling_weights", "sampling_seed", "resample")}
            if any(v not in (None, 0, 0.0) for v in unsupported.values()):
                raise ValueError(f"Shard sets do not support {[k for k, v in unsupported.items() if v not in (None, 0, 0.0)]}.")
            power = kwargs.pop("class_sampling_power", None)
            if power:  # opt-in class-weighted draws of the training split (ShardDataset); seeded by shard_seed
                kwargs["class_sampling_power"] = power
            loaders = get_shard_dataloaders(
                input_dir,
                cls2idx,
                resize_size,
                modes=splits,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                hook=hook,
                drop_unknown_classes=drop_unknown_classes,
                **kwargs,
            )
            return None, *loaders

        def _resolve_metadata():
            if data_index is None:
                metadata = create_metadata(directory=input_dir, cls2idx=cls2idx, labels=labels, train_proportion=train_proportion)
                index_path = (
                    os.path.join(output_dir, "data_index.json")
                    if output_dir is not None
                    else NamedTemporaryFile(suffix="data_index.json", delete=False).name
                )
                if not os.path.exists(index_path):
                    with open(index_path, "w") as f:
                        json.dump(metadata, f)
            else:
                metadata = get_metadata(data_index, cls2idx=cls2idx)
            return metadata

        metadata = broadcast_from_master(_resolve_metadata)
        if drop_unknown_classes:
            known = [c is not None and not (isinstance(c, (list, tuple)) and any(v is None for v in c)) for c in metadata["class"]]
            if not all(known):
                get_logger().info(f"Dropping {known.count(False)} of {len(known)} rows whose class is outside the class specification.")
                metadata = {k: [v for v, keep in zip(values, known) if keep] for k, values in metadata.items()}
        metasplits = metadata["split"].copy()
        metadata = [
            {k: [vi for vi, s in zip(v, metasplits) if s.startswith(split.strip().lower())] for k, v in metadata.items()}
            for split in splits
        ]
        datasets, loaders = get_dataset_dataloader(
            *metadata,
            resize_size=resize_size,
            modes=splits,
            batch_size=batch_size,
            num_workers=num_workers,
            subsample=subsample,
            device=device,
            dtype=dtype,
            cache=cache,
            hook=hook,
            **kwargs,
        )

        return metadata[0]["class"], *loaders

    @staticmethod
    def build_shard_inference_dataloader(
        root: str,
        split: str,
        cls2idx: dict,
        resize_size: int,
        batch_size: int,
        device: torch.device,
        num_workers: int | None = None,
        hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
        resize_method: str = "squash",
        read_size: int | None = None,
        prefetch_factor: int | None = None,
        multiprocessing_context: str | None = None,
        shard_label_columns: list[str] | None = None,
        **kwargs,
    ):
        """Build a loader of ``(images, raw labels, keys)`` for one evaluation split of a shard set.

        ``shard_label_columns`` names the manifest columns read as the raw labels (as in training)."""
        if split.strip().lower() == "train":
            raise ValueError("Prediction reads an evaluation split of a shard set, not 'train' (its reader crops at random).")
        return get_shard_dataloaders(
            root,
            cls2idx,
            resize_size,
            modes=(split,),
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            multilabel=isinstance(next(iter(cls2idx.values())), dict),
            hook=hook,
            resize_method=resize_method,
            read_size=read_size,
            prefetch_factor=prefetch_factor,
            multiprocessing_context=multiprocessing_context,
            with_keys=True,
            shard_label_columns=shard_label_columns,
        )[0]

    @staticmethod
    def build_inference_dataloader(
        images: list[str],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        resize_size: int,
        num_workers: int | None = None,
        subsample: int | None = None,
        hook: Callable[[torch.Tensor], torch.Tensor] | None = None,
        preprocess: Callable[[torch.Tensor], torch.Tensor] | None = None,
        data_index: str | None = None,
        splits: tuple[str, ...] = ("train", "val"),
        cache: int | str | None = None,
        train_proportion: float = 0.9,
        labels: Any | None = None,
        num_classes: int | None = None,
        **kwargs,
    ):
        return get_inference_dataloader(
            images=images,
            resize_size=resize_size,
            batch_size=batch_size,
            num_workers=num_workers,
            subsample=subsample,
            device=device,
            dtype=dtype,
            hook=hook,
            **kwargs,
        )[1]

    @staticmethod
    def build_augmentation(dtype: torch.dtype):
        """Return augmentations applied before model-specific preprocessing.

        The default loader supplies batched RGB uint8 images. The training loop
        applies this pipeline before scaling/normalization in ``preprocess``.
        Custom loaders and builders must agree on their input dtype and range.

        Returns:
            A composition of augmentations.
        """
        return tt.Compose(
            [
                SaltAndPepper(proportion=(0.001, 0.05), probability=0.75),
                tt.RandomHorizontalFlip(),
                tt.RandomVerticalFlip(),
                tt.RandomRotation(15),
                tt.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            ]
        )

    @staticmethod
    def parameter_groups(
        model: nn.Module,
        head_lr: float,
        backbone_lr: float,
        head_weight_decay: float,
        backbone_weight_decay: float,
        decay_all: bool = False,
        head_muon: bool = True,
    ) -> list[dict[str, Any]]:
        """Group trainable parameters by head/backbone, decay and Muon eligibility.

        ``model._backbone_output_name`` identifies the head. Head parameter names
        containing ``linear`` or ``layer`` select the no-Muon group, or every head
        parameter does when ``head_muon`` is False; normalization parameters, weight
        parametrizations and biases receive no weight decay unless ``decay_all`` is
        set; a cosine head's shared ``global_scale`` is never on Muon and never decayed. A detached learned head's
        ``g`` and ``b`` (``detached_linear``) go where a learned head's row norms and biases go.
        Frozen parameters are excluded.
        """
        if not hasattr(model, "_backbone_output_name"):
            raise AttributeError("Model does not have `_backbone_output_name` attribute to identify the head.")
        head_attr_name = getattr(model, "_backbone_output_name")
        if not isinstance(head_attr_name, str):
            raise TypeError(f"`model._backbone_output_name` must be a string, got {type(head_attr_name)}.")
        try:
            head_module = model.get_submodule(head_attr_name)  # dotted paths: e.g. timm's head.fc
        except AttributeError as error:
            raise AttributeError(f'Model does not have a submodule "{head_attr_name}" as specified by `_backbone_output_name`.') from error
        if not isinstance(head_module, nn.Module):
            raise TypeError(f'The attribute "{head_attr_name}" (value of `_backbone_output_name`) must be an nn.Module.')

        norm_cls = (
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.LayerNorm,
            nn.GroupNorm,
            nn.InstanceNorm1d,
            nn.InstanceNorm2d,
            nn.InstanceNorm3d,
            nn.SyncBatchNorm,
        )
        norm_param_ids = set(id(p) for m in model.modules() if isinstance(m, norm_cls) for p in m.parameters(recurse=False))
        head_module_param_ids = set(id(p) for p in head_module.parameters())

        param_groups = {
            "head": {"params": [], "lr": head_lr, "weight_decay": head_weight_decay},
            "backbone": {"params": [], "lr": backbone_lr, "weight_decay": backbone_weight_decay},
        }

        n_params = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            grp_name = "head" if id(p) in head_module_param_ids else "backbone"
            # Keep final classifier layers (or, without head_muon, the whole head) on the auxiliary optimizer, not Muon.
            shared_scale = name.endswith("global_scale")
            if grp_name == "head" and (not head_muon or "linear" in name or "layer" in name or shared_scale):
                new_grp_name = f"{grp_name}_nomuon"
                if new_grp_name not in param_groups:
                    param_groups[new_grp_name] = {
                        "params": [],
                        "lr": param_groups[grp_name]["lr"],
                        "weight_decay": param_groups[grp_name]["weight_decay"],
                    }
                grp_name = new_grp_name
            # A detached learned head's g is grouped as a learned head's row norm (a weight parametrization).
            row_norm = "parametrizations.weight" in name or name.endswith("detached_linear.scale")
            if shared_scale or (not decay_all and (row_norm or id(p) in norm_param_ids or name.endswith(".bias"))):
                new_grp_name = f"{grp_name}_nodecay"
                if new_grp_name not in param_groups:
                    param_groups[new_grp_name] = {"params": [], "lr": param_groups[grp_name]["lr"], "weight_decay": 0}
                grp_name = new_grp_name
            n_params += 1
            param_groups[grp_name]["params"].append(p)

        param_groups = [grp for k, grp in param_groups.items() if len(grp["params"]) > 0 and grp.update({"name": k}) is None]
        if len(param_groups) == 0 and n_params > 0:
            raise RuntimeError(f"No parameter groups detected for model with {n_params} trainable parameters!")

        return param_groups

    @classmethod
    def build_optimizer(
        cls,
        model: nn.Module,
        optimizer_cls: type[torch.optim.Optimizer],
        lr: float,
        weight_decay: float,
        backbone_lr: float | None = None,
        backbone_weight_decay: float | None = None,
        decay_all: bool = False,
        head_muon: bool = True,
        **optimizer_kwargs,  # Other optimizer_cls arguments (e.g., betas, eps for AdamW)
    ) -> torch.optim.Optimizer:
        """Construct the optimizer from named head/backbone parameter groups.

        Only trainable parameters participate; ``model._backbone_output_name``
        identifies the head. ``decay_all`` also decays normalization parameters,
        biases and weight parametrizations; ``head_muon=False`` keeps the whole head
        off Muon. Forward remaining keywords to ``optimizer_cls``.
        """
        head_lr = lr
        backbone_lr = backbone_lr or head_lr / 3
        head_weight_decay = weight_decay
        backbone_weight_decay = backbone_weight_decay or head_weight_decay

        param_groups = cls.parameter_groups(
            model,
            head_lr=head_lr,
            backbone_lr=backbone_lr,
            head_weight_decay=head_weight_decay,
            backbone_weight_decay=backbone_weight_decay,
            **({"decay_all": True} if decay_all else {}),
            **({"head_muon": False} if not head_muon else {}),
        )

        if not param_groups and not list(model.parameters()):  # Model has no parameters
            final_params_for_optimizer = []  # Optimizer on empty list
        elif not param_groups and list(model.parameters()):  # Should be caught by group_parameters warning.
            raise ValueError("Model has parameters, but group_parameters returned no groups. This indicates an issue.")
        else:
            final_params_for_optimizer = param_groups

        # Default LR for the optimizer itself (used if a group has no LR or if not using groups)
        if "lr" not in optimizer_kwargs:
            optimizer_kwargs["lr"] = head_lr

        return optimizer_cls(params=final_params_for_optimizer, **optimizer_kwargs)

    @staticmethod
    def build_scaler(device: torch.device | str, init_scale: float = 2**14, growth_interval: int = 100, **kwargs):
        if isinstance(device, torch.device):
            device = device.type
        return GradScaler(device=device, init_scale=init_scale, growth_interval=growth_interval, **kwargs)

    @staticmethod
    def build_ema(
        enable: bool,
        model: torch.nn.Module,
        epochs: int,
        steps_per_epoch: int,
        device: torch.types.Device,
        update_rate: int = 1,
        epoch_halflife: float | int | None = None,
        decay_rate: float | None = None,
        distill_start: int | None = None,
        use_buffers: bool = True,
        **kwargs,
    ):
        """Produces a Exponential Moving Average (EMA) copy
        of the provided model, with a decay rate derived
        from the given half-life in fractional epochs.

        Args:
            enable: Flag to enable EMA.
            model: The model to track.
            epochs: Total number of epochs that ``model`` is trained for.
            steps_per_epoch: Number of steps per epoch (training phase only).
            device: Device of the model. TODO: This should be inferred from the model.
            update_rate: How often the EMA is updated with a snapshot of the ``model`` weights.
            epoch_halflife: Number of fraction epochs after which the EMA is only 50% of what it was:
                EMA(t + epoch_halflife) = EMA(t) * 0.5 + X
            decay_rate: If specified, manually overrides the decay rate
                calculated from the `update_rate` and half-life.
            distill_start: When EMA distillation/self-supervision starts in fractional epochs.
                Defaults to two epochs or a maximum of 5000 steps (batches).
            use_buffers: Passed to ``torch.optim.swa_utils.AveragedModel`` (default=True).
            **kwargs: Additional arguments passed to ``mini_trainer.builders.EMATeacher``
                or ``torch.optim.swa_utils.AveragedModel``.

        Returns:
            The EMA copy tracking the original model.
        """
        default_step_halflife = min(epochs * steps_per_epoch, 5000)
        if decay_rate is None:
            if epoch_halflife is None:
                step_halflife: float = (epochs * steps_per_epoch) ** (1 / 2) / 2
                epoch_halflife = step_halflife / steps_per_epoch
                default_ratio = step_halflife / default_step_halflife
                if not ((1 / 5) < default_ratio < 5):
                    get_logger().info(
                        f"EMA decay rate half-life is very low/high: {epoch_halflife:.2f} epochs, which "
                        f"is {default_ratio:.1f}X the default ({default_step_halflife / steps_per_epoch:.2f} epochs)."
                    )
            decay_rate = ema_lambda_per_update(epoch_halflife * steps_per_epoch, update_rate)
        if distill_start is None:
            distill_start = min(default_step_halflife, 2 * steps_per_epoch)
        else:
            distill_start = round(distill_start * steps_per_epoch)
        return EMATeacher(
            enable=enable,
            total_steps=epochs * steps_per_epoch,
            distill_start=distill_start,
            update_rate=update_rate,
            model=model,
            device=device,
            multi_avg_fn=get_ema_multi_avg_fn(decay_rate),
            use_buffers=use_buffers,
        )

    @staticmethod
    def build_criterion(
        *args,
        num_classes: int,
        weighted: bool = False,
        labels: np.ndarray | torch.Tensor | list | tuple | None = None,
        label_smoothing: float | None = None,
        device: torch.types.Device | None = None,
        dtype: torch.dtype | None = None,
        **kwargs,
    ):
        """Build smoothed cross entropy, or EMLA when weighted labels are supplied.

        Label smoothing defaults to ``1 / num_classes``. The EMLA branch counts
        labels in class-index order, including zero-count classes.
        """
        if label_smoothing is None:
            label_smoothing = 1 / num_classes
        if not weighted or labels is None:
            return nn.CrossEntropyLoss(*args, label_smoothing=label_smoothing, **kwargs)
        if not isinstance(labels, (list, tuple)):
            labels = labels.tolist()
        counts = Counter(labels)
        counts = [counts.get(i, 0) for i in range(num_classes)]
        return EMLACrossEntropy(class_frequencies=counts, label_smoothing=label_smoothing, device=device, *args, **kwargs)

    @staticmethod
    def build_regularizer(strength: float = 1e-3, *args, **kwargs):
        strength = float(strength)
        if strength == 0.0:
            return lambda x: 0

        def func(model):
            llw = classification_module(model).last_layer_weights
            if isinstance(llw, torch.Tensor):
                llw = [llw]
            return sum(strength * class_weight_distribution_regularization(w) for w in llw)

        return func

    @staticmethod
    def build_lr_scheduler(
        optimizer: torch.optim.Optimizer,
        epochs: int,
        warmup_epochs: float,
        steps_per_epoch: int,
        min_factor: float = 1e-3,
        start_factor: float = 1e-4,
        pretrained_backbone: bool = True,
        schedule: str = "cosine",
        decay_epochs: float | None = None,
        poly_power: float | None = None,
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Build per-step cosine schedules with warmup for named parameter groups.

        Head groups warm up from ``start_factor``. A pretrained backbone stays at
        zero learning rate during head warmup, then starts its own cosine decay.
        The optimizer supplies the base learning rates; both schedules end at
        ``min_factor`` times those rates.

        ``schedule="wsd"`` (warmup-stable-decay, opt-in) keeps the peak rate after
        warmup and runs the same cosine decay over the last ``decay_epochs`` only.
        A run can then be extended (resume with a larger ``epochs``) or branched
        into cooldowns of several lengths (``checkpoint`` from the stable phase,
        a new ``name`` and ``epochs``) without warming up again. A decay longer than
        the time after warmup starts when warmup ends, so ``decay_epochs >= epochs -
        warmup_epochs`` gives the cosine schedule exactly. The returned scheduler
        records the first decay step as ``decay_start_step``.

        ``schedule="poly"`` (opt-in) is the cosine schedule with the decay shape changed only: the same warmup and
        peak, then ``min_factor + (1 - min_factor) * (1 - progress) ** poly_power`` over the same steps (nnU-Net's
        poly decay: ``poly_power`` 0.9, the default, with ``min_factor`` 0; 1.0 is linear). ``warmup_epochs=0``
        starts any schedule at its peak.
        """
        if schedule not in ("cosine", "wsd", "poly"):
            raise ValueError(f"Unknown learning-rate schedule {schedule!r}; expected 'cosine', 'wsd' or 'poly'.")
        if poly_power is not None and schedule != "poly":
            raise ValueError("poly_power applies to schedule='poly' only.")
        if schedule == "poly" and (poly_power if poly_power is not None else 0.9) <= 0:
            raise ValueError(f"poly_power must be positive, not {poly_power}.")
        if schedule == "wsd":
            if decay_epochs is None or decay_epochs <= 0:
                raise ValueError("schedule='wsd' needs decay_epochs > 0.")
            return _wsd_scheduler(
                optimizer, epochs, warmup_epochs, steps_per_epoch, min_factor, start_factor, pretrained_backbone, decay_epochs
            )
        if decay_epochs is not None:
            raise ValueError("decay_epochs applies to schedule='wsd' only.")
        if schedule == "poly":
            power = 0.9 if poly_power is None else float(poly_power)

            def shape(total: int, warmup: int, start: float, end: float):
                return poly_schedule_with_warmup(total, warmup, start, end, power)

        else:
            shape = cosine_schedule_with_warmup
        warmup_steps = round(warmup_epochs * steps_per_epoch)
        head_schedule = shape(epochs * steps_per_epoch, warmup_steps, start_factor, min_factor)

        if pretrained_backbone:

            def backbone_schedule(step: int):
                if step < warmup_steps:
                    return 0.0  # Completely frozen during head warmup

                # Re-align step count so backbone starts its decay from index 0
                # after warmup finishes
                return shape(
                    epochs * steps_per_epoch - warmup_steps,  # Backbone trains for fewer total steps
                    0,
                    1.0,
                    min_factor,
                )(step - warmup_steps)

        else:
            backbone_schedule = head_schedule

        lr_lambdas = []
        for grp in optimizer.param_groups:
            lr_lambdas.append(head_schedule if "head" in grp.get("name", "head") else backbone_schedule)

        return torch.optim.lr_scheduler.LambdaLR(optimizer=optimizer, lr_lambda=lr_lambdas)

    @staticmethod
    def build_logger(**kwargs):
        return MultiLogger(**kwargs)


class AutoEmbedder(nn.Module):  # noqa: D101 TODO
    def __init__(self, original_model: Classifier):  # noqa: D107
        super().__init__()
        self.original_model = original_model
        self.embeddings = None
        self._hook_handle = None

        # Attempt to find the final nn.Linear layer
        last_linear_layer = None
        for module in self.original_model.modules():
            if isinstance(module, nn.Linear):
                last_linear_layer = module

        if last_linear_layer is None:
            if isinstance(self.original_model, nn.Linear):  # Model itself is Linear
                last_linear_layer = self.original_model
            else:  # Check last child
                children = list(self.original_model.children())
                if children and isinstance(children[-1], nn.Linear):
                    last_linear_layer = children[-1]
                else:
                    raise ValueError("Could not automatically find a final nn.Linear layer to hook.")

        self._hook_handle = last_linear_layer.register_forward_hook(self._capture_embeddings_hook)

    def _capture_embeddings_hook(self, module, input_args, output):
        # input_args[0] is the input tensor to the hooked nn.Linear layer
        if input_args:
            self.embeddings = input_args[0].detach()  # .clone() if modification is a concern

    def forward(self, x):
        self.embeddings = None  # Reset
        predictions = self.original_model(x)
        return predictions, self.embeddings

    def remove_hook(self):
        if self._hook_handle:
            self._hook_handle.remove()
            self._hook_handle = None

    def __del__(self):
        self.remove_hook()
