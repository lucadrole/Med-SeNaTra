import math

import lightning.pytorch as pl
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.segmentation import DiceScore
import torch
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR, LambdaLR
from monai.inferers import sliding_window_inference
from monai.metrics import HausdorffDistanceMetric, SurfaceDistanceMetric

from ..networks.medsenatra import MedSeNaTra
from ..utils.losses import SoftDiceLoss
from ..datamodules.transforms import RandomElasticDeformBatch


class SeNaTraSegmentationModule(pl.LightningModule):
    """LightningModule wrapper around MedSeNaTra.

    Arguments are declared flat (one per knob) so LightningCLI exposes each of
    them individually in configs / on the CLI, e.g.::

        model:
          init_args:
            variant: B
            num_classes: 14
            upsampling: {strategy: bilinear_interpolation}

    The friendly dict-valued names here (``backbone``, ``auxiliary_heads``,
    ``upsampling``, ``multiscale_fusion``) map onto MedSeNaTra's ``*_kwargs`` /
    ``*_args`` constructor arguments.
    """

    def __init__(
        self,
        variant: str = "T",
        img_size: int = 256,
        patch_size: int = 4,
        num_classes: int = 10,
        in_channels: int = 3,
        spatial_dims: int = 2,
        backbone: dict = {},
        auxiliary_heads: dict = {"head_s1": False, "head_s2": False, "aux_hidden_dim": 256},
        upsampling: dict = {"strategy": "pixel_maps"},
        multiscale_fusion: dict = {"enabled": False},
        load_backbone_ckp: bool = False,
        backbone_ckpt_path: str = "",
        load_up_to_stage: str = "s2",
        load_full_model_ckp: bool = False,
        full_model_ckpt_path: str = "",
        sparse_maps: bool = False,
        verbose: bool = True,
        loss_weights: dict = {
            "ce": 1.0,
            "dice": 1.0,
            "aux_ce_s2": 0.0,
            "aux_dice_s2": 0.0,
            "aux_ce_s1": 0.0,
            "aux_dice_s1": 0.0,
            "dice_include_background": False,
            "dice_smooth": 1e-5,
        },
        lr: float = 1e-4,
        weight_decay: float = 0.05,
        warmup_epochs: int = 0,
        min_lr: float = 1e-6,
        backbone_lr_mult: float = 1.0,
        elastic_deform = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = MedSeNaTra(
            variant=variant,
            img_size=img_size,
            patch_size=patch_size,
            num_classes=num_classes,
            in_channels=in_channels,
            spatial_dims=spatial_dims,
            backbone_kwargs=backbone,
            auxilliary_heads_kwargs=auxiliary_heads,
            upsampling_kwargs=upsampling,
            multiscale_fusion_args=multiscale_fusion,
            load_backbone_ckp=load_backbone_ckp,
            backbone_ckpt_path=backbone_ckpt_path,
            load_up_to_stage=load_up_to_stage,
            load_full_model_ckp=load_full_model_ckp,
            full_model_ckpt_path=full_model_ckpt_path,
            sparse_maps=sparse_maps,
            verbose=verbose,
        )


        if self.hparams.verbose:
            total = sum(p.numel() for p in self.parameters())
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            frozen = total - trainable
            print(f"[Freeze summary] Total: {total:,} | Trainable: {trainable:,} | Frozen: {frozen:,}")
        
        # Sliding-window inference config for 3D whole-volume evaluation.
        self.sw_batch_size = 4
        self.sw_overlap = 0.25
        self.sw_mode = "gaussian"

        # online elastic deform
        self.elastic_deform = None
        if self.hparams.elastic_deform:
            if spatial_dims == 3:
                raise NotImplementedError(
                    "elastic_deform is not supported for spatial_dims=3 yet "
                    "(RandomElasticDeformBatch is 2D-only)."
                )
            if verbose: print("Activating elastic deformation augmentation for segmentation training.")
            self.elastic_deform = RandomElasticDeformBatch(p=0.5, sigma=20.0, alpha=1000.0, lowres=False)

        # loss functions
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = SoftDiceLoss(num_classes=num_classes, include_background=self.hparams.loss_weights.get("dice_include_background", False), smooth=self.hparams.loss_weights.get("dice_smooth", 1e-5))

        # metrics
        self.train_dice = DiceScore(num_classes=num_classes, average='macro', input_format='index', include_background=False, sync_on_compute=False)
        self.val_dice = DiceScore(num_classes=num_classes, average='macro', input_format='index', include_background=False, sync_on_compute=False)
        self.val_volume_dice = DiceScore(num_classes=num_classes, average='macro', input_format='index', include_background=False, sync_on_compute=False)
        self.test_dice = DiceScore(num_classes=num_classes, average='macro', input_format='index', include_background=False, sync_on_compute=False)
        self.test_volume_dice = DiceScore(num_classes=num_classes, average='macro', input_format='index', include_background=False, sync_on_compute=False)

        # to-do: 2D to 3D weight init
    
    def forward(self, x, a_ups_override=None):
        outputs_dict = self.model(x, a_ups_override=a_ups_override)
        return outputs_dict
    
    def training_step(self, batch, batch_idx):
        imgs, masks = batch

        # online elastic deform
        if self.elastic_deform is not None:
            imgs, masks = self.elastic_deform(imgs, masks)
            self._last_training_batch = (imgs, masks) # for visualisation

        # forward pass
        outputs = self.forward(imgs)

        # losses
        losses = self._compute_loss(logits=outputs["logits"], aux_logits_s2=outputs.get("aux_logits_s2"), aux_logits_s1=outputs.get("aux_logits_s1"), masks=masks)
        # metrics
        preds = torch.argmax(outputs["logits"], dim=1)


        # logging
        self.log("train_ce", losses["ce"], on_step=True, on_epoch=True, sync_dist=True, prog_bar=False)
        self.log("train_dice_loss", losses["dice"], on_step=True, on_epoch=True, sync_dist=True, prog_bar=False)
        self.log("train_loss", losses["loss"], on_step=True, on_epoch=True, sync_dist=True, prog_bar=True)
        if losses["aux_loss_s2"] is not None:
            self.log("train_aux_loss_s2", losses["aux_loss_s2"], on_step=True, on_epoch=True, sync_dist=True, prog_bar=False)
        if losses["aux_loss_s1"] is not None:
            self.log("train_aux_loss_s1", losses["aux_loss_s1"], on_step=True, on_epoch=True, sync_dist=True, prog_bar=False)


        self.train_dice.update(preds, masks) 
        self.log("train_dice_epoch", self.train_dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        # Learning rate(s). With discriminative LR there are two named param groups
        # ("new" = fresh params at full lr, "pretrained" = transferred backbone at
        # lr*mult with its own warmup); log the backbone group separately so its
        # distinct schedule is visible. Otherwise just log the single group's lr.
        groups = {g.get("name", i): g["lr"] for i, g in enumerate(self.trainer.optimizers[0].param_groups)}
        if "pretrained" in groups and "new" in groups:
            self.log("learning_rate", groups["new"], on_step=True, on_epoch=False, prog_bar=True)
            self.log("learning_rate_backbone", groups["pretrained"], on_step=True, on_epoch=False, prog_bar=False)
        else:
            self.log("learning_rate", groups[next(iter(groups))], on_step=True, on_epoch=False, prog_bar=True)

        return losses["loss"] # maybe i can return all?

    def validation_step(self, batch, batch_idx):
        imgs, masks = batch
        # forward pass
        outputs = self.forward(imgs)
        losses = self._compute_loss(logits=outputs["logits"], aux_logits_s2=outputs.get("aux_logits_s2"), aux_logits_s1=outputs.get("aux_logits_s1"), masks=masks)
        preds = torch.argmax(outputs["logits"], dim=1)  # [B, H, W]


        # logging
        self.log("val_ce", losses["ce"], on_step=False, on_epoch=True, sync_dist=True, prog_bar=False)
        self.log("val_dice_loss", losses["dice"], on_step=False, on_epoch=True, sync_dist=True, prog_bar=False)
        self.log("val_loss", losses["loss"], on_step=False, on_epoch=True, sync_dist=True, prog_bar=True)
        if losses["aux_loss_s2"] is not None:
            self.log("val_aux_loss_s2", losses["aux_loss_s2"], on_step=False, on_epoch=True, sync_dist=True, prog_bar=False)
        if losses["aux_loss_s1"] is not None:
            self.log("val_aux_loss_s1", losses["aux_loss_s1"], on_step=False, on_epoch=True, sync_dist=True, prog_bar=False)

        self.val_dice.update(preds, masks)
        self.log("val_dice_epoch", self.val_dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return losses["loss"]
    
    def on_validation_epoch_end(self):
        '''Taking care of the volumes - distributed across GPUs'''
        if not hasattr(self.trainer.datamodule, 'val_dataset'):
            print("Warning: No validation dataset found for volume-level Dice computation")
            return
        
        # Process first validation dataset 
        val_dataset = self.trainer.datamodule.val_dataset
        if val_dataset is not None:
            self._compute_volume_dice(val_dataset, dataset_name="val_t1", log_name="val_volume_dice")
        
        # Process second validation dataset if available
        if hasattr(self.trainer.datamodule, 'val_dataset_2') and self.trainer.datamodule.val_dataset_2 is not None:
            val_dataset_2 = self.trainer.datamodule.val_dataset_2
            val_dataset_2_name = getattr(self.trainer.datamodule, 'val_2_name', 't2')
            self._compute_volume_dice(val_dataset_2, dataset_name=f"val_{val_dataset_2_name}", log_name=f"val_volume_dice_{val_dataset_2_name}")

    
    def _split_pretrained_params(self):
        """Partition trainable params into (pretrained, new).

        ``pretrained`` = backbone params that were actually initialised from the
        loaded checkpoint (respecting the stage cutoff); everything else — the
        fresh stages, seg head, aux heads, fusion, upsampler — is ``new``.
        """
        loaded = getattr(self.model, "_loaded_backbone_param_names", set())
        bb_prefix = "model.backbone."
        pretrained, new = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_pretrained = name.startswith(bb_prefix) and name[len(bb_prefix):] in loaded
            (pretrained if is_pretrained else new).append(p)
        return pretrained, new

    @staticmethod
    def _warmup_cosine_lambda(base_lr, min_lr, warmup_epochs, max_epochs, do_warmup):
        """Per-group LR multiplier: (optional) linear warmup then cosine decay.

        Returned factor multiplies the group's base LR. With ``do_warmup`` the
        factor ramps from ``min_lr/base_lr`` up to 1.0 over ``warmup_epochs``;
        without it the group sits at full LR through the warmup window. After the
        warmup boundary both decay cosine-wise to ``min_lr/base_lr`` — so groups
        anneal in lockstep once the pretrained group has caught up.
        """
        floor = min_lr / base_lr
        cos_span = max(1, max_epochs - warmup_epochs)

        def fn(epoch):
            if epoch < warmup_epochs:
                if do_warmup:
                    return floor + (1.0 - floor) * (epoch / max(1, warmup_epochs))
                return 1.0
            progress = min(max((epoch - warmup_epochs) / cos_span, 0.0), 1.0)
            cos = 0.5 * (1.0 + math.cos(math.pi * progress))
            return floor + (1.0 - floor) * cos

        return fn

    def _configure_discriminative_optimizers(self, pretrained, new):
        lr = self.hparams.lr
        min_lr = self.hparams.min_lr
        mult = self.hparams.backbone_lr_mult
        warmup_epochs = self.hparams.warmup_epochs
        max_epochs = self.trainer.max_epochs

        bb_lr = lr * mult
        optimizer = torch.optim.AdamW(
            [
                {"params": pretrained, "lr": bb_lr, "name": "pretrained"},
                {"params": new, "lr": lr, "name": "new"},
            ],
            lr=lr,
            betas=(0.9, 0.999),
            weight_decay=self.hparams.weight_decay,
        )

        # Pretrained group warms up from min_lr to its (reduced) target; the fresh
        # group trains at full LR from the start. Both cosine-decay after warmup.
        lambdas = [
            self._warmup_cosine_lambda(bb_lr, min_lr, warmup_epochs, max_epochs, do_warmup=True),
            self._warmup_cosine_lambda(lr, min_lr, warmup_epochs, max_epochs, do_warmup=False),
        ]
        scheduler = LambdaLR(optimizer, lr_lambda=lambdas)

        if self.hparams.verbose:
            print(f"[optim] Discriminative LR: pretrained group ({len(pretrained)} tensors) "
                  f"lr={bb_lr:g} (mult={mult:g}, warmup {warmup_epochs}ep from {min_lr:g}); "
                  f"new group ({len(new)} tensors) lr={lr:g} (no warmup). "
                  f"Both cosine→{min_lr:g} over {max_epochs}ep.")

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
        }

    def configure_optimizers(self):
        # Discriminative path: give the transferred (pretrained) backbone params a
        # lower LR that warms up, while fresh params train at full LR from the start.
        # Active only when a backbone checkpoint was loaded AND a reduced multiplier
        # is requested; otherwise fall through to the uniform single-group schedule.
        if self.hparams.load_backbone_ckp and self.hparams.backbone_lr_mult != 1.0:
            pretrained, new = self._split_pretrained_params()
            if pretrained:
                return self._configure_discriminative_optimizers(pretrained, new)
            if self.hparams.verbose:
                print("[optim] backbone_lr_mult set but no pretrained params found "
                      "(checkpoint load empty?); using uniform LR schedule.")

        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            weight_decay=self.hparams.weight_decay,
        )

        max_epochs = self.trainer.max_epochs
        warmup_epochs = self.hparams.warmup_epochs
 
        active_schedulers = []
        milestones_for_seq = []
 
        if warmup_epochs > 0:
            start_lr_val = self.hparams.min_lr
            start_factor_val = start_lr_val / self.hparams.lr
 
            linear_scheduler = LinearLR(
                optimizer,
                start_factor=start_factor_val,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            active_schedulers.append(linear_scheduler)
            milestones_for_seq.append(warmup_epochs)
 
        cosine_t_max_epochs = max_epochs - warmup_epochs
 
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cosine_t_max_epochs,
            eta_min=self.hparams.min_lr,
        )
        active_schedulers.append(cosine_scheduler)
 
        final_scheduler = SequentialLR(
            optimizer, schedulers=active_schedulers, milestones=milestones_for_seq
        )
        
        if self.hparams.verbose:
            print(
                f"Info: Using SequentialLR (epoch interval) with milestones at epoch {milestones_for_seq}"
            )

            print("self.hparams:", self.hparams)
            print("self.trainer.max_epochs:", self.trainer.max_epochs)
            print("self.trainer.max_steps:", self.trainer.max_steps)
            print("len(active_schedulers):", len(active_schedulers))
            print("warmup_epochs_for_scheduler:", warmup_epochs)
            print("effective_max_epochs_for_scheduler:", max_epochs)
            print("cosine_t_max_epochs:", cosine_t_max_epochs)
            print("active_schedulers:", active_schedulers)
            print("milestones_for_seq:", milestones_for_seq)
            print("Final Scheduler:", final_scheduler)
 
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": final_scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }


    def _compute_loss(self, logits, aux_logits_s2, aux_logits_s1, masks):
        w = self.hparams.loss_weights

        ce   = self.ce_loss(logits, masks)
        dice = self.dice_loss(logits, masks)

        losses = {
            "ce": ce,
            "dice": dice,
            "aux_loss_s2": None,
            "aux_loss_s1": None,
        }

        if aux_logits_s2 is not None:
            aux_ce_s2   = self.ce_loss(aux_logits_s2, masks)
            aux_dice_s2 = self.dice_loss(aux_logits_s2, masks)
            losses["aux_loss_s2"] = (
                w["aux_ce_s2"]   * aux_ce_s2
              + w["aux_dice_s2"] * aux_dice_s2
            )

        if aux_logits_s1 is not None:
            aux_ce_s1   = self.ce_loss(aux_logits_s1, masks)
            aux_dice_s1 = self.dice_loss(aux_logits_s1, masks)
            losses["aux_loss_s1"] = (
                w["aux_ce_s1"]   * aux_ce_s1
              + w["aux_dice_s1"] * aux_dice_s1
            )

        losses["loss"] = (
            w["ce"]   * ce
          + w["dice"] * dice
          + (losses["aux_loss_s2"] if losses["aux_loss_s2"] is not None else 0.0)
          + (losses["aux_loss_s1"] if losses["aux_loss_s1"] is not None else 0.0)
        )

        return losses

    def _predict_volume_3d(self, dataset, vol_idx):
        """Whole-volume prediction via MONAI sliding-window inference (3D only).

        The full model (backbone + native-upsampling head) is run on overlapping
        `img_size` windows tiled across the full volume; overlapping predictions are
        blended with a gaussian importance map and normalised by the accumulated weights.
        Returns (preds, masks), each shaped (D, H, W) on CPU — the same convention the
        2D path uses so the existing DiceScore metric can consume them directly.
        """

        image, mask = dataset.get_volume(vol_idx)        # (C, D, H, W), (D, H, W)
        image = image.unsqueeze(0).to(self.device)       # (1, C, D, H, W)

        roi = self.hparams.img_size
        roi_size = (roi, roi, roi) if isinstance(roi, int) else tuple(roi)

        def _predictor(x):
            # forward returns a dict; we only need the main full-resolution
            # voxel logits -> (B, num_classes, d, h, w)
            return self.forward(x)["logits"]

        logits = sliding_window_inference(
            inputs=image,
            roi_size=roi_size,
            sw_batch_size=self.sw_batch_size,
            predictor=_predictor,
            overlap=self.sw_overlap,
            mode=self.sw_mode,
            padding_mode="replicate",
            sw_device=self.device,
            device=torch.device("cpu"),   # accumulate full-res logits on CPU to save GPU memory
        )
        preds = torch.argmax(logits, dim=1)[0]           # (D, H, W) on CPU
        return preds.long(), mask.long()

    def _predict_volume_2d(self, dataset, vol_idx, batch_size=32):
        """Whole-volume prediction by running the model slice-by-slice (2D only).

        Returns (preds, masks), each (D, H, W) on CPU — shared by
        `_compute_volume_dice` and `_compute_volume_metrics` so both use the exact
        same inference path.
        """
        vol_images, vol_masks = dataset.get_volume(vol_idx)
        D = vol_images.shape[0]

        all_preds = []
        for start_idx in range(0, D, batch_size):
            end_idx = min(start_idx + batch_size, D)
            batch_images = vol_images[start_idx:end_idx].to(self.device)
            batch_logits = self.forward(batch_images)["logits"]
            batch_preds = torch.argmax(batch_logits, dim=1)
            all_preds.append(batch_preds.cpu())

        vol_preds = torch.cat(all_preds, dim=0)
        return vol_preds.long(), vol_masks.long()

    @staticmethod
    def _one_hot_volume(vol, num_classes):
        """(D, H, W) long labels -> (1, C, D, H, W) one-hot float, the shape MONAI's
        distance metrics expect."""
        one_hot = F.one_hot(vol.long(), num_classes=num_classes)   # (D, H, W, C)
        return one_hot.movedim(-1, 0).unsqueeze(0).float()          # (1, C, D, H, W)

    @staticmethod
    def _reduce_distance(values):
        """Nan-safe mean across volumes for a (num_volumes, num_classes) array.

        Inf (e.g. HD95 when a class is absent from a prediction) and NaN entries
        mark a genuine failure to compute a distance rather than a real value of
        zero, so they're excluded from the mean and counted as `degenerate`
        instead of silently skewing the average.
        """
        values = np.where(np.isfinite(values), values, np.nan)
        degenerate = int(np.isnan(values).sum())
        with np.errstate(invalid="ignore"):
            per_class = np.nanmean(values, axis=0)
        return per_class, degenerate

    def _compute_volume_metrics(self, dataset, metrics=("dice", "hd95", "asd"),
                                 voxel_spacing=1.0, label_filter=None):
        """Per-volume Dice/HD95/ASD, mirroring senatra's eval_ft_sweep.py so the
        numbers it reports are comparable. Unlike `_compute_volume_dice`, this
        never touches `self.trainer` — it's a plain helper meant to run standalone
        (e.g. from scripts/evaluate.py), not inside a live Lightning Trainer.
        """
        num_classes = self.hparams.num_classes
        classes = label_filter if label_filter is not None else [c for c in range(num_classes) if c != 0]

        # Dice's scalar summary comes from torchmetrics' own "macro" reduction
        # directly (never derived from the per-class "none" array below) to stay
        # bit-for-bit consistent with `_compute_volume_dice`: "macro" averages
        # per-slice class-means and then averages across slices, which is not the
        # same computation as averaging the per-class array the other way around
        # (they diverge whenever a class is missing from some slices but not
        # others). label_filter therefore only restricts HD95/ASD's mean, not
        # Dice's, which always matches the standard non-background definition.
        dice_mean_metric = DiceScore(num_classes=num_classes, average="macro", input_format="index", include_background=False) if "dice" in metrics else None
        dice_perclass_metric = DiceScore(num_classes=num_classes, average="none", input_format="index", include_background=True) if "dice" in metrics else None
        hd_metric = HausdorffDistanceMetric(percentile=95.0, include_background=True, reduction="none") if "hd95" in metrics else None
        asd_metric = SurfaceDistanceMetric(symmetric=True, include_background=True, reduction="none") if "asd" in metrics else None

        per_volume = {m: [] for m in metrics}
        dice_volume_means = []
        self.eval()
        with torch.no_grad():
            for vol_idx in range(dataset.volume_length()):
                if self.hparams.spatial_dims == 3:
                    preds, mask = self._predict_volume_3d(dataset, vol_idx)
                else:
                    preds, mask = self._predict_volume_2d(dataset, vol_idx)

                if "dice" in metrics:
                    dice_mean_metric.update(preds, mask)
                    dice_volume_means.append(dice_mean_metric.compute().item())
                    dice_mean_metric.reset()

                    dice_perclass_metric.update(preds, mask)
                    per_volume["dice"].append(dice_perclass_metric.compute().numpy())
                    dice_perclass_metric.reset()

                if hd_metric is not None or asd_metric is not None:
                    preds_oh = self._one_hot_volume(preds, num_classes)
                    mask_oh = self._one_hot_volume(mask, num_classes)
                    if hd_metric is not None:
                        per_volume["hd95"].append(hd_metric(preds_oh, mask_oh, spacing=voxel_spacing)[0].numpy())
                        hd_metric.reset()
                    if asd_metric is not None:
                        per_volume["asd"].append(asd_metric(preds_oh, mask_oh, spacing=voxel_spacing)[0].numpy())
                        asd_metric.reset()

        per_class, mean, degenerate = {}, {}, {}
        for m in metrics:
            arr = np.stack(per_volume[m], axis=0)  # (num_volumes, num_classes)
            per_class[m], degenerate[m] = self._reduce_distance(arr)
            mean[m] = float(np.nanmean(dice_volume_means)) if m == "dice" else float(np.nanmean(per_class[m][classes]))

        return {
            "per_class": per_class,
            "mean": mean,
            "degenerate": degenerate,
            "num_volumes": dataset.volume_length(),
        }

    def _compute_volume_dice(self, dataset, dataset_name="val", log_name="val_volume_dice", metric=None):
        """Compute volume-level Dice for a dataset.

        - 2D (spatial_dims==2): reconstruct each volume from its 2D slices and run the
          model slice-by-slice.
        - 3D (spatial_dims==3): run MONAI-style sliding-window inference over the full,
          un-cropped volume (see `_predict_volume_3d`) so the metric reflects whole-volume
          performance instead of a single centre crop.
        """
        if metric is None:
            metric = self.val_volume_dice
        num_volumes = dataset.volume_length()
        # Distribute volumes across GPUs
        rank = self.trainer.global_rank
        world_size = self.trainer.world_size
        # Each GPU processes a subset of volumes
        volumes_per_gpu = list(range(rank, num_volumes, world_size))
        if len(volumes_per_gpu) > 0:
            print(f"[Rank {rank}] Computing {dataset_name} volume-level Dice for {len(volumes_per_gpu)} volumes...")
        volume_dices = []
        batch_size = 32

        self.eval()
        with torch.no_grad():
            for vol_idx in volumes_per_gpu:
                if self.hparams.spatial_dims == 3:
                    vol_preds, vol_masks = self._predict_volume_3d(dataset, vol_idx)
                else:
                    vol_preds, vol_masks = self._predict_volume_2d(dataset, vol_idx, batch_size=batch_size)

                metric.update(vol_preds, vol_masks)
                vol_dice = metric.compute()
                volume_dices.append(vol_dice.item())
                metric.reset()

                print(f"  [Rank {rank}] {dataset_name} Volume {vol_idx + 1}: Dice = {vol_dice.item():.4f}")
        
        # Gather results from all GPUs
        if world_size > 1:
            # Convert to tensor for all_gather
            local_dices = torch.tensor(volume_dices, device=self.device)
            local_count = torch.tensor([len(volume_dices)], device=self.device)
            
            # Gather counts from all ranks
            all_counts = [torch.zeros_like(local_count) for _ in range(world_size)]
            torch.distributed.all_gather(all_counts, local_count)
            
            # Gather dice scores (pad if needed)
            max_count = max([c.item() for c in all_counts])
            if len(volume_dices) < max_count:
                local_dices = torch.cat([local_dices, torch.zeros(max_count - len(volume_dices), device=self.device)])
            
            all_dices = [torch.zeros(max_count, device=self.device) for _ in range(world_size)]
            torch.distributed.all_gather(all_dices, local_dices)
            
            # Only rank 0 computes final average
            if self.trainer.is_global_zero:
                all_valid_dices = []
                for i, count in enumerate(all_counts):
                    all_valid_dices.extend(all_dices[i][:count.item()].cpu().tolist())
                
                avg_volume_dice = sum(all_valid_dices) / len(all_valid_dices) if all_valid_dices else 0.0
                self.log(log_name, avg_volume_dice, rank_zero_only=True, sync_dist=False, prog_bar=True)
                print(f"\n{dataset_name} Volume Dice (averaged across {len(all_valid_dices)} volumes): {avg_volume_dice:.4f}")
        else:
            # Single GPU case
            avg_volume_dice = sum(volume_dices) / len(volume_dices) if volume_dices else 0.0
            self.log(log_name, avg_volume_dice, prog_bar=True)
            print(f"\n{dataset_name} Volume Dice (averaged): {avg_volume_dice:.4f}")

    