# this need revision

import math
import torch
import torch.nn.functional as F
import lightning as L
from lightning.pytorch.loggers import WandbLogger
from torchvision.utils import make_grid
import sys
from lightning.pytorch.cli import SaveConfigCallback
import os

try:
    import wandb
except ImportError:
    wandb = None


def _wandb_experiment(trainer):
    """`trainer.logger.experiment` if a WandbLogger is active, else None.

    wandb is an optional dependency (see requirements.txt) — the image-logging
    callbacks below call this and no-op when it returns None, so training with
    the default (non-wandb) logger still works, it just skips these visuals.
    """
    if wandb is not None and isinstance(trainer.logger, WandbLogger):
        return trainer.logger.experiment
    return None


# Note: I need to rewrite in a more synthetic way the AttnMapLoggerAppendix

def up_grid_to_matrix(A_up_grid, q_idx):
    # Convert sparse [B, 4, H, W, 9] attention to dense [B, N_in, N_out]
    B, _, H, W, _ = A_up_grid.shape
    A_flat = A_up_grid.reshape(B, 4 * H * W, 9)  # [B, N_in, 9]
    idx = q_idx.expand(B, 4, -1, -1, -1)  # [B,4,H,W,9]
    idx = idx.reshape(B, 4 * H * W, 9)  # [B, N_in, 9]

    N_out = H * W
    dense = torch.zeros(
        B, 4 * H * W, N_out, device=A_up_grid.device, dtype=A_up_grid.dtype
    )
    dense.scatter_add_(2, idx.long(), A_flat)
    return dense  # [B, N_in, N_out]

class AttnMapLogger(L.Callback):
    def __init__(
        self, train_log_every_n_epochs=5, val_log_every_n_epochs=10, max_imgs=4
    ):
        super().__init__()
        self.train_epoch_freq = train_log_every_n_epochs
        self.val_epoch_freq = val_log_every_n_epochs
        self.max_imgs = max_imgs
        self.palette = torch.rand(1, 1024, 3)  # fixed colour set

    def _colourise(self, idx_map):
        # Dynamically expand palette if group indices exceed current palette size
        max_id = int(idx_map.max().item())
        if max_id >= self.palette.size(1):
            extra = max_id + 1 - self.palette.size(1)
            self.palette = torch.cat([self.palette, torch.rand(1, extra, 3)], dim=1)
        pal = self.palette.to(idx_map.device)
        flat = idx_map.flatten().long()  # (H·W)
        color = pal.squeeze(0)[flat]  # (H·W,3)
        return color.view(*idx_map.shape, 3).permute(2, 0, 1)  # [3,H,W]
    
    def _to_rgb(self, img):
        """
        img: (C,H,W), where C is 1 or 3
        returns: (3,H,W)
        """
        if img.size(0) == 1:
            return img.repeat(3, 1, 1)
        return img

    def _log_attn_maps(self, trainer, pl_module, batch, batch_idx, phase="val"):
        if trainer.global_rank != 0:
            return

        imgs, *_ = batch
        imgs = imgs[: self.max_imgs].to(pl_module.device)  # (B, 3, 224, 224)
        B, _, H_in, W_in = imgs.shape  # (B, 3, 224, 224)

        outputs = pl_module.model(imgs)
        # Row-stochastic A_ups maps per grouping stage (input tokens -> output tokens):
        #   s1: (B, N_s0, N_s1), s2: (B, N_s1, N_s2), s3: (B, N_s2, N_s3)
        a_ups = outputs["a_ups"]
        A1_ups, A2_ups, A3_ups = a_ups["s1"], a_ups["s2"], a_ups["s3"]

        # --- 1. Convert sparse attention grids to dense matrices ---
        M1 = A1_ups
        M2 = A2_ups
        M3 = A3_ups

        # --- 2. Compose the matrices to get S1_token -> Final_group mappings ---
        S1_to_S2_map = M1
        S1_to_S3_map = torch.bmm(S1_to_S2_map, M2)  # (B, 3136, 196)
        S1_to_S4_map = torch.bmm(S1_to_S3_map, M3)  # (B, 3136, 49)

        # Get the final group assignment for each S1 token
        s2_groups_for_s1_tokens = S1_to_S2_map.argmax(-1)  # (B, 3136)
        s3_groups_for_s1_tokens = S1_to_S3_map.argmax(-1)  # (B, 3136)
        s4_groups_for_s1_tokens = S1_to_S4_map.argmax(-1)  # (B, 3136)

        # --- 3. Create the initial, pixel-to-S1_token mapping ---
        patch_size = getattr(pl_module.hparams, 'patch_size', 4)
        px, py = torch.meshgrid(
            torch.arange(H_in, device=pl_module.device),
            torch.arange(W_in, device=pl_module.device),
            indexing="ij",
        )
        token_x = px // patch_size
        token_y = py // patch_size
        num_tokens_w = W_in // patch_size
        initial_pixel_to_s1_token_map = (
            token_x * num_tokens_w + token_y
        ).flatten()  # (50176,)

        # Expand for batch and long type for gather
        initial_map_b = initial_pixel_to_s1_token_map.long().expand(B, -1)  # (B, 50176)

        # --- 4. Apply token-level maps to the pixel-level map using gather ---
        # For each pixel, find its S1 token ID, then find the final group for that S1 token.
        seg2_map_flat = torch.gather(s2_groups_for_s1_tokens, 1, initial_map_b)
        seg3_map_flat = torch.gather(s3_groups_for_s1_tokens, 1, initial_map_b)
        seg4_map_flat = torch.gather(s4_groups_for_s1_tokens, 1, initial_map_b)

        # Reshape to 2D image segmentation maps
        seg2 = seg2_map_flat.view(B, H_in, W_in)
        seg3 = seg3_map_flat.view(B, H_in, W_in)
        seg4 = seg4_map_flat.view(B, H_in, W_in)

        viz_stack = []
        for i in range(imgs.size(0)):
            img_rgb = self._to_rgb(imgs[i]).cpu()
            col2 = self._colourise(seg2[i])
            col3 = self._colourise(seg3[i])
            col4 = self._colourise(seg4[i])

            viz_stack.append(
                torch.stack([img_rgb, col2.cpu(), col3.cpu(), col4.cpu()])
            )
            

        exp = _wandb_experiment(trainer)
        if exp is None:
            return
        grid = make_grid(
            torch.cat(viz_stack, 0), nrow=4, normalize=True, scale_each=True
        )
        exp.log({f"{phase}/segmentation_hierarchy": wandb.Image(grid)})

    @torch.no_grad()
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx >= 15:
            return
        self._log_attn_maps(trainer, pl_module, batch, batch_idx, phase="test")

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.val_epoch_freq != 0:
            return
        if batch_idx > 2:
            return
        self._log_attn_maps(trainer, pl_module, batch, batch_idx, phase="val")

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.train_epoch_freq != 0:
            return
        if batch_idx > 0:
            return
        batch = getattr(pl_module, "_last_training_batch", batch)
        self._log_attn_maps(trainer, pl_module, batch, batch_idx, phase="train")


class TokenAttentionLogger(L.Callback):
    '''Visualise what individual *deep* (final-stage) tokens represent.

    In SeNaTra a final token owns a soft region of the image via the composed
    grouping map A_ups (``transitions["s0_to_s3"]``, row-stochastic stage-0
    patches -> final tokens): column k is, for each stage-0 patch, its assignment
    weight to final token k. We reshape that column to the patch grid, upsample to
    pixels, and overlay it on the image as a heatmap — i.e. the region the token
    "attends to" / represents.

    Tokens are ranked by the spatial entropy of their (space-normalised)
    assignment map and three are shown per image: the lowest-entropy token (a
    peaked / localised region), the highest-entropy token (a diffuse region), and
    a random active token. Panels read [image | low-entropy | high-entropy |
    random]. 2D only (the sparse 3D path exposes no dense transitions yet).
    '''

    def __init__(self, train_log_every_n_epochs=1, val_log_every_n_epochs=1,
                 max_imgs=4, alpha=0.5):
        super().__init__()
        self.train_epoch_freq = train_log_every_n_epochs
        self.val_epoch_freq = val_log_every_n_epochs
        self.max_imgs = max_imgs
        self.alpha = alpha

    def _to_rgb(self, img):
        """(C,H,W) -> (3,H,W) float in [0,1], min-max normalised for display."""
        img = img.detach().float().cpu()
        if img.shape[0] == 1:
            img = img.repeat(3, 1, 1)
        elif img.shape[0] > 3:
            img = img[:3]
        img = img - img.amin()
        return img / (img.amax() + 1e-6)

    def _heat_overlay(self, img_rgb, heat):
        """Blend a [0,1] heatmap (H,W) over an RGB image (3,H,W) as a red tint."""
        heat = heat.clamp(0, 1).unsqueeze(0)                 # (1,H,W)
        color = torch.tensor([1.0, 0.15, 0.15]).view(3, 1, 1)
        a = self.alpha * heat
        return (img_rgb * (1 - a) + color * a).clamp(0, 1)

    @torch.no_grad()
    def _log_tokens(self, trainer, pl_module, batch, phase: str):
        if trainer.global_rank != 0:
            return

        imgs = batch[0][: self.max_imgs].to(pl_module.device)
        B, _, H_in, W_in = imgs.shape

        was_training = pl_module.training
        pl_module.eval()
        outputs = pl_module.model(imgs)
        if was_training:
            pl_module.train()

        # Composed stage-0 -> final-token map (B, N_s0, N_final). Absent on the
        # sparse 3D path; nothing to draw there.
        if "transitions" not in outputs or "s0_to_s3" not in outputs["transitions"]:
            return
        S0_to_S3 = outputs["transitions"]["s0_to_s3"]

        patch_size = int(getattr(pl_module.hparams, "patch_size", 4))
        h0, w0 = H_in // patch_size, W_in // patch_size

        rows = []
        for b in range(imgs.size(0)):
            M = S0_to_S3[b]                          # (N_s0, N_final)
            colsum = M.sum(0)                        # (N_final,) total mass per token
            # Spatial distribution per token (columns ~sum to 1) -> entropy.
            p = M / (colsum.unsqueeze(0) + 1e-8)
            ent = -(p * (p + 1e-12).log()).sum(0)    # (N_final,)

            # Only rank tokens that actually own something (>= ~1 patch of mass);
            # dead tokens have ~0 mass and a degenerate (0) entropy otherwise.
            active = torch.nonzero(colsum > 1.0, as_tuple=False).flatten()
            if active.numel() < 3:
                active = torch.arange(M.shape[1], device=M.device)
            ent_a = ent[active]
            k_low = active[ent_a.argmin()].item()
            k_high = active[ent_a.argmax()].item()
            k_rand = active[torch.randint(0, active.numel(), (1,), device=M.device)].item()

            img_rgb = self._to_rgb(imgs[b])
            panels = [img_rgb]
            for k in (k_low, k_high, k_rand):
                heat = M[:, k].view(1, 1, h0, w0)
                heat = F.interpolate(heat, size=(H_in, W_in), mode="bilinear",
                                     align_corners=False)[0, 0]
                heat = heat / (heat.amax() + 1e-8)   # per-token normalise for display
                panels.append(self._heat_overlay(img_rgb, heat.cpu()))
            rows.append(torch.stack(panels))         # (4, 3, H, W)

        exp = _wandb_experiment(trainer)
        if exp is None:
            return
        grid = make_grid(torch.cat(rows, 0), nrow=4, normalize=False)
        caption = "cols: image | low-entropy token | high-entropy token | random token"
        exp.log({f"{phase}/token_attention": wandb.Image(grid, caption=caption)})

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.val_epoch_freq != 0 or batch_idx > 0:
            return
        self._log_tokens(trainer, pl_module, batch, phase="val")

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.train_epoch_freq != 0 or batch_idx > 0:
            return
        batch = getattr(pl_module, "_last_training_batch", batch)
        self._log_tokens(trainer, pl_module, batch, phase="train")


class SegVisLogger(L.Callback):
    '''' Simple logger for segmentation outputs during training/validation
    '''
    def __init__(
        self, train_log_every_n_epochs=20, val_log_every_n_epochs=10, max_imgs=4, num_classes=15):
        super().__init__()
        self.train_epoch_freq = train_log_every_n_epochs
        self.val_epoch_freq = val_log_every_n_epochs
        self.max_imgs = max_imgs
        
        self.palette = torch.rand(1, num_classes, 3)  # fixed colour set
        self.palette[:, 0] = 0.0  # make sure background is black
    def _to_rgb(self, img):
        """
        img: (C,H,W), where C is 1 or 3
        returns: (3,H,W)
        """
        return img.repeat(3,1,1) if img.size(0) == 1 else img
    
    def _colourise_mask(self, mask, H=None, W=None):
        # mask: (H,W) or (1,H,W) or (H*W,)
        # We get in mask of (H,W)
        
        if mask.dim() == 3 and mask.size(0) == 1:
            mask = mask[0]
        if mask.dim() == 1:
            assert H is not None and W is not None, "Need H,W to reshape a flat mask"
            mask = mask.view(H, W)
        assert mask.dim() == 2, f"Expected 2D mask, got shape {tuple(mask.shape)}"

        # palette safety
        max_id = int(mask.max().item())
        if max_id >= self.palette.size(1):
            extra = max_id + 1 - self.palette.size(1)
            self.palette = torch.cat([self.palette, torch.rand(1, extra, 3)], dim=1)
        self.palette[:, 0] = 0.0  # ensure background is black
        pal = self.palette.to(mask.device)
        flat = mask.long().flatten()
        color = pal.squeeze(0)[flat]  # (H*W,3)
        return color.view(mask.shape[0], mask.shape[1], 3).permute(2, 0, 1)  # (3,H,W)
    
    @torch.no_grad()
    def _log_seg(self, trainer, pl_module, batch, phase: str):
        if trainer.global_rank != 0:
            return

        imgs, masks = batch
        imgs = imgs[: self.max_imgs].to(pl_module.device)
        masks = masks[: self.max_imgs].to(pl_module.device)

        B, C, H_in, W_in = imgs.shape

        outputs = pl_module(imgs)              # or pl_module.forward(imgs)
        # forward returns a dict; "logits" is the full-resolution primary prediction
        # (B, num_classes, *out_spatial).
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        elif isinstance(outputs, tuple):
            logits = outputs[0]
        else:
            logits = outputs

        preds = logits.argmax(dim=1)

        num_classes = logits.shape[1]
        gt_hist = torch.bincount(masks.flatten().long(), minlength=num_classes).cpu()
        pr_hist = torch.bincount(preds.flatten().long(), minlength=num_classes).cpu()
        # print("Debiug() GT hist:", gt_hist.tolist())
        # print("Debug PR hist:", pr_hist.tolist())
        # print(f"Debug ({phase}): preds shape {preds.shape}")
        # print(f"Debug ({phase}): Unique pred classes: {torch.unique(preds)}")
        # print(f"Debug ({phase}): Unique mask classes: {torch.unique(masks)}")
        viz_stack = []
        for i in range(imgs.size(0)):
            img_rgb = self._to_rgb(imgs[i]).cpu()
            img_rgb = (img_rgb - img_rgb.min()) / (img_rgb.max() - img_rgb.min() + 1e-6)

            mask_col = self._colourise_mask(masks[i], H_in, W_in).cpu()
            pred_col = self._colourise_mask(preds[i], H_in, W_in).cpu()

            viz_stack.append(torch.stack([img_rgb, mask_col, pred_col]))

        exp = _wandb_experiment(trainer)
        if exp is None:
            return
        grid = make_grid(torch.cat(viz_stack, 0), nrow=3, normalize=False, scale_each=True)
        exp.log({f"{phase}/segmentation_outputs": wandb.Image(grid)})


    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.val_epoch_freq != 0:
            return
        if batch_idx > 3: # experiment: logging first 4 bacthes onloy
            return
        self._log_seg(trainer, pl_module, batch, phase="val")
    
    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.train_epoch_freq != 0:
            return
        if batch_idx > 0:
            return
        batch = getattr(pl_module, "_last_training_batch", batch)
        self._log_seg(trainer, pl_module, batch, phase="train")


class SegVisLogger3D(L.Callback):
    """3D analogue of ``SegVisLogger`` + ``AttnMapLogger`` for volumetric SeNaTra.

    Runs a single ``return_intermediates=True`` forward and logs, for each
    anatomical axis as a SEPARATE WandB panel:

      - ``{phase}/seg_outputs_{axis}``   : image | GT | prediction
      - ``{phase}/seg_hierarchy_{axis}`` : image | s2 groups | s3 groups | s4 groups

    ``axis`` is one of ``axial`` (D), ``coronal`` (H), ``sagittal`` (W). For each
    sample we show ``num_slices`` foreground-centered slices per axis (centroid of
    the GT mask along that axis, with +/- ``slice_gap`` offsets), falling back to
    the geometric middle when a sample has no foreground.

    Display slices are rotated by ``rot90_k`` (display only — never the model
    input) so brain orientation matches the rest of the project's visualisations.
    """

    # (display name, volume axis over (D, H, W))
    AXES = (("axial", 0), ("coronal", 1), ("sagittal", 2))

    def __init__(
        self,
        train_log_every_n_epochs=20,
        val_log_every_n_epochs=10,
        max_imgs=2,
        num_slices=3,
        slice_gap=8,
        num_classes=15,
        rot90_k=1,
        log_predictions=True,
        log_hierarchy=True,
    ):
        super().__init__()
        self.train_epoch_freq = train_log_every_n_epochs
        self.val_epoch_freq = val_log_every_n_epochs
        self.max_imgs = max_imgs
        self.num_slices = num_slices
        self.slice_gap = slice_gap
        self.rot90_k = rot90_k
        self.log_predictions = log_predictions
        self.log_hierarchy = log_hierarchy

        # class palette (GT / prediction), background black
        self.class_palette = torch.rand(1, num_classes, 3)
        self.class_palette[:, 0] = 0.0
        # group palette (grouping hierarchy ids), large random set
        self.group_palette = torch.rand(1, 1024, 3)

    # ---- small helpers -------------------------------------------------
    def _to_rgb(self, img2d):
        """(H, W) intensity slice -> normalized (3, H, W)."""
        img = img2d.float()
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        return img.unsqueeze(0).repeat(3, 1, 1)

    def _colourise(self, idx_map, palette, bg_black):
        """(H, W) integer id map -> (3, H, W) RGB using/expanding ``palette``."""
        max_id = int(idx_map.max().item())
        if max_id >= palette.size(1):
            extra = max_id + 1 - palette.size(1)
            palette = torch.cat([palette, torch.rand(1, extra, 3)], dim=1)
        if bg_black:
            palette[:, 0] = 0.0
        pal = palette.to(idx_map.device)
        flat = idx_map.long().flatten()
        color = pal.squeeze(0)[flat]
        return color.view(idx_map.shape[0], idx_map.shape[1], 3).permute(2, 0, 1), palette

    def _take_slice(self, vol, axis, idx):
        """vol: (D, H, W) -> 2D slice along ``axis`` at ``idx``, rotated for display."""
        if axis == 0:
            sl = vol[idx]
        elif axis == 1:
            sl = vol[:, idx]
        else:
            sl = vol[:, :, idx]
        if self.rot90_k:
            sl = torch.rot90(sl, self.rot90_k, dims=(0, 1))
        return sl

    def _pick_slices(self, mask_vol, axis):
        """Foreground-centered slice indices along ``axis`` of a (D, H, W) GT mask."""
        size = mask_vol.shape[axis]
        sum_dims = tuple(d for d in range(3) if d != axis)
        counts = (mask_vol > 0).sum(dim=sum_dims).float()  # (size,)
        total = counts.sum()
        if total > 0:
            coords = torch.arange(size, device=mask_vol.device, dtype=torch.float)
            center = int((coords * counts).sum() / total)
        else:
            center = size // 2
        half = self.num_slices // 2
        idxs = [
            min(max(center + (i - half) * self.slice_gap, 0), size - 1)
            for i in range(self.num_slices)
        ]
        return idxs

    # ---- core ----------------------------------------------------------
    @torch.no_grad()
    def _log(self, trainer, pl_module, batch, phase):
        if trainer.global_rank != 0:
            return
        if getattr(pl_module, "spatial_dims", 2) != 3:
            return  # safety: this callback is volumetric-only
        exp = _wandb_experiment(trainer)
        if exp is None:
            return

        imgs, masks = batch
        imgs = imgs[: self.max_imgs].to(pl_module.device)   # (B, 1, D, H, W)
        masks = masks[: self.max_imgs].to(pl_module.device)  # (B, D, H, W)
        B = imgs.shape[0]
        out_spatial = imgs.shape[2:]  # (D, H, W)

        # SeNaTra exposes the grouping hierarchy via return_intermediates=True (dict
        # output); MONAI baselines have a plain forward(x) -> logits tensor. Support
        # both so this callback can visualise predictions for any 3D seg module.
        import inspect
        if "return_intermediates" in inspect.signature(pl_module.forward).parameters:
            out = pl_module(imgs, return_intermediates=True)
        else:
            out = pl_module(imgs)

        if isinstance(out, dict):
            logits = out["pixel_logits"]
            tm = out.get("transition_matrices", {})
        else:
            logits = out                # baseline: (B, num_classes, D, H, W)
            tm = {}
        preds = logits.argmax(dim=1)  # (B, D, H, W)

        # Voxel-level group-id maps per stage (mirrors 2D AttnMapLogger seg2/3/4)
        group_maps = None
        if self.log_hierarchy and tm.get("S1_to_S2") is not None:
            pixel_idx = pl_module.pixel_to_s1_token_map[0].to(
                device=imgs.device, dtype=torch.long
            )  # (prod(out_spatial),)

            def to_voxel_groups(trans):  # (B, N_s1, N_out) -> (B, D, H, W)
                gids = trans.argmax(-1)                      # (B, N_s1)
                vox = gids.index_select(1, pixel_idx)        # (B, prod(out_spatial))
                return vox.view(B, *out_spatial)

            group_maps = {
                "s2": to_voxel_groups(tm["S1_to_S2"]),
                "s3": to_voxel_groups(tm["S1_to_S3"]),
                "s4": to_voxel_groups(tm["S1_to_S4"]),
            }

        for axis_name, axis in self.AXES:
            pred_rows, hier_rows = [], []
            for i in range(B):
                for s in self._pick_slices(masks[i], axis):
                    img_rgb = self._to_rgb(self._take_slice(imgs[i, 0], axis, s)).cpu()

                    if self.log_predictions:
                        gt_col, self.class_palette = self._colourise(
                            self._take_slice(masks[i], axis, s), self.class_palette, True
                        )
                        pr_col, self.class_palette = self._colourise(
                            self._take_slice(preds[i], axis, s), self.class_palette, True
                        )
                        pred_rows.append(torch.stack([img_rgb, gt_col.cpu(), pr_col.cpu()]))

                    if group_maps is not None:
                        cols = [img_rgb]
                        for stage in ("s2", "s3", "s4"):
                            c, self.group_palette = self._colourise(
                                self._take_slice(group_maps[stage][i], axis, s),
                                self.group_palette, False,
                            )
                            cols.append(c.cpu())
                        hier_rows.append(torch.stack(cols))

            if pred_rows:
                grid = make_grid(torch.cat(pred_rows, 0), nrow=3, normalize=False)
                exp.log({f"{phase}/seg_outputs_{axis_name}": wandb.Image(grid)})
            if hier_rows:
                grid = make_grid(torch.cat(hier_rows, 0), nrow=4, normalize=True, scale_each=True)
                exp.log({f"{phase}/seg_hierarchy_{axis_name}": wandb.Image(grid)})

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.val_epoch_freq != 0 or batch_idx > 0:
            return
        self._log(trainer, pl_module, batch, phase="val")

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch % self.train_epoch_freq != 0 or batch_idx > 0:
            return
        batch = getattr(pl_module, "_last_training_batch", batch)
        self._log(trainer, pl_module, batch, phase="train")

    @torch.no_grad()
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx >= 4:
            return
        self._log(trainer, pl_module, batch, phase="test")


class SaveConfigToLogDir(SaveConfigCallback):
    # not using
    @torch.no_grad()
    def setup(self, trainer, pl_module, stage: str) -> None:
#        if getattr(trainer, "global_rank", 0) != 0:
#            return

        run_dir = None
        logger = trainer.logger

        if logger is not None and hasattr(logger, "experiment"):
            exp = logger.experiment

            # Best: WandB "files" directory (absolute when available)
            settings = getattr(exp, "settings", None)
            files_dir = getattr(settings, "files_dir", None) if settings is not None else None
            if files_dir:
                run_dir = files_dir
            else:
                # Fallback: exp.dir (may be relative!)
                d = getattr(exp, "dir", None)
                if d:
                    if callable(d):
                        d = d()
                    run_dir = os.path.abspath(d)
        if run_dir is None:
            run_dir = os.path.abspath(trainer.log_dir)

        
        # hardcoding here 
        run_dir = os.path.normpath(run_dir).split(os.sep)
        run_dir = os.path.join(*run_dir[1:])

        self.config_filename = os.path.join(run_dir, "full_config.yaml")
        super().setup(trainer, pl_module, stage)


# ---------------------------------------------------------------------------
# Label-free pretraining monitors: emergent segmentation quality, token
# collapse, and a frozen-feature probe. Labels (the segmentation masks carried
# alongside each image) are used ONLY as an eval probe here — never in any loss.
# ---------------------------------------------------------------------------

def _composed_s0_to_final(intermediates):
    """Compose the per-stage A_ups grouping maps into a single stage-0 -> final
    transition (B, N_s0, N_final). Mirrors MedSeNaTra.forward's dense path."""
    m = intermediates["maps"]
    A1, A2, A3 = m["s1"][0], m["s2"][0], m["s3"][0]
    return torch.bmm(torch.bmm(A1, A2), A3)


def _pixel_cluster_map(S0_to_final, H_in, W_in, patch_size):
    """Hard cluster id per pixel from the composed transition.

    S0_to_final: (B, N_s0, N_final). Each stage-0 patch is assigned to its
    argmax final token; pixels inherit their patch's token. Returns (B, H, W)
    long token ids."""
    B = S0_to_final.shape[0]
    s0_to_final = S0_to_final.argmax(-1)                     # (B, N_s0)
    w0 = W_in // patch_size
    dev = S0_to_final.device
    tx = (torch.arange(H_in, device=dev) // patch_size).view(H_in, 1).expand(H_in, W_in)
    ty = (torch.arange(W_in, device=dev) // patch_size).view(1, W_in).expand(H_in, W_in)
    pix_to_s0 = (tx * w0 + ty).reshape(-1).unsqueeze(0).expand(B, -1)  # (B, H*W)
    return torch.gather(s0_to_final, 1, pix_to_s0).view(B, H_in, W_in)


def _ari_nmi_from_contingency(C):
    """Adjusted Rand Index and (arithmetic) Normalized Mutual Information from a
    contingency table C (clusters x classes) of co-occurrence counts."""
    import numpy as np
    C = C.astype(np.float64)
    n = C.sum()
    if n <= 1:
        return 0.0, 0.0
    a = C.sum(1)  # cluster totals
    b = C.sum(0)  # class totals

    def comb2(x):
        return x * (x - 1.0) / 2.0

    sum_comb = comb2(C).sum()
    sum_a, sum_b = comb2(a).sum(), comb2(b).sum()
    exp = sum_a * sum_b / comb2(n)
    maxi = 0.5 * (sum_a + sum_b)
    ari = 0.0 if (maxi - exp) == 0 else (sum_comb - exp) / (maxi - exp)

    # Mutual information / entropies (nats cancel in the ratio).
    nz = C > 0
    mi = (C[nz] / n * (np.log(C[nz] * n) - np.log(np.outer(a, b)[nz]))).sum()
    au, bu = a[a > 0] / n, b[b > 0] / n
    hu, hv = -(au * np.log(au)).sum(), -(bu * np.log(bu)).sum()
    denom = 0.5 * (hu + hv)
    nmi = 0.0 if denom == 0 else float(mi / denom)
    return float(ari), nmi


class UnsupervisedSegLogger(L.Callback):
    '''Emergent (label-free) segmentation quality of the native grouping.

    Over the validation set it accumulates a contingency table between the hard
    grouping (argmax final token per pixel, computed on the CLEAN image) and the
    GT anatomical labels, then at epoch end reports:
      val/unsup_mIoU_hungarian  one-to-one Hungarian cluster<->class mIoU
      val/unsup_mIoU_majority   many-to-one (each cluster -> best class) mIoU
      val/ARI, val/NMI          matching-free clustering agreement
    Labels are used ONLY here as an eval probe, never in the loss. 2D only.
    '''

    def __init__(self, num_label_classes=15, val_log_every_n_epochs=1,
                 max_batches=8, ignore_index=None):
        super().__init__()
        self.k = int(num_label_classes)
        self.freq = val_log_every_n_epochs
        self.max_batches = max_batches
        self.ignore_index = ignore_index
        self._cont = None   # (num_clusters, k) accumulated counts

    def _active(self, trainer):
        return trainer.current_epoch % self.freq == 0

    def on_validation_epoch_start(self, trainer, pl_module):
        self._cont = None

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self._active(trainer) or batch_idx >= self.max_batches:
            return
        imgs = batch[0].to(pl_module.device)
        masks = batch[1].to(pl_module.device).long()
        H, W = imgs.shape[-2:]

        was_training = pl_module.training
        pl_module.eval()
        _, inter = pl_module.model.backbone(imgs)
        pl_module.train(was_training)
        if "maps" not in inter:
            return
        S = _composed_s0_to_final(inter)
        ps = int(getattr(pl_module.hparams, "patch_size", 4))
        seg = _pixel_cluster_map(S, H, W, ps)               # (B, H, W)
        nc = S.shape[-1]

        valid = (masks >= 0) & (masks < self.k)
        if self.ignore_index is not None:
            valid &= masks != self.ignore_index
        cl = seg[valid].reshape(-1)
        gt = masks[valid].reshape(-1)
        binc = torch.bincount(cl * self.k + gt, minlength=nc * self.k).reshape(nc, self.k)
        self._cont = binc if self._cont is None else self._cont + binc

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module):
        if self._cont is None or trainer.global_rank != 0:
            return
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        C = self._cont.detach().cpu().numpy().astype(np.float64)  # (nc, k)
        cluster_tot, class_tot = C.sum(1), C.sum(0)
        present = class_tot > 0
        union = cluster_tot[:, None] + class_tot[None, :] - C
        iou = C / np.maximum(union, 1e-8)

        # Hungarian: match each class to a distinct cluster (nc >= k).
        r, c = linear_sum_assignment(-iou)
        pair_iou = {int(cc): iou[rr, cc] for rr, cc in zip(r, c)}
        miou_h = np.mean([pair_iou.get(j, 0.0) for j in range(self.k) if present[j]]) if present.any() else 0.0

        # Majority: assign each cluster to its best class, then merge.
        maj = C.argmax(1)
        inter_j = np.zeros(self.k); pred_j = np.zeros(self.k)
        for cluster in range(C.shape[0]):
            j = maj[cluster]
            inter_j[j] += C[cluster, j]
            pred_j[j] += cluster_tot[cluster]
        union_j = pred_j + class_tot - inter_j
        iou_j = inter_j / np.maximum(union_j, 1e-8)
        miou_m = float(iou_j[present].mean()) if present.any() else 0.0

        ari, nmi = _ari_nmi_from_contingency(C)
        if trainer.logger is None:
            return
        # Scalars, not images, so this goes through the logger-agnostic
        # `log_metrics` API (works with CSVLogger/TensorBoardLogger/WandbLogger
        # alike) rather than the wandb-only helper the image callbacks use.
        trainer.logger.log_metrics({
            "val/unsup_mIoU_hungarian": float(miou_h),
            "val/unsup_mIoU_majority": miou_m,
            "val/ARI": ari,
            "val/NMI": nmi,
        }, step=trainer.global_step)


class KNNProbeLogger(L.Callback):
    '''Frozen-feature k-NN probe of anatomical content in the deep tokens.

    Every N epochs, over a small val subset: extract final-token features, label
    each token by the majority GT class in its region, split tokens support/query
    by image, and k-NN classify. Logs mass-weighted token accuracy and macro
    (per-class-mean) accuracy. Purely diagnostic — features are frozen, nothing is
    trained. Measures whether the pretext task yields transferable, anatomy-aware
    features. 2D only.
    '''

    def __init__(self, num_label_classes=15, val_log_every_n_epochs=5,
                 max_batches=4, k=20, ignore_index=None):
        super().__init__()
        self.k_classes = int(num_label_classes)
        self.freq = val_log_every_n_epochs
        self.max_batches = max_batches
        self.k = k
        self.ignore_index = ignore_index
        self._feats = []; self._labels = []; self._img_ids = []; self._mass = []

    def _active(self, trainer):
        return trainer.current_epoch % self.freq == 0

    def on_validation_epoch_start(self, trainer, pl_module):
        self._feats, self._labels, self._img_ids, self._mass = [], [], [], []

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self._active(trainer) or batch_idx >= self.max_batches:
            return
        imgs = batch[0].to(pl_module.device)
        masks = batch[1].to(pl_module.device).long()
        B, _, H, W = imgs.shape

        was_training = pl_module.training
        pl_module.eval()
        x_tokens, inter = pl_module.model.backbone(imgs)     # (B, N_final, C)
        pl_module.train(was_training)
        if "maps" not in inter:
            return
        S = _composed_s0_to_final(inter)
        ps = int(getattr(pl_module.hparams, "patch_size", 4))
        seg = _pixel_cluster_map(S, H, W, ps)               # (B, H, W)
        nf = S.shape[-1]

        for b in range(B):
            fs = seg[b].reshape(-1)
            gt = masks[b].reshape(-1)
            valid = (gt >= 0) & (gt < self.k_classes)
            if self.ignore_index is not None:
                valid &= gt != self.ignore_index
            hist = torch.bincount(fs[valid] * self.k_classes + gt[valid],
                                  minlength=nf * self.k_classes).reshape(nf, self.k_classes)
            mass = hist.sum(1)
            keep = mass > 0
            if keep.sum() == 0:
                continue
            self._feats.append(x_tokens[b][keep].detach().cpu())
            self._labels.append(hist.argmax(1)[keep].cpu())
            self._mass.append(mass[keep].cpu())
            self._img_ids.append(torch.full((int(keep.sum()),), batch_idx * B + b, dtype=torch.long))

    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._active(trainer) or trainer.global_rank != 0 or not self._feats:
            return
        import numpy as np
        from sklearn.neighbors import KNeighborsClassifier

        X = torch.cat(self._feats).numpy()
        y = torch.cat(self._labels).numpy()
        ids = torch.cat(self._img_ids).numpy()
        mass = torch.cat(self._mass).numpy().astype(np.float64)

        uniq = np.unique(ids)
        if uniq.size < 2 or X.shape[0] < self.k + 1:
            return  # not enough images/tokens to split + fit
        half = uniq[: max(1, uniq.size // 2)]
        sup = np.isin(ids, half)
        qry = ~sup
        if sup.sum() < self.k or qry.sum() == 0:
            return

        knn = KNeighborsClassifier(n_neighbors=min(self.k, int(sup.sum())))
        knn.fit(X[sup], y[sup])
        pred = knn.predict(X[qry])
        correct = (pred == y[qry])

        acc_mass = float((correct * mass[qry]).sum() / max(mass[qry].sum(), 1e-8))
        # macro: mean per-class token accuracy over classes present in the query
        macro = []
        for cls in np.unique(y[qry]):
            sel = y[qry] == cls
            macro.append(correct[sel].mean())
        macro_acc = float(np.mean(macro)) if macro else 0.0

        if trainer.logger is None:
            return
        trainer.logger.log_metrics({
            "val/knn_probe_acc": acc_mass,
            "val/knn_probe_macro_acc": macro_acc,
        }, step=trainer.global_step)
