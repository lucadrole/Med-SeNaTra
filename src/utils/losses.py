import torch
from torch import nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """
    Multiclass soft Dice loss computed from probabilities (softmax(logits)).
    Returns 1 - mean(dice over classes).

    Works for both 2D and 3D segmentation:
        logits:  [B, C, H, W]    target: [B, H, W]       (2D)
        logits:  [B, C, D, H, W] target: [B, D, H, W]    (3D)
    """
    def __init__(
        self,
        num_classes: int,
        smooth: float = 1.0,
        include_background: bool = False,
        ignore_index: int | None = None,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.smooth = float(smooth)
        self.include_background = bool(include_background)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim not in (4, 5):
            raise ValueError(
                f"logits must be [B,C,H,W] (2D) or [B,C,D,H,W] (3D), got {tuple(logits.shape)}"
            )
        if target.ndim != logits.ndim - 1:
            raise ValueError(
                f"target must have one fewer dim than logits (got logits {tuple(logits.shape)}, "
                f"target {tuple(target.shape)})"
            )
        if logits.shape[1] != self.num_classes:
            raise ValueError(f"logits has C={logits.shape[1]} but num_classes={self.num_classes}")

        probs = torch.softmax(logits, dim=1)

        # Safe ignore_index: sanitize before one_hot, then mask out
        if self.ignore_index is not None:
            valid = (target != self.ignore_index)  # [B, *spatial]
            target = target.clone()
            target[~valid] = 0
        else:
            valid = None

        # one_hot adds the class axis last; move it to dim 1 (works for any #spatial dims)
        target_1h = F.one_hot(target, num_classes=self.num_classes).movedim(-1, 1).float()

        if valid is not None:
            valid_f = valid.unsqueeze(1).float()  # [B, 1, *spatial]
            probs = probs * valid_f
            target_1h = target_1h * valid_f

        # Optionally drop background channel (0)
        if (not self.include_background) and (self.num_classes > 1):
            probs = probs[:, 1:]
            target_1h = target_1h[:, 1:]

        # reduce over batch + all spatial dims, keep the class axis
        dims = (0,) + tuple(range(2, logits.ndim))
        intersection = (probs * target_1h).sum(dims)
        denom = probs.sum(dims) + target_1h.sum(dims)

        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()
