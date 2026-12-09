import torch
import torch.nn as nn
import torch.nn.functional as F


class Upsampler(nn.Module):
    needs_spatial_grid = True      # whether forward() consumes patch_logits_spatial
    needs_s0_features = False      # may not be needed

class BilinearUpsampler(Upsampler):
     def forward(self, ctx):
          return F.interpolate(
              ctx.patch_logits_spatial, size=ctx.out_spatial,
              mode=ctx.interp_mode, align_corners=False,
          )
     
def _conv_bn_act(Conv, BN, c_in, c_out, k=3, dilation=1, stride=1):
    """3×3 (dilated) conv → BN → GELU, padded to preserve spatial size (stride=1)."""
    pad = dilation * (k // 2)
    return [
        Conv(c_in, c_out, kernel_size=k, padding=pad, dilation=dilation,
             stride=stride, bias=False),
        BN(c_out),
        nn.GELU(),
    ]

class RefinementNet(nn.Module):
    def __init__(self,
                 conv_in, 
                 num_classes, 
                 num_layers = 3,
                 hidden_dim = 32, 
                 spatial_dims = 2, 
                 block_type = "plain", 
                 dilations = None):
        super().__init__()
        assert block_type in ("plain", "dilated", "unet"), block_type
        self.block_type = block_type
        self.spatial_dims = spatial_dims

        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        BatchNorm = nn.BatchNorm3d if spatial_dims == 3 else nn.BatchNorm2d
        if block_type in ("plain", "dilated"):
            ds = (dilations or [1, 2, 4]) if block_type == "dilated" else [1] * num_layers
            layers = []
            for i, d in enumerate(ds):
                c_in = conv_in if i == 0 else hidden_dim
                layers += _conv_bn_act(Conv, BatchNorm, c_in, hidden_dim, dilation=d)
            self.body = nn.Sequential(*layers)
            self.out = Conv(hidden_dim, num_classes, kernel_size=1)
        elif block_type == "unet":
            self.enc = nn.Sequential(
                *_conv_bn_act(Conv, BatchNorm, conv_in, hidden_dim),
                *_conv_bn_act(Conv, BatchNorm, hidden_dim, hidden_dim),
            )
            self.down = nn.Sequential(
                *_conv_bn_act(Conv, BatchNorm, hidden_dim, hidden_dim * 2, stride=2),
                *_conv_bn_act(Conv, BatchNorm, hidden_dim * 2, hidden_dim * 2),
            )
            self.up = nn.Sequential(*_conv_bn_act(Conv, BatchNorm, hidden_dim * 2, hidden_dim))
            self.dec = nn.Sequential(*_conv_bn_act(Conv, BatchNorm, hidden_dim * 2, hidden_dim))
            self.out = Conv(hidden_dim, num_classes, kernel_size=1)
    def forward(self, x):
        if self.block_type in ("plain", "dilated"):
            return self.out(self.body(x))
        elif self.block_type == "unet":
            skip = self.enc(x)                       # full res, hidden
            bott = self.down(skip)                   # half res, 2·hidden
            _mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            up = F.interpolate(bott, size=skip.shape[2:], mode=_mode, align_corners=False)
            up = self.up(up)                         # full res, hidden
            dec = self.dec(torch.cat([up, skip], dim=1))
            return self.out(dec)
        return None

        


     
class BoundaryRefinementHead(nn.Module):
    """
    Takes coarse patch-level logits at stride 4 and refines them to full
    pixel resolution, optionally using the original image as a boundary guide.

    Forward:
        1. Bilinear-upsample coarse logits from (H/4 × W/4) → (H × W)
        2. Optionally concatenate with original image (1 or 3 channels)
        3. Pass through a small conv stack that learns to adjust logits
           near boundaries
        4. Add as residual to the upsampled logits (easy to learn identity
           initially, stable training)

    Args:
        num_classes:    Number of segmentation classes
        in_channels:    Number of input image channels (3 for replicated MRI)
        hidden_dim:     Hidden channels in the refinement convs
        num_layers:     Number of 3×3 conv layers in the refinement block
        use_residual:   If True, output = upsampled_logits + refinement
                        If False, output = refinement only
        use_image:      If True, concatenate original image with upsampled logits
                        If False, refinement operates on logits only
        logits_upsample_mode: "bilinear" (trilinear in 3D) or "nearest" for step 1
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        hidden_dim: int = 32,
        num_layers: int = 3,
        use_residual: bool = True,
        logits_upsample_mode: str = "bilinear",
        use_image: bool = True,
        spatial_dims: int = 2,
        block_type: str = "plain",
        dilations: list = None,
    ):
        super().__init__()
        assert spatial_dims in (2, 3)
        assert logits_upsample_mode in ("nearest", "bilinear")
        self.use_image = use_image
        self.use_residual = use_residual
        self.logits_upsample_mode = logits_upsample_mode
        self.spatial_dims = spatial_dims  # used by the "bilinear" upsample path (trilinear in 3D)

        # Input to the refinement stack:
        #   - upsampled logits:  num_classes channels
        #   - original image:    in_channels channels (only if use_image=True)
        conv_in = num_classes + (in_channels if use_image else 0)

        self.refine = RefinementNet(
            conv_in, num_classes=num_classes, hidden_dim=hidden_dim, num_layers=num_layers,
            spatial_dims=spatial_dims, block_type=block_type, dilations=dilations,
        )

        # Initialise final conv to near-zero so the residual path dominates at the start of training (identity-like init).
        if use_residual:
            nn.init.zeros_(self.refine.out.weight)
            nn.init.zeros_(self.refine.out.bias)

    def forward(
        self,
        coarse_logits: torch.Tensor,
        original_image: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            coarse_logits:   (B, num_classes, *patch_grid)
                             Patch-level logits at stride-4 resolution.
                             2D, 256px input: (B, C, 64, 64); 3D: (B, C, Dp, Hp, Wp)
            original_image:  (B, in_channels, *spatial)
                             Full-resolution input image.
                             2D: (B, 3, 256, 256); 3D: (B, C, D, H, W)

        Returns:
            refined_logits:  (B, num_classes, *spatial)
                             Voxel/pixel-level refined logits.
        """
        if self.use_image and original_image is None:
            raise ValueError("original_image is required when use_image=True")

        out_spatial = original_image.shape[2:]  # (H, W) or (D, H, W)

        # 1. Upsample coarse logits to full resolution.
        if self.logits_upsample_mode == "nearest":
            upsampled = F.interpolate(coarse_logits, size=out_spatial, mode="nearest")
        elif self.logits_upsample_mode == "bilinear":
            _mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            upsampled = F.interpolate(coarse_logits, size=out_spatial, mode=_mode, align_corners=False)

        # 2. Optionally concatenate with original image
        if self.use_image:
            combined = torch.cat([upsampled, original_image], dim=1)
            # (B, num_classes + in_channels, H, W)
        else:
            combined = upsampled
            # (B, num_classes, H, W)

        # 3. Refinement convolutions
        delta = self.refine(combined)  # (B, num_classes, H, W)

        # 4. Residual addition
        if self.use_residual:
            return upsampled + delta
        else:
            return delta
