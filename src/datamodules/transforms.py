import torch
import torch.nn as nn
import torch.nn.functional as F

def _gaussian_kernel2d(kernel_size: int, sigma: float, device, dtype):
    # odd kernel size is convenient
    if kernel_size % 2 == 0:
        kernel_size += 1
    ax = torch.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel[None, None, :, :]  # [1,1,ks,ks]

def gamma_and_brightness(x: torch.Tensor):
    # assume x is float tensor; if your data is not in [0,1], clamp after a min-max / or clamp anyway.
    c = torch.empty(1, device=x.device).uniform_(0.5, 2.0).item()
    b = torch.empty(1, device=x.device).uniform_(0.0, 0.1).item()

    # clamp to avoid weirdness (especially if your images are already standardized elsewhere)
    x0 = x.clamp(min=0.0)
    xg = torch.pow(x0, c)
    xb = xg + b
    return xb

def add_gaussian_noise(x: torch.Tensor, std: float = 0.1):
    return x + std * torch.randn_like(x)

def _crop_or_pad_3d(img5, lab5, crop_size, random_crop):
    """Crop (random or centred) the last 3 dims of (1,1,D,H,W) tensors to crop_size,
    zero/edge-padding any axis smaller than the requested crop."""
    _, _, D, H, W = img5.shape
    cd, ch, cw = crop_size
    # pad axes that are too small (replicate-pad so masks stay valid)
    pad = [0, 0, 0, 0, 0, 0]  # (W_l, W_r, H_l, H_r, D_l, D_r) for F.pad on last 3 dims
    if W < cw:
        pad[0], pad[1] = (cw - W) // 2, cw - W - (cw - W) // 2
    if H < ch:
        pad[2], pad[3] = (ch - H) // 2, ch - H - (ch - H) // 2
    if D < cd:
        pad[4], pad[5] = (cd - D) // 2, cd - D - (cd - D) // 2
    if any(pad):
        img5 = F.pad(img5, pad, mode="replicate")
        lab5 = F.pad(lab5, pad, mode="replicate")
        _, _, D, H, W = img5.shape

    def _start(extent, c):
        if extent == c:
            return 0
        if random_crop:
            return int(torch.randint(0, extent - c + 1, (1,)).item())
        return (extent - c) // 2

    sd, sh, sw = _start(D, cd), _start(H, ch), _start(W, cw)
    img5 = img5[:, :, sd:sd + cd, sh:sh + ch, sw:sw + cw]
    lab5 = lab5[:, :, sd:sd + cd, sh:sh + ch, sw:sw + cw]
    return img5, lab5


class RandomElasticDeformBatch(nn.Module):
    """
    Batched elastic deformation, intended to run on GPU inside training_step.

    Call signature:
        images, masks = elastic(images, masks)
        # images : [B, C, H, W]  float
        # masks  : [B, H, W]     long

    Args:
        p               : per-sample probability of applying the deformation.
        sigma           : Gaussian sigma in pixels used to smooth the
                          displacement field (fullres only; ignored for lowres,
                          which uses a fixed 5x5 sigma=1 softening kernel).
        alpha           : scale factor applied to the smoothed displacement
                          field. NOT the displacement in pixels — the effective
                          per-pixel magnitude also depends on sigma/kernel (heavier
                          smoothing shrinks the field, so larger alpha is needed).
                          The default 1000 is calibrated for lowres=False; the
                          lowres path is barely smoothed and needs a much smaller
                          alpha.
        downsample_factor: spatial downscale factor for the lowres noise field.
                          Default 16 — noise is generated at H//16 x W//16 and
                          bilinear-upsampled, which is fast and naturally smooth.
        lowres          : if True (default) use the fast low-resolution strategy.
                          If False use the original full-resolution Gaussian conv.
    """

    def __init__(
        self,
        p: float = 0.5,
        sigma: float = 20.0, # set to 1 for lowres
        alpha: float = 1000.0, # 1000: value for lowres=False
        downsample_factor: int = 16,
        lowres: bool = True,
    ):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.downsample_factor = int(downsample_factor)
        self.lowres = lowres

        if lowres:
            # Small blur to soften bilinear-upsample staircase artefacts
            k = _gaussian_kernel2d(5, sigma=1.0, device="cpu", dtype=torch.float32)
        else:
            # Large kernel ~ 6·sigma, matching the original implementation
            ks = int(max(3, round(6 * sigma)))
            if ks % 2 == 0:
                ks += 1
            k = _gaussian_kernel2d(ks, sigma, device="cpu", dtype=torch.float32)

        self.register_buffer("_kernel_1ch", k)   # [1, 1, ks, ks]

    def forward(self, images: torch.Tensor, masks: torch.Tensor):
        B, C, H, W = images.shape
        device, dtype = images.device, images.dtype

        # Per-sample coin flip
        apply = torch.rand(B, device=device) < self.p
        if not apply.any():
            return images, masks

        # --- Build displacement field ---
        if self.lowres:
            lH = max(1, H // self.downsample_factor)
            lW = max(1, W // self.downsample_factor)
            disp = 2.0 * torch.rand(B, 2, lH, lW, device=device, dtype=dtype) - 1.0
            disp = F.interpolate(disp, size=(H, W), mode="bilinear", align_corners=True)
        else:
            disp = 2.0 * torch.rand(B, 2, H, W, device=device, dtype=dtype) - 1.0

        k = self._kernel_1ch.to(dtype=dtype).repeat(2, 1, 1, 1)  # [2, 1, ks, ks]
        disp = F.conv2d(disp, k, padding=k.shape[-1] // 2, groups=2)
        disp = disp * self.alpha

        # --- Build sampling grid [B, H, W, 2] ---
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device, dtype=dtype),
            torch.linspace(-1, 1, W, device=device, dtype=dtype),
            indexing="ij",
        )
        grid = torch.stack([xx, yy], dim=-1)[None].expand(B, -1, -1, -1).clone()
        grid[..., 0] += disp[:, 0] * (2.0 / max(1.0, W - 1.0))
        grid[..., 1] += disp[:, 1] * (2.0 / max(1.0, H - 1.0))

        # --- Warp ---
        img_warp = F.grid_sample(
            images, grid, mode="bilinear", padding_mode="border", align_corners=True,
        )
        mask_warp = F.grid_sample(
            masks[:, None].float(), grid, mode="nearest", padding_mode="border", align_corners=True,
        )

        # Only replace samples that were selected
        out_images = torch.where(apply[:, None, None, None], img_warp, images)
        out_masks  = torch.where(apply[:, None, None], mask_warp[:, 0], masks.float())

        return out_images, out_masks.long()
