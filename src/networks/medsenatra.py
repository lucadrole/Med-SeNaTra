import torch
from torch import nn
from src.networks.backbone import SeNaTra
from typing import Literal
from types import SimpleNamespace
from src.networks.components import BilinearUpsampler, BoundaryRefinementHead
import torch.nn.functional as F


# reduant -> figure out where to put this
SENATRA_CONFIGS = {
    "T": {"layers": [3, 4, 18, 5], "embed_dim": 512, "mlp_ratio": 3},
    "B": {"layers": [3, 4, 18, 5], "embed_dim": 1024, "mlp_ratio": 2},
    "L": {"layers": [3, 4, 18, 5], "embed_dim": 1536, "mlp_ratio": 2},
}
 
STAGE_DIMS = {
    "T": {"s1": 128, "s2": 256, "s3": 256, "s4": 512},
    "B": {"s1": 256, "s2": 512, "s3": 512, "s4": 1024},
    "L": {"s1": 384, "s2": 768, "s3": 768, "s4": 1536},
}


class SeNaTraNativeHead(nn.Module):
    def __init__(self, token_dim, num_classes, hidden_dim=512):
        super().__init__()
        self.token_dim = token_dim
        self.head_fc1  = nn.Linear(token_dim, hidden_dim)
        self.head_act  = nn.GELU()
        self.head_fc2  = nn.Linear(hidden_dim + token_dim, num_classes)  # wider input

    def forward(self, x_tokens):
        h = self.head_act(self.head_fc1(x_tokens))          # (B, 49, 512)
        h = torch.cat([h, x_tokens], dim=-1)                # (B, 49, 512 + token_dim)
        group_logits = self.head_fc2(h)                     # (B, 49, num_classes)
        return group_logits

# move to components
class MultiScaleFusion(nn.Module):
    """
    Fuses multi-scale prediction maps (S4, S3, S2) at patch resolution.
 
    Two modes:
        "linear":   1×1 conv on concatenated logits. Per-class, per-scale
                    weights, spatially uniform. 
        "spatial":  Two 3×3 convs → softmax gating. Per-pixel, per-scale
                    weights conditioned on local logit patterns.
 
    Both modes are zero-initialized → start as uniform 1/n average.
 
    Args:
        num_classes:  Number of segmentation classes.
        n_scales:     Number of prediction scales to fuse (2 or 3).
        mode:         "linear" or "spatial".
        hidden_dim:   Hidden channels for the spatial gating convs (ignored if linear).
    """

    def __init__(
        self,
        num_classes: int,
        n_scales: int,
        mode: str = "spatial",
        hidden_dim: int = 32,
        spatial_dims: int = 2,
    ):
        super().__init__()
        assert mode in ("linear", "spatial"), f"Unknown fusion mode: {mode}"
        assert spatial_dims in (2, 3)
        self.mode = mode
        Conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        BatchNorm = nn.BatchNorm3d if spatial_dims == 3 else nn.BatchNorm2d
        if mode == "linear":
            self.fusion = Conv(
                n_scales * num_classes, num_classes, kernel_size=1, bias=True,
            )
            # Init as uniform average across scales
            nn.init.constant_(self.fusion.weight, 0.0)
            nn.init.zeros_(self.fusion.bias)
            with torch.no_grad():
                for s in range(n_scales):
                    for c in range(num_classes):
                        self.fusion.weight[c, s * num_classes + c] = 1.0 / n_scales
        elif mode == "spatial":
            self.gate = nn.Sequential(
                Conv(n_scales * num_classes, hidden_dim, 3, padding=1, bias=False),
                BatchNorm(hidden_dim),
                nn.GELU(),
                Conv(hidden_dim, n_scales, 3, padding=1),
            )
            # Zero-init → softmax([0,...,0]) = uniform
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
    def forward(self, scale_logits: list) -> tuple:
        """
        Args:
            scale_logits: List of (B, num_classes, *spatial), one per scale.
                          *spatial is (H, W) in 2D or (D, H, W) in 3D.
        Returns:
            fused:   (B, num_classes, *spatial)
            weights: (B, n_scales, *spatial) or None (linear mode).
        """
        cat = torch.cat(scale_logits, dim=1)  # (B, n_scales * C, *spatial)
 
        if self.mode == "linear":
            return self.fusion(cat), None
 
        # spatial
        w = torch.softmax(self.gate(cat), dim=1)        # (B, n_scales, H, W)
        stacked = torch.stack(scale_logits, dim=1)       # (B, n_scales, C, H, W)
        fused = (stacked * w.unsqueeze(2)).sum(dim=1)    # (B, C, H, W)
        return fused, w



class MedSeNaTra(nn.Module):
    UPSAMPLING_STRATEGIES = ("pixel_maps", "bilinear_interpolation", "boundary_refinement_head")

    def __init__(self,
        variant: str = "T",
        img_size: int = 256,
        patch_size: int = 4,
        num_classes: int = 10, 
        in_channels: int = 3,
        spatial_dims: Literal[2,3] = 2,
        load_backbone_ckp: bool = False,
        backbone_ckpt_path: str = "",
        load_up_to_stage: str = "s2",
        load_full_model_ckp: bool = False,
        full_model_ckpt_path: str = "",
        auxilliary_heads_kwargs: dict = {"head_s1": False, "head_s2": False, "aux_hidden_dim": 256},
        upsampling_kwargs: dict = {"strategy": "pixel_maps"},
        backbone_kwargs: dict = None,
        multiscale_fusion_args: dict = {"enabled": False},
        sparse_maps = False, 
        verbose = True
        # aux_main_bilinear
    ):
        super().__init__()
        self.verbose = verbose
        if spatial_dims not in (2,3):
            raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims}")
        self.token_dim = SENATRA_CONFIGS[variant]["embed_dim"]
        self.variant = variant
        self.num_classes = num_classes
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.sparse_maps = sparse_maps
        self.patch_size = patch_size
        self.upsampling_strategy = upsampling_kwargs["strategy"]
        if self.upsampling_strategy not in self.UPSAMPLING_STRATEGIES:
            raise ValueError(
                f"Unknown upsampling strategy {self.upsampling_strategy!r}; "
                f"expected one of {self.UPSAMPLING_STRATEGIES}"
            )

        # precompute pixel-token mappings
        self.initial_pixel_to_s0_token_map = self._precompute_token_maps(patch_size, img_size, spatial_dims)
        self.register_buffer(
            "pixel_to_s0_token_map",
            self.initial_pixel_to_s0_token_map.unsqueeze(0),
            persistent=False,
        )


        # need to incorporate loading directly
        self.backbone = self._build_backbone(img_size=img_size,
                patch_size=patch_size,
                variant=variant,
                in_channels=in_channels,
                spatial_dims=spatial_dims,
                **backbone_kwargs
                )
        self.head = self._build_head() # token classification head
        self.aux_head_s1, self.aux_head_s2 = self._build_aux_heads(**auxilliary_heads_kwargs)
        self.fusion = self._build_fusion(**multiscale_fusion_args)
        self.upsampling = self._build_upsampling(**upsampling_kwargs) # to do
        
        # Names of backbone params that were initialised from a checkpoint (empty
        # unless a backbone checkpoint is loaded below). Used by the task module to
        # build a discriminative-LR optimizer group for the transferred weights.
        self._loaded_backbone_param_names = set()

        # ckp loading — full model takes precedence over backbone-only
        if load_full_model_ckp and full_model_ckpt_path:
            self.load_checkpoint(full_model_ckpt_path)
        elif load_backbone_ckp and backbone_ckpt_path:
            # A checkpoint saved from a task module nests the backbone two levels
            # deep (`model.backbone.<key>`), so strip that whole chain first
            # (longest prefix wins). Plain `backbone.`/`model.` cover checkpoints
            # saved at other nesting levels (e.g. the ImageNet backbone).
            self.load_checkpoint(
                backbone_ckpt_path,
                target=self.backbone,
                model_prefixes=("model.backbone.", "backbone.", "model.", "net."),
                include_only_prefixes=self._stage_cutoff_prefixes(load_up_to_stage),
            )

        return

    # Backbone module order, coarse-to-fine. `patch` is the embed; s0..s3 the stages.
    _BACKBONE_STAGE_ORDER = ("patch", "s0", "s1", "s2", "s3")

    @classmethod
    def _stage_cutoff_prefixes(cls, load_up_to_stage):
        """Module prefixes to load, up to and including `load_up_to_stage`.

        `None`/"all"/"s3" load the whole backbone. The default "s2" loads the
        patch embed + stages s0–s2 and leaves the final stage s3 freshly
        initialised (the "second-to-last layer" cutoff).
        """
        if load_up_to_stage in (None, "all", "s3"):
            return None  # no filter → load everything
        order = cls._BACKBONE_STAGE_ORDER
        if load_up_to_stage not in order:
            raise ValueError(
                f"load_up_to_stage must be one of {order} / None / 'all', "
                f"got {load_up_to_stage!r}"
            )
        cutoff = order.index(load_up_to_stage)
        return tuple(f"{s}." for s in order[: cutoff + 1])
    
    def forward(self, x, a_ups_override=None):
        original_image = x
        B, C, *spatial = x.shape                      
        out_spatial = tuple(spatial)                  
        patch_grid = tuple(s // self.patch_size for s in spatial)  # post-patch-embed token grid

        if self.spatial_dims == 2:
            H, W = spatial
            patch_grid_h, patch_grid_w = patch_grid
        else:
            patch_grid_h = patch_grid_w = None

        x_tokens, intermediates = self.backbone(x, a_ups_override)

        if self.sparse_maps:
            raise NotImplementedError() # for 3d
        else:
            A1_ups, A2_ups, A3_ups = intermediates["maps"]["s1"][0], intermediates["maps"]["s2"][0], intermediates["maps"]["s3"][0]
            
            S0_to_S1 = A1_ups                              
            S0_to_S2 = torch.bmm(S0_to_S1, A2_ups)        
            S0_to_S3 = torch.bmm(S0_to_S2, A3_ups)        

            # classify groups
            group_logits = self.head(x_tokens)
            # upsample to patch resolution
            patch_logits = torch.bmm(S0_to_S3, group_logits)
            _interp_mode = "trilinear" if self.spatial_dims == 3 else "bilinear"


            # aux heads
            if self.aux_head_s2 is not None:
                s2_logits = self.aux_head_s2(intermediates["x_s2"]) 
                s2_patch_logits = torch.bmm(S0_to_S2, s2_logits)

                # upsampling
                s2_spatial = self._tokens_to_grid(s2_patch_logits, B, patch_grid)
                pixel_logits_s2 = F.interpolate(
                    s2_spatial, size=out_spatial, mode=_interp_mode, align_corners=False,
                )


            if self.aux_head_s1 is not None:
                s1_logits = self.aux_head_s1(intermediates["x_s1"])
                s1_patch_logits = torch.bmm(S0_to_S1, s1_logits)
                # upsampling
                s1_spatial = self._tokens_to_grid(s1_patch_logits, B, patch_grid)
                pixel_logits_s1 = F.interpolate(
                    s1_spatial, size=out_spatial, mode=_interp_mode, align_corners=False,
                )


            # multiscale fusion
            if self.fusion is not None:
                s3_sp = self._tokens_to_grid(patch_logits, B, patch_grid)
                parts = [s3_sp]
                if self.aux_head_s2 is not None:
                    s2_sp = self._tokens_to_grid(s2_patch_logits, B, patch_grid)
                    parts.append(s2_sp)
                if self.aux_head_s1 is not None:
                    s1_sp = self._tokens_to_grid(s1_patch_logits, B, patch_grid)
                    parts.append(s1_sp)
                fused, self._fusion_weights = self.fusion(parts)
                patch_logits = fused.reshape(B, self.num_classes, -1).permute(0, 2, 1)  
            
            # upsampling
            patch_logits_spatial=self._tokens_to_grid(patch_logits, B, patch_grid)
            # simple pixel map assignment
            if self.upsampling is None:
                pixel_idx = self.pixel_to_s0_token_map[0].to(
                device=patch_logits.device, dtype=torch.long
                )  # (prod(out_spatial),)
                pixel_logits = self._maps_to_pixels(patch_logits, pixel_idx, B, out_spatial)  # (B, C, *out_spatial)

            # bilinear interpolation from patch resolution to pixel/voxel resolution
            elif self.upsampling_strategy == "bilinear_interpolation":
                ctx = SimpleNamespace(
                    patch_logits_spatial=patch_logits_spatial,
                    out_spatial=out_spatial,
                    interp_mode=_interp_mode,
                )
                pixel_logits = self.upsampling(ctx)  # (B, C, *out_spatial)

            elif self.upsampling_strategy == "boundary_refinement_head":
                pixel_logits = self.upsampling(patch_logits_spatial, original_image)

        outputs = {
            # primary prediction, full pixel/voxel resolution: (B, num_classes, *out_spatial)
            "logits": pixel_logits,
            # coarse logits at patch-grid resolution: (B, num_classes, *patch_grid)
            "coarse_logits": patch_logits_spatial,
            # per-stage row-stochastic assignment maps A_ups (input tokens -> output tokens)
            "a_ups": {"s1": A1_ups, "s2": A2_ups, "s3": A3_ups},
            # composed transition matrices mapping stage-0 tokens -> each stage's tokens
            "transitions": {"s0_to_s1": S0_to_S1, "s0_to_s2": S0_to_S2, "s0_to_s3": S0_to_S3},
        }

        # auxiliary deep-supervision predictions (full resolution), if the heads exist
        if self.aux_head_s1 is not None:
            outputs["aux_logits_s1"] = pixel_logits_s1
        if self.aux_head_s2 is not None:
            outputs["aux_logits_s2"] = pixel_logits_s2

        # per-scale gating weights from multiscale fusion, if enabled
        if self.fusion is not None:
            outputs["fusion_weights"] = self._fusion_weights

        return outputs
    
    def load_checkpoint(
        self,
        ckpt_path,
        target=None,
        model_prefixes=("model.", "backbone.", "net."),
        ignore_key_prefixes=("cls_head.", "head.", "fc."),
        include_only_prefixes=None,
    ):
        # target defaults to the full model; pass self.backbone to load backbone-only weights.
        #
        # Checkpoints saved from a Lightning task module store the backbone under a
        # `model.` (or `backbone.`/`net.`) prefix and carry a classification head
        # (`cls_head.`/`head.`/`fc.`). When loading into the bare SeNaTra backbone we
        # must strip that prefix and drop the head keys, otherwise every key mismatches
        # and load_state_dict(strict=False) silently loads NOTHING — training from scratch
        # while claiming a pretrained backbone. We verify a non-trivial overlap and raise
        # if it looks like nothing loaded.
        #
        # `include_only_prefixes` (post module-prefix strip) restricts loading to a
        # subset of modules — e.g. ("patch.", "s0.", "s1.", "s2.") to transfer the
        # pretrained backbone only up to a cutoff stage, leaving later stages fresh.
        target = target if target is not None else self
        if self.verbose: print(f"Loading checkpoint from {ckpt_path} into {type(target).__name__}...")

        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

        # 1. Strip a leading module prefix (first matching prefix per key).
        def _strip(k):
            for p in model_prefixes:
                if k.startswith(p):
                    return k[len(p):]
            return k
        state_dict = {_strip(k): v for k, v in state_dict.items()}

        # 1b. Optionally keep only a subset of modules (stage cutoff for partial transfer).
        if include_only_prefixes is not None:
            keep = tuple(include_only_prefixes)
            excluded = [k for k in state_dict if not k.startswith(keep)]
            for k in excluded:
                del state_dict[k]
            if self.verbose:
                print(f"[ckpt] Stage cutoff: keeping only {keep}; "
                      f"dropped {len(excluded)} out-of-cutoff key(s).")

        # 2. Drop classification / projection head keys that don't belong to the backbone.
        dropped = [k for k in state_dict if k.startswith(tuple(ignore_key_prefixes))]
        for k in dropped:
            del state_dict[k]

        # 3. Adapt patch-embed input channels (e.g. 3-channel ImageNet -> 1-channel MRI).
        tgt_state = target.state_dict()
        pw = "patch.proj.weight"
        if pw in state_dict and pw in tgt_state:
            ckpt_in, tgt_in = state_dict[pw].shape[1], tgt_state[pw].shape[1]
            if ckpt_in != tgt_in:
                if ckpt_in == 3 and tgt_in == 1:
                    state_dict[pw] = state_dict[pw].mean(dim=1, keepdim=True)
                    if self.verbose: print(f"[ckpt] Adapted {pw} in-channels 3 -> 1 (mean).")
                else:
                    raise ValueError(f"[ckpt] Cannot adapt {pw} in-channels {ckpt_in} -> {tgt_in}")

        # 4. Load, then verify overlap. NOTE: this does NOT inflate 2D->3D weights;
        #    for a 3D backbone from a 2D checkpoint, port load_backbone_weights from
        #    ../senatra/src/senatra/utils/checkpoint_loading.py.
        loaded_keys = {
            k for k, v in state_dict.items()
            if k in tgt_state and v.shape == tgt_state[k].shape
        }
        matched = len(loaded_keys)
        missing, unexpected = target.load_state_dict(state_dict, strict=False)

        # Record which backbone params came from the checkpoint so the task module
        # can put exactly those in a lower-LR / slower-warmup optimizer group.
        if target is getattr(self, "backbone", None):
            self._loaded_backbone_param_names = loaded_keys

        if self.verbose:
            print(f"[ckpt] Loaded {matched}/{len(tgt_state)} target params "
                  f"({len(missing)} missing, {len(unexpected)} unexpected, {len(dropped)} head keys dropped).")
        if missing and self.verbose:
            print(f"[ckpt] Missing keys ({len(missing)}): {missing}")
        if unexpected and self.verbose:
            print(f"[ckpt] Unexpected keys ({len(unexpected)}): {unexpected}")

        if matched == 0:
            raise RuntimeError(
                f"[ckpt] No parameters loaded from {ckpt_path} into {type(target).__name__} "
                f"— every key mismatched. Check the checkpoint's key prefixes "
                f"(saw e.g. {list(state_dict)[:3]})."
            )
        return self

    def _build_backbone(self, **kwargs):
        return SeNaTra(**kwargs)

    def _build_head(self):
        head = nn.Sequential(
                    nn.Linear(self.token_dim, 512),
                    nn.GELU(),
                    nn.Linear(512, self.num_classes)
                )
        return head

    def _build_aux_heads(self, head_s1=False, head_s2=False, aux_hidden_dim=256):
        aux_head_s1 = None 
        aux_head_s2 = None
        if head_s1: aux_head_s1 = SeNaTraNativeHead(STAGE_DIMS[self.variant]["s1"], self.num_classes, hidden_dim=aux_hidden_dim)
        if head_s2: aux_head_s2 = SeNaTraNativeHead(STAGE_DIMS[self.variant]["s2"], self.num_classes, hidden_dim=aux_hidden_dim)
        return aux_head_s1, aux_head_s2

    def _build_fusion(self, enabled, mode="spatial", hidden_dim=32):
        fusion = None
        if enabled:
            n_scales = 1 + sum([
                self.aux_head_s1 is not None,
                self.aux_head_s2 is not None
            ]
            )
            if n_scales < 2:
                raise ValueError("multiscale_fusion requires at least one aux head")
            fusion = MultiScaleFusion(
                num_classes=self.num_classes,
                n_scales=n_scales,
                mode=mode,
                hidden_dim=hidden_dim,
                spatial_dims=self.spatial_dims,
            )
        return fusion

    def _build_upsampling(self, strategy="pixel_maps", **kwargs):
        # `strategy` selects the upsampler; remaining kwargs are forwarded to it.
        # Args already known to the model (num_classes, in_channels, spatial_dims)
        # are supplied here, mirroring how _build_fusion pulls them from self.
        if strategy == "pixel_maps":
            return None
        if strategy == "bilinear_interpolation":
            return BilinearUpsampler(**kwargs)
        if strategy == "boundary_refinement_head":
            return BoundaryRefinementHead(
                self.num_classes,
                self.in_channels,
                spatial_dims=self.spatial_dims,
                **kwargs,
            )
        else: raise NotImplementedError(f"Unknown upsampling strategy: {strategy}")
    
    def _tokens_to_grid(self, token_logits, B, patch_grid):
        """(B, N_patches, C) → (B, C, *patch_grid) spatial logits for interpolation."""
        nc = self.num_classes
        return token_logits.permute(0, 2, 1).reshape(B, nc, *patch_grid)
    
    def _maps_to_pixels(self, token_logits, pixel_idx, B, out_spatial):
        """pixel_maps upsampling: gather each pixel/voxel's stage-0 token logit and
        reshape to (B, C, *out_spatial). Works for 2D and 3D."""
        nc = self.num_classes
        up = token_logits.index_select(dim=1, index=pixel_idx)  # (B, prod(out_spatial), C)
        if self.spatial_dims == 3:
            Dp, H, W = out_spatial
            return up.view(B, Dp, H, W, nc).permute(0, 4, 1, 2, 3)
        H, W = out_spatial
        return up.view(B, H, W, nc).permute(0, 3, 1, 2)

    @staticmethod
    def _precompute_token_maps(patch_size, img_size, spatial_dims=2):
        """Map every pixel/voxel to its stage-0 (post-patch-embed) token index.

        2D: returns (H*W,) with token = (x//p)*Gw + (y//p).
        3D: returns (D*H*W,) with token = ((z//p)*Gh + (y//p))*Gw + (x//p),
            matching the (D,H,W) raster order of the flattened stage-0 grid.
        """
        if isinstance(img_size, (tuple, list)):
            dims = list(img_size)
        else:
            dims = [img_size] * spatial_dims
        for d in dims:
            assert d % patch_size == 0, f"img_size {img_size} not divisible by patch_size {patch_size}"
        grid = [d // patch_size for d in dims]

        coords = torch.meshgrid(*[torch.arange(d) for d in dims], indexing='ij')
        tokens = coords[0] // patch_size
        for k in range(1, len(dims)):
            tokens = tokens * grid[k] + (coords[k] // patch_size)
        return tokens.flatten()  # (prod(img_size),)
