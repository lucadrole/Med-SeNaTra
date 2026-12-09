import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal
from .building_blocks import SeNaTraStage



class PatchEmbed(nn.Module):
    """
    Split each image into non-overlapping patch_size x patch_size patches and linealy projects them to dimension embed_dim
    Input: x of shape (B, C, H, W)
    Output: patches of shape (B, N, C) where N = (H/patch_size) * (W/patch_size)
    """

    def __init__(self, img_size = 256, patch_size: int = 4, in_channels: int =3, embed_dim: int = 64,
                 spatial_dims: int = 2):
        super().__init__()
        self.spatial_dims = spatial_dims
        kernel_size = patch_size

        conv_cls = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.proj = conv_cls(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=kernel_size,
            stride=patch_size,
        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, C, H, W) in 2D or (B, C, D, H, W) in 3D
        x = self.proj(x)       # (B, embed, *grid)
        x = x.flatten(2)       # (B, embed, N)
        x = x.transpose(1, 2)  # (B, N, embed)
        x = self.norm(x)
        return x




class SeNaTra(nn.Module):
    """Backbone variants T / B / L"""

    cfgs = {
        "T": dict(depths=[3, 4, 18, 5], dims=[64, 128, 256, 512], mlp=3.0),
        "B": dict(depths=[3, 4, 18, 5], dims=[128, 256, 512, 1024], mlp=2.0),
        "L": dict(depths=[3, 4, 18, 5], dims=[192, 384, 768, 1536], mlp=2.0),
    }

    def __init__(self,
                 variant='T',
                 img_size = 256,
                 patch_size: int = 4,
                 in_channels: int = 3,
                 spatial_dims: Literal[2,3] = 2,
                 local_attn_window: int = 7,  # self attention within stage
                 num_iters: int = 3,
                 rpb_fix: bool = False, # fix the relative position bias or keep it learnable 
                 efficient_grouping: bool = True,
                 s3_group_window: int = 0 # disabled at 0
                 #use_attn_res: bool = False, # i dont think we need this
                 ):
        super().__init__()
        if spatial_dims not in (2,3):
            raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims}")
        # `backbone` reaches us as an untyped dict from the config/CLI, so values
        # arrive uncoerced (e.g. --model.backbone.s3_group_window 7 -> str "7").
        # Cast the int knobs so downstream comparisons (s3_group_window > 0) work.
        patch_size = int(patch_size)
        num_iters = int(num_iters)
        local_attn_window = int(local_attn_window)
        s3_group_window = int(s3_group_window)
        self.spatial_dims = spatial_dims
        self.local_attn_window = local_attn_window

        cfg = self.cfgs[variant]

        # ==== Patch Embedder ====
        self.patch = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=cfg["dims"][0],
            spatial_dims=spatial_dims,
        )

        # image size after patch embedding layer: img_size / patch_size, per axis.
        # === Define grid ===
        if isinstance(img_size, (tuple, list)):
            grid = [s // patch_size for s in img_size]
        else:
            grid = [img_size // patch_size] * spatial_dims
        if spatial_dims == 3:
            D, H, W = grid
        else:
            H, W = grid
            D = None

        # ==== STAGES ====
        # === Stage 0 ===
        # No grouping, no downsample,
        self.s0 = SeNaTraStage(
            in_h=H,
            in_w=W,
            in_d=D,
            spatial_dims=spatial_dims,
            dim_in=cfg["dims"][0],
            dim_out=cfg["dims"][0],
            depth=cfg["depths"][0],
            mlp_ratio=cfg["mlp"],
            use_group=False,
            dense_group=False,
            local_blocks=True,
            num_iters=num_iters,
            rpb_fix=rpb_fix,
            attn_window=local_attn_window,
        )

        # === Stage 1 ===
        self.s1 = SeNaTraStage(
            in_h=H,
            in_w=W,
            in_d=D,
            spatial_dims=spatial_dims,
            dim_in=cfg["dims"][0],
            dim_out=cfg["dims"][1],
            depth=cfg["depths"][1],
            mlp_ratio=cfg["mlp"],
            use_group=True,
            dense_group=False,
            local_blocks=True,
            num_iters=num_iters,
            rpb_fix=rpb_fix,
            efficient_grouping=efficient_grouping,
            attn_window=local_attn_window,
        )
        # Dimensions are halved after the grouping layer
        H //= 2
        W //= 2
        if D is not None:
            D //= 2

        # === Stage 2 ===
        # Local grouping, local self attention in SeNaTra blocks
        self.s2 = SeNaTraStage(
            in_h=H,
            in_w=W,
            in_d=D,
            spatial_dims=spatial_dims,
            dim_in=cfg["dims"][1],
            dim_out=cfg["dims"][2],
            depth=cfg["depths"][2],
            mlp_ratio=cfg["mlp"],
            use_group=True,
            dense_group=False,
            local_blocks=True,
            num_iters=num_iters,
            rpb_fix=rpb_fix,
            efficient_grouping=efficient_grouping,
            attn_window=local_attn_window,
        )
        # Dimensions are halved after the grouping layer
        H //= 2
        W //= 2
        if D is not None:
            D //= 2
        
        # === Stage 3 ===
        # Dense grouping, global self attention in SeNaTra blocks
        s3_local = s3_group_window > 0
        self.s3 = SeNaTraStage(
            in_h=H,
            in_w=W,
            in_d=D,
            spatial_dims=spatial_dims,
            dim_in=cfg["dims"][2],
            dim_out=cfg["dims"][3],
            depth=cfg["depths"][3],
            mlp_ratio=cfg["mlp"],
            use_group=True,
            dense_group=not s3_local,
            local_blocks=s3_local,
            num_iters=num_iters,
            rpb_fix=rpb_fix,
            s3_group_window=s3_group_window, # FIX! if > 0, applies local grouping in s3 with the specified window size (instead of global grouping
            efficient_grouping=efficient_grouping,  # only takes effect when this stage is local (e.g. s3_group_window>0)
            attn_window=local_attn_window,  # only used if s3 is local (s3_group_window>0)
        )

    def forward(self, x, a_ups_override=None):
        '''
        Forward pass of the SeNaTra backbone

        Args:
            x: Input image
            a_ups_override: Experimental. Used to check whether we can use A_ups cross-modality after anatomical alignment
        Returns:
            Final-stage tokens and a dict of intermediates
        '''
        # Patch embedding
        x = self.patch(x)

        intermediates: dict = {"patch": x}

        maps = {}

        # Stage 0  (no grouping)
        x, *_ = self.s0(x)
        intermediates["x_s0"] = x

        # Stages 1-3
        overrides = a_ups_override if a_ups_override is not None else [None, None, None]
        for (name, stage), ovr in zip((("s1", self.s1), ("s2", self.s2), ("s3", self.s3)), overrides):
            x, A_up, A_down = stage(x, a_ups_override=ovr)
            maps[name] = (A_up, A_down)
            if name == "s1":
                intermediates["x_s1"] = x
            if name == "s2":
                intermediates["x_s2"] = x

        intermediates["maps"] = maps

        return x, intermediates








