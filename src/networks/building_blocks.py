import math

import torch
from torch import nn
import torch.nn.functional as F
import natten.functional as natten_F

from ..utils.geometry import build_M_loc_3d, build_qidx_dense_3d, build_M_loc, build_qidx_dense, build_nb_windowshift_3d, build_reverse_gather, build_sparse_to_dense_idx_3d, build_nb_windowshift, build_sparse_to_dense_idx, _get_rope_axial, _get_rope, apply_rotary_emb

# -----------------------------------------------------------------------------
# Stochastic Drop
# -----------------------------------------------------------------------------
class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, device=x.device) >= self.p
        return x * keep / (1.0 - self.p)



# Self Attention Blocks
# -----------------------------------------------------------------------------
class LocalSelfAttention(nn.Module):
    """Neighborhood Attention (window=7) + RoPE positional encoding.

    Supports 2D (NATTEN na2d) and 3D (na3d) grids via `spatial_dims`. RoPE is
    applied on the flattened token sequence and is therefore dimension-agnostic.
    """

    def __init__(self, dim, head_dim=32, window=7, spatial_dims: int = 2):
        super().__init__()
        assert dim % head_dim == 0
        assert spatial_dims in (2, 3)
        self.head_dim = head_dim
        self.heads = dim // head_dim
        self.scale = self.head_dim**-0.5
        self.window = window
        self.spatial_dims = spatial_dims
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.freq_cache = {}

    def forward(self, x, *spatial):
        B, N, C = x.shape
        qkv = (
            self.qkv(x).view(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.spatial_dims == 3:
            freqs = _get_rope_axial(self.freq_cache, spatial, self.head_dim, x.device, B)
        else:
            freqs = _get_rope(self.freq_cache, N, self.head_dim, x.device, B)
        q = apply_rotary_emb(q.permute(0, 2, 1, 3), freqs).permute(0, 2, 1, 3)
        k = apply_rotary_emb(k.permute(0, 2, 1, 3), freqs).permute(0, 2, 1, 3)

        if self.spatial_dims == 2:
            H, W = spatial
            # (B, heads, head_dim, H, W) -> (B, heads, H, W, head_dim)
            to_grid = lambda t: (
                t.transpose(2, 3).reshape(B, self.heads, self.head_dim, H, W).permute(0, 1, 3, 4, 2)
            )
            q, k, v = to_grid(q), to_grid(k), to_grid(v)
            attn = natten_F.na2d_qk(q, k, self.window) * self.scale
            attn = F.softmax(attn, dim=-1)
            out = natten_F.na2d_av(attn, v, self.window)
            out = out.permute(0, 1, 4, 2, 3).reshape(B, C, N).transpose(1, 2)
        else:
            D, H, W = spatial
            # (B, heads, head_dim, D, H, W) -> (B, heads, D, H, W, head_dim)
            to_grid = lambda t: (
                t.transpose(2, 3).reshape(B, self.heads, self.head_dim, D, H, W).permute(0, 1, 3, 4, 5, 2)
            )
            q, k, v = to_grid(q), to_grid(k), to_grid(v)
            attn = natten_F.na3d_qk(q, k, self.window) * self.scale
            attn = F.softmax(attn, dim=-1)
            out = natten_F.na3d_av(attn, v, self.window, 1)  # na3d_av needs explicit dilation
            out = out.permute(0, 1, 5, 2, 3, 4).reshape(B, C, N).transpose(1, 2)
        return self.proj(out)

class GlobalSelfAttention(nn.Module):
    """Multi Head Attention with RoPE (used in final stage)"""

    def __init__(self, dim, head_dim=32, spatial_dims: int = 2):
        super().__init__()
        assert dim % head_dim == 0, "dim must be divisible by head_dim"
        assert spatial_dims in (2, 3)
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.spatial_dims = spatial_dims
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.freq_cache = {}

    def forward(self, x, *spatial):
        B, N, C = x.shape

        # 1. Project to Q, K, V
        qkv = (
            self.qkv(x)
            .view(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # Shape: [B, num_heads, N, head_dim]
        if self.spatial_dims == 3:
            freqs = _get_rope_axial(self.freq_cache, spatial, self.head_dim, x.device, B)
        else:
            freqs = _get_rope(self.freq_cache, N, self.head_dim, x.device, B)
        q = apply_rotary_emb(q.permute(0, 2, 1, 3), freqs).permute(0, 2, 1, 3)
        k = apply_rotary_emb(k.permute(0, 2, 1, 3), freqs).permute(0, 2, 1, 3)

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class SparseGroupingLayer(nn.Module):
    def __init__(
        self,
        in_h: int,
        in_w: int,
        dim_in: int,
        dim_out: int,
        window=3,
        local: bool = True,
        num_iters: int = 3,
        rpb_fix: bool = False,
        efficient: bool = True,
        in_d: int = None,
        spatial_dims: int = 2,
    ):
        super().__init__()
        assert spatial_dims in (2, 3)
        self.spatial_dims = spatial_dims
        self.efficient = efficient

        self.sparse_maps = False
        self._a_ups_sparse = None   # (B, S, *out_grid, M) — efficient-local path
        self._a_up_dense = None     # (B, N_in, N_out) — dense-stage fallback
        self.Hi, self.Wi = (
            in_h,
            in_w,
        )  # Dimensions of the input tokens - X_in in algorithm 1 in the paper
        self.Ho, self.Wo = (
            in_h // 2,
            in_w // 2,
        )  # Dimensions of the output tokens - X_out in algorithm 1 in the paper
        if spatial_dims == 3:
            assert in_d is not None, "in_d must be provided for spatial_dims=3"
            self.Di, self.Do = in_d, in_d // 2
            # input/output spatial extents used by the seed conv reshape (D, H, W)
            self.in_spatial = (in_d, in_h, in_w)
            self.out_spatial = (in_d // 2, in_h // 2, in_w // 2)
            self.N_in = in_d * in_h * in_w
            self.N_out = (in_d // 2) * (in_h // 2) * (in_w // 2)  # N_in / 8
        else:
            self.Di = self.Do = None
            self.in_spatial = (in_h, in_w)
            self.out_spatial = (in_h // 2, in_w // 2)
            self.N_in, self.N_out = in_h * in_w, (in_h // 2) * (in_w // 2)  # N_in / 4
        self.dim_in = dim_in  # Dimension of the input tokens
        self.dim_out = dim_out  # Dimension of the output tokens
        self.local = local  # Whether to use local self attention
        self.num_iters = num_iters  # Number of iterations in the sparse grouping layer
        self.window = window  # Window size for the local self attention
        
        self.rpb_fix = rpb_fix  # Whether to fix the relative positional bias (rpb) or make it learnable


        # Initial convolution layer for downsampling and create the initial slots - line 1 in algorithm 1 in the paper
        conv_cls = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.seed_conv = conv_cls(
            in_channels=dim_in,
            out_channels=dim_out,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )
        # Initialize the weights of the convolution layer
        nn.init.kaiming_normal_(
            self.seed_conv.weight, nonlinearity="relu"
        )  

        # Project X_in and X_out into query = q_proj(X_out), key = k_proj(X_in), and value = v_proj(X_in) vectors.
        self.q_proj = nn.Linear(in_features=dim_out, out_features=dim_in, bias=False)
        self.k_proj = nn.Linear(in_features=dim_in, out_features=dim_in, bias=False)
        self.v_proj = nn.Linear(in_features=dim_in, out_features=dim_out, bias=False)

        # MLP layer for updating the slots - line 10 in algorithm 1 in the paper
        hidden_dim = int(dim_out * 2)
        self.mlp = nn.Sequential(
            nn.Linear(dim_out, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim_out)
        )

        self.ln_in, self.ln_out = nn.LayerNorm(dim_in), nn.LayerNorm(dim_out)
        self.ln_attn, self.ln_mlp = nn.LayerNorm(dim_out), nn.LayerNorm(dim_out)
        self.tau = nn.Parameter(torch.tensor(math.log(dim_in**-0.5)))

        if local:
            w = window if window is not None else 3
            # number of sub-tokens per output (2×2 patch in 2D, 2×2×2 in 3D) and
            # local window footprint (w² vs w³).
            self.n_sub = 2 ** spatial_dims
            self.win_vol = w ** spatial_dims
            # M_loc / qidx_dense are dense (N_in × N_out) buffers used ONLY by the
            # non-efficient _sparse_forward. They scale as N² and blow up at high
            # resolution (e.g. ~64 GiB for the stage-1 layer at whole256). The
            # efficient NATTEN path never reads them, so only build them when needed.
            if not efficient:
                if spatial_dims == 3:
                    self.register_buffer(
                        "M_loc", build_M_loc_3d(in_d, in_h, in_w, window=w), persistent=False
                    )
                    self.register_buffer(
                        "qidx_dense", build_qidx_dense_3d(in_d, in_h, in_w, window=w), persistent=False
                    )
                else:
                    self.register_buffer(
                        "M_loc", build_M_loc(in_h, in_w, window=w), persistent=False
                    )
                    self.register_buffer(
                        "qidx_dense", build_qidx_dense(in_h, in_w, window=w), persistent=False
                    )
            self.rpb = nn.Parameter(torch.zeros(self.win_vol))
            nn.init.trunc_normal_(self.rpb, std=0.02)

            if efficient:
                if spatial_dims == 3:
                    Do, Ho, Wo = in_d // 2, in_h // 2, in_w // 2
                    nb = build_nb_windowshift_3d(Do, Ho, Wo, w)
                    rg_flat, rgrid, rvalid, Mr = build_reverse_gather(nb, Do * Ho * Wo, w)
                    dense_idx = build_sparse_to_dense_idx_3d(nb, in_d, in_h, in_w, w)
                else:
                    Ho, Wo = in_h // 2, in_w // 2
                    nb = build_nb_windowshift(Ho, Wo, w)
                    rg_flat, rgrid, rvalid, Mr = build_reverse_gather(nb, Ho * Wo, w)
                    dense_idx = build_sparse_to_dense_idx(nb, in_h, in_w, w)
                self.eff_Mr = Mr
                self.register_buffer("eff_rg_flat", rg_flat, persistent=False)
                self.register_buffer("eff_rgrid", rgrid, persistent=False)
                self.register_buffer("eff_rvalid", rvalid, persistent=False)
                self.register_buffer("eff_dense_idx", dense_idx, persistent=False)

    def _seed_slots(self, x):
        """Seed output slots from a strided conv on the spatial grid (line 1 of
        Algorithm 1). Works for 2D (Conv2d over Hi×Wi) and 3D (Conv3d over
        Di×Hi×Wi); returns ln_out-normalised tokens (B, N_out, dim_out)."""
        B = x.shape[0]
        feat = x.transpose(1, 2).reshape(B, self.dim_in, *self.in_spatial)
        out = self.seed_conv(feat).flatten(2).transpose(1, 2)
        return self.ln_out(out)


    # ----- dense -------------------------------------------------------
    def _dense_forward(self, x):
        B, N_in, _ = x.shape
        G = 1
        eps = 1e-6
        x_out = self._seed_slots(x)  # (B, N_out, self.dim_out)
        x_in_normed = self.ln_in(x)
        k = self.k_proj(x_in_normed)  # Shape: (B, N_in, self.dim_in)
        v = self.v_proj(x_in_normed)  # Shape: (B, N_in, self.dim_out)

        for _ in range(self.num_iters):
            x_out_normed = self.ln_out(x_out)
            q = self.q_proj(x_out_normed)  # Shape: (B, N_out, self.dim_out)
            
            if G == 1:
                logits = torch.bmm(k, q.transpose(1, 2)) * self.tau.exp()
            else: # this can probably go
                # (B, N, dim_in) -> (B, N, G, head_dim) -> (B, G, N, head_dim)
                k_g = k.view(B, N_in, G, self.head_dim).permute(0, 2, 1, 3)
                q_g = q.view(B, self.N_out, G, self.head_dim).permute(0, 2, 1, 3)
                if self.use_cosine_logits:
                    k_g, q_g = F.normalize(k_g, dim=-1), F.normalize(q_g, dim=-1)
                             
                # per-group logits: (B, G, N_in, N_out)
                logits_g = torch.matmul(k_g, q_g.transpose(-2, -1)) * self.tau.exp()
                # average across groups before softmax: (B, N_in, N_out)
                logits = logits_g.mean(dim=1)
                
            
            #logits = torch.bmm(k, q.transpose(1, 2)) * self.tau  # (B, N_in, N_out)
            #logits = torch.bmm(k, q.transpose(1, 2)) * self.tau.exp()
            a_ups = logits.softmax(dim=-1) + eps # THIS ONE I ADDED
            col_sums = a_ups.sum(dim=1, keepdim=True)  # Shape: (B, 1, N_out)
            a_down = a_ups / col_sums  # Shape: (B, N_in, N_out)

            updates = torch.bmm(a_down.transpose(1, 2), v)

            attn_update = self.ln_attn(updates)
            x_out = x_out + attn_update
            
            mlp_update = self.ln_mlp(self.mlp(x_out))
            x_out = x_out + mlp_update

        return x_out, a_ups, a_down

    # # ----- sparse ------------------------------------------------------
    def _sparse_forward(self, x):
        B, N_in, _ = x.shape
        G = 1 # fix -> G parameter needs to be removed
        eps = 1e-6
        # 1. Seed slots ------------------------------------------------------
        x_out = self._seed_slots(x)

        x_in_normed = self.ln_in(x)

        k = self.k_proj(x_in_normed)  # (B, Nin, d)
        v = self.v_proj(x_in_normed)  # (B, Nin, Dout)

        for _ in range(self.num_iters):
            x_out_normed = self.ln_out(x_out)
            q = self.q_proj(x_out_normed)  # (B, Nout, d)
            
            if G == 1:
                logits = (k @ q.transpose(1, 2)) * self.tau.exp()
            else:
                k_g = k.view(B, N_in, G, self.head_dim).permute(0, 2, 1, 3)
                q_g = q.view(B, self.N_out, G, self.head_dim).permute(0, 2, 1, 3)
                if self.use_cosine_logits:
                    k_g, q_g = F.normalize(k_g, dim=-1), F.normalize(q_g, dim=-1)
                logits_g = torch.matmul(k_g, q_g.transpose(-2, -1)) * self.tau.exp()
                logits = logits_g.mean(dim=1)  # (B, N_in, N_out)

            # 3. logits with learnable τ and rel-pos bias
            #logits = (k @ q.transpose(1, 2)) * self.tau  # τ·kqᵀ
            #logits = (k @ q.transpose(1, 2)) * self.tau.exp()  # τ·kqᵀ
            if self.rpb_fix:
                bias = self.rpb[self.qidx_dense.clamp(min=0)] * (self.qidx_dense >= 0).float()
            else:
                bias = self.rpb[self.qidx_dense]
            logits = logits + bias.unsqueeze(0)  # (B, Nin, Nout)
            logits = logits + self.M_loc  # + M_loc (0 / −1e4)


            # 5. row soft-max
            a_ups = logits.softmax(dim=-1) + eps

            # 6. column renormalisation
            col_sums = a_ups.sum(dim=1, keepdim=True)  # (B,1,Nout)
            a_down = a_ups / (col_sums + 1e-8)  # columns sum to 1

            # 9. slot update
            updates = torch.bmm(a_down.transpose(1, 2), v)  # (B,Nout,Dout)
            attn_update = self.ln_attn(updates)
            x_out = x_out + attn_update

            mlp_update = self.ln_mlp(self.mlp(x_out))
            x_out = x_out + mlp_update

        return x_out, a_ups, a_down

    # # ----- sparse (efficient, NATTEN kernels) --------------------------
    def _sparse_forward_efficient(self, x):
        """Paper Algorithm 2: block-sparse local grouping via NATTEN.

        Equivalent to `_sparse_forward` in the interior; differs only on the
        ≤(window//2)-pixel border (window-shift vs clamp neighbourhood) and in
        that eps is added only within each input's window (not to every entry).
        Returns dense (a_ups, a_down) for downstream Markov-chain compatibility.

        Handles both 2D (na2d, 2×2 patch → 4 sub-tokens, window²) and 3D (na3d,
        2×2×2 patch → 8 sub-tokens, window³) via `self.spatial_dims`.
        """
        
        B, N_in, _ = x.shape
        w = self.window if self.window is not None else 3
        nd = self.spatial_dims
        S = self.n_sub            # 4 (2D) or 8 (3D)
        M = self.win_vol          # w² (2D) or w³ (3D)
        N_out = self.N_out
        Mr = self.eff_Mr
        eps = 1e-6

        # 1. Seed slots
        x_out = self._seed_slots(x)
        x_in_normed = self.ln_in(x)
        k = self.k_proj(x_in_normed)  # (B, N_in, dim_in)
        v = self.v_proj(x_in_normed)  # (B, N_in, dim_out)

        # Unfold input tokens into 2^nd patches → S "heads" on the output grid.
        if nd == 2:
            Ho, Wo = self.out_spatial
            grid = (Ho, Wo)
            def unfold(t, d):
                return (
                    t.view(B, Ho, 2, Wo, 2, d)
                    .permute(0, 2, 4, 1, 3, 5)
                    .reshape(B, S, Ho, Wo, d)
                    .contiguous()
                )
            na_qk = natten_F.na2d_qk
        else:
            Do, Ho, Wo = self.out_spatial
            grid = (Do, Ho, Wo)
            def unfold(t, d):
                return (
                    t.view(B, Do, 2, Ho, 2, Wo, 2, d)
                    .permute(0, 2, 4, 6, 1, 3, 5, 7)
                    .reshape(B, S, Do, Ho, Wo, d)
                    .contiguous()
                )
            na_qk = natten_F.na3d_qk

        k_unf = unfold(k, self.dim_in)   # (B, S, *grid, dim_in)
        v_unf = unfold(v, self.dim_out)  # (B, S, *grid, dim_out)
        v_grid = v_unf.reshape(B, S, N_out, self.dim_out)

        rg = self.eff_rg_flat.view(1, 1, N_out * Mr).expand(B, S, -1)
        rvalid = self.eff_rvalid.view(1, 1, N_out, Mr)
        vgather = self.eff_rgrid.reshape(1, 1, N_out * Mr, 1).expand(B, S, N_out * Mr, self.dim_out)
        rpb_bias = self.rpb.view(*([1] * (2 + nd)), M)  # broadcasts over (B, S, *grid)

        a_ups = a_down = None
        for _ in range(self.num_iters):
            q = self.q_proj(self.ln_out(x_out))                 # (B, N_out, dim_in)
            q_exp = (
                q.view(B, *grid, self.dim_in)
                .unsqueeze(1)
                .expand(B, S, *grid, self.dim_in)
                .contiguous()
            )
            # input-centric cross-attention logits (B, S, *grid, M)
            logits = na_qk(k_unf, q_exp, w) * self.tau.exp() + rpb_bias
            a_ups = logits.softmax(dim=-1) + eps                 # row softmax over outputs

            # reverse gather → output-centric (B, S, N_out, Mr) and column-normalise
            a_flat = a_ups.reshape(B, S, N_out * M)
            a_rev = torch.gather(a_flat, 2, rg).view(B, S, N_out, Mr) * rvalid
            denom = a_rev.sum(dim=(1, 3))                        # (B, N_out)
            a_down_rev = a_rev / (denom[:, None, :, None] + 1e-8)

            # aggregate values: updates[j] = Σ_{contributing inputs} a_down · v
            v_rev = v_grid.gather(2, vgather).view(B, S, N_out, Mr, self.dim_out)
            updates = (a_down_rev.unsqueeze(-1) * v_rev).sum(dim=(1, 3))  # (B, N_out, dim_out)

            attn_update = self.ln_attn(updates)
            x_out = x_out + attn_update

            mlp_update = self.ln_mlp(self.mlp(x_out))
            x_out = x_out + mlp_update

        # Block-sparse path: keep a_ups in its sparse (B, S, *grid, M) form and let
        # upsample_logits() apply it via NATTEN na_av. Avoids the dense (N_in × N_out)
        # tensor entirely (~64 GiB for the stage-1 layer at whole256).
        if self.sparse_maps:
            self._a_ups_sparse = a_ups
            return x_out, None, None

        # Densify final a_ups / a_down for downstream (Markov-chain composition).
        a_ups_sparse = a_ups.reshape(B, -1)                      # (B, S·N_out·M)
        lin = self.eff_dense_idx.view(1, -1).expand(B, -1)
        a_ups_dense = x.new_zeros(B, N_in * N_out)
        a_ups_dense.scatter_(1, lin, a_ups_sparse)
        a_ups_dense = a_ups_dense.view(B, N_in, N_out)
        col_sums = a_ups_dense.sum(dim=1, keepdim=True)
        a_down_dense = a_ups_dense / (col_sums + 1e-8)
        return x_out, a_ups_dense, a_down_dense

    def _forward_with_override(self, x, a_ups):
        """Use pre-computed a_ups (e.g. from T1) to aggregate features from x (e.g. T2)."""
        x_out = self._seed_slots(x)  # (B, N_out, dim_out) — seeded from x's own features
        x_in_normed = self.ln_in(x)
        v = self.v_proj(x_in_normed)  # (B, N_in, dim_out) — value vectors from x

        a_down = None
        for _ in range(self.num_iters):
            col_sums = a_ups.sum(dim=1, keepdim=True)  # (B, 1, N_out)
            a_down = a_ups / (col_sums + 1e-8)
            updates = torch.bmm(a_down.transpose(1, 2), v)  # (B, N_out, dim_out)
            attn_update = self.ln_attn(updates)
            x_out = x_out + attn_update

            mlp_update = self.ln_mlp(self.mlp(x_out))
            x_out = x_out + mlp_update

        return x_out, a_ups, a_down

    def upsample_logits(self, logits_out):
        # is this used?
        """Apply this layer's up-assignment to token logits: (B, N_out, C) -> (B, N_in, C),
        i.e. the equivalent of bmm(A_ups, logits_out), without materialising A_ups.

        Requires a preceding forward() with sparse_maps=True (which stashes the sparse
        a_ups). For dense stages (local=False) it falls back to the stored dense A_ups.
        """
        if self._a_up_dense is not None:
            return torch.bmm(self._a_up_dense, logits_out)
        if self._a_ups_sparse is None:
            raise RuntimeError(
                "upsample_logits() called before a sparse_maps forward(); no a_ups stored."
            )
        a = self._a_ups_sparse                      # (B, S, *grid, M)
        B = a.shape[0]
        C = logits_out.shape[-1]
        S = self.n_sub
        w = self.window if self.window is not None else 3
        # NATTEN's fp16 kernels require the per-head feature dim (here = num_classes)
        # to be a multiple of 2 (32-bit alignment). num_classes is typically odd
        # (e.g. 15), so pad the value channels to the next even size and slice back.
        Cp = C + (C % 2)
        if self.spatial_dims == 3:
            Do, Ho, Wo = self.out_spatial
            Di, Hi, Wi = self.in_spatial
            g = logits_out.view(B, Do, Ho, Wo, C)
            if Cp != C:
                g = torch.nn.functional.pad(g, (0, Cp - C))
            g = g.unsqueeze(1).expand(B, S, Do, Ho, Wo, Cp).contiguous()
            per_sub = natten_F.na3d_av(a, g, w, 1)  # (B, S, Do, Ho, Wo, Cp); na3d_av needs explicit dilation
            # fold S=8 sub-tokens back to the input grid (inverse of the unfold in
            # _sparse_forward_efficient: view→permute(0,2,4,6,1,3,5,7))
            x = (
                per_sub.view(B, 2, 2, 2, Do, Ho, Wo, Cp)
                .permute(0, 4, 1, 5, 2, 6, 3, 7)
                .reshape(B, Di, Hi, Wi, Cp)
            )
        else:
            Ho, Wo = self.out_spatial
            Hi, Wi = self.in_spatial
            g = logits_out.view(B, Ho, Wo, C)
            if Cp != C:
                g = torch.nn.functional.pad(g, (0, Cp - C))
            g = g.unsqueeze(1).expand(B, S, Ho, Wo, Cp).contiguous()
            per_sub = natten_F.na2d_av(a, g, w, 1)   # (B, S, Ho, Wo, Cp)
            x = (
                per_sub.view(B, 2, 2, Ho, Wo, Cp)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(B, Hi, Wi, Cp)
            )
        x = x.reshape(B, self.N_in, Cp)
        return x[..., :C] if Cp != C else x

    def forward(self, x: torch.Tensor, a_ups_override=None):
        # x: (B, N, D)
        if a_ups_override is not None:
            return self._forward_with_override(x, a_ups_override)
        if not self.local:
            out = self._dense_forward(x)
        elif self.efficient:
            out = self._sparse_forward_efficient(x)
        else:
            out = self._sparse_forward(x)
        # In sparse_maps mode the efficient-local path already returned (x_out, None,
        # None) with the sparse a_ups stashed. For dense / non-efficient stages, stash
        # the (small) dense A_ups here so upsample_logits() can bmm with it, and avoid
        # propagating it downstream.
        if self.sparse_maps and out[1] is not None:
            x_out, a_up, _ = out
            self._a_up_dense = a_up
            return x_out, None, None
        return out

class SeNaTraBlock(nn.Module):
    def __init__(
        self,
        H: int,
        W: int,
        dim: int,
        mlp_ratio: float = 3.0,
        local: bool = True,
        drop_path=0.3,
        D: int = None,
        spatial_dims: int = 2,
        attn_window: int = 7,
    ):
        super().__init__()
        self.H, self.W, self.D = H, W, D
        self.spatial_dims = spatial_dims
        # spatial extent passed to (local) neighborhood attention
        self.spatial = (D, H, W) if spatial_dims == 3 else (H, W)
        self.ln1 = nn.LayerNorm(dim)
        if local:
            self.attn = LocalSelfAttention(dim, head_dim=32, window=attn_window, spatial_dims=spatial_dims)
        else:
            self.attn = GlobalSelfAttention(dim=dim, head_dim=32, spatial_dims=spatial_dims)
        self.ln2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        # Layer norm, attention, and skip connection
        x_norm = self.ln1(x)
        x_attn = self.attn(x_norm, *self.spatial)
        x_drop = self.drop_path(x_attn)
        x = x + x_drop

        # Layer norm, MLP, and skip connection
        x_norm = self.ln2(x)
        x_mlp = self.mlp(x_norm)
        x_drop = self.drop_path(x_mlp)
        x = x + x_drop

        return x

class SeNaTraStage(nn.Module):
    """
    SeNaTraStage is a stage of the SeNaTra backbone shown in Figure 1a of the paper.
    Its main building blocks are:
    - Sparse Grouping Layer:
        - use_group is False on the first stage, and True on the other stages.
        - Grouping layer is applied locally in the second and third stages.
        - Dense grouping is applied in the fourth stage.
    - SeNaTra Blocks:
        - This block consists of a self-attention layer, layer normalization, and an MLP layer.
        - The self-attention layer is applied locally in the first three stages.
        - Global self-attention is applied in the fourth stage.
        - The output of the stage is the output of the last SeNaTra block.
    """

    def __init__(
        self,
        in_h: int,
        in_w: int,
        dim_in: int,
        dim_out: int,
        depth: int,
        mlp_ratio: float,
        use_group: bool,
        dense_group: bool,
        local_blocks: bool,
        num_iters: int = 3,
        rpb_fix: bool = False,
        s3_group_window: int = 0,
        efficient_grouping: bool = True,
        in_d: int = None,
        spatial_dims: int = 2,
        attn_window: int = 7,

    ):
        super().__init__()
        assert spatial_dims in (2, 3)
        self.spatial_dims = spatial_dims
        self.use_group = use_group

        # === Grouping layer (downsampling) ===
        if use_group:
            if s3_group_window > 0:
                _window = s3_group_window
                _local = True
            elif not dense_group:
                _window = 3
                _local = True
            else:
                _window = None
                _local = False
        
            self.group = SparseGroupingLayer(
                in_h=in_h,
                in_w=in_w,
                in_d=in_d,
                spatial_dims=spatial_dims,
                dim_in=dim_in,
                dim_out=dim_out,
                window=_window,
                local=_local,
                num_iters=num_iters,
                rpb_fix=rpb_fix,
                efficient=efficient_grouping and _local,
            )
            post_h, post_w = in_h // 2, in_w // 2
            post_d = (in_d // 2) if spatial_dims == 3 else None
            post_dim = dim_out
        else:
            self.group = None
            post_h, post_w, post_dim = in_h, in_w, dim_in
            post_d = in_d if spatial_dims == 3 else None

        self.blocks = nn.ModuleList(
            SeNaTraBlock(
                post_h, post_w, post_dim, mlp_ratio, local=local_blocks,
                D=post_d, spatial_dims=spatial_dims, attn_window=attn_window,
            )
            for _ in range(depth)
        )


    def forward(self, x, a_ups_override=None):

        A_up, A_down = None, None

        if self.use_group:
            x, A_up, A_down = self.group(x, a_ups_override=a_ups_override)

        for blk in self.blocks:
            x = blk(x)

        return x, A_up, A_down
