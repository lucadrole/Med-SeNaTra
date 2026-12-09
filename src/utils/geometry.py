import math

import torch



def build_M_loc(Hi: int, Wi: int, window: int = 3, dtype=torch.float32):
    """
    Builds a local attention mask of shape (N_in, N_out), where each (i, j) entry is:
    - 0 if output slot j is within the 3x3 window centered around input token i,
    - -1e4 otherwise.
    """
    Ho, Wo = Hi // 2, Wi // 2
    N_in = Hi * Wi
    N_out = Ho * Wo
    large_neg = -1e4

    # initialise everything to "forbidden"
    mask = torch.full((N_in, N_out), large_neg, dtype=dtype)  # (N_in, N_out)

    # 1. (row, col) coordinate of every input token
    in_rows, in_cols = torch.meshgrid(
        torch.arange(Hi), torch.arange(Wi), indexing="ij"
    )  # each (Hi, Wi)
    in_rows = in_rows.flatten()  # (Nin,)
    in_cols = in_cols.flatten()

    # 2. central output slot each input maps to (integer down-sampling by 2)
    out_r0 = (in_rows // 2).clamp(0, Ho - 1)
    out_c0 = (in_cols // 2).clamp(0, Wo - 1)

    # 3. for every shift inside the 3×3 window, mark the position "allowed"
    half_w = window // 2  # 1 for a 3×3 window
    in_idx = torch.arange(N_in)  # vectorised over all inputs

    for dr in range(-half_w, half_w + 1):
        for dc in range(-half_w, half_w + 1):
            out_r = (out_r0 + dr).clamp(0, Ho - 1)
            out_c = (out_c0 + dc).clamp(0, Wo - 1)
            out_idx = out_r * Wo + out_c  # flatten to 1-D index
            mask[in_idx, out_idx] = 0.0  # allow this connection

    return mask

def build_qidx_dense(Hi: int, Wi: int, window: int = 3):
    """
    Returns a dense index matrix of shape (N_in, N_out), where each (i, j) entry
    indicates the relative position of input token i to output slot j within
    the window:
    - Values in {0 .. window*window-1} map to window positions,
    - -1 indicates (i, j) is outside the local window.
    """
    Ho, Wo = Hi // 2, Wi // 2
    N_in, N_out = Hi * Wi, Ho * Wo
    half_w = window // 2
    idx = torch.full((N_in, N_out), -1, dtype=torch.long)

    in_r, in_c = torch.meshgrid(
        torch.arange(Hi),
        torch.arange(Wi),
        indexing="ij",
    )
    in_r, in_c = in_r.flatten(), in_c.flatten()
    out_r0, out_c0 = in_r // 2, in_c // 2

    off2i = {}
    k = 0
    for dr in range(-half_w, half_w + 1):
        for dc in range(-half_w, half_w + 1):
            off2i[(dr, dc)] = k
            k += 1

    in_idx = torch.arange(N_in)
    for dr in range(-half_w, half_w + 1):
        for dc in range(-half_w, half_w + 1):
            out_r = (out_r0 + dr).clamp(0, Ho - 1)
            out_c = (out_c0 + dc).clamp(0, Wo - 1)
            out_idx = out_r * Wo + out_c
            idx[in_idx, out_idx] = off2i[(dr, dc)]

    return idx


# === Efficent implementation helpers ===
# -----------------------------------------------------------------------------
# Efficient (sparse) grouping helpers — paper Algorithm 2 (Appendix E.1)
#
# The naive `_sparse_forward` materialises the dense (N_in × N_out) assignment
# matrix and masks it with `M_loc` (paper Algorithm 1). The efficient path keeps
# the assignment block-sparse: it computes the cross-attention logits with the
# NATTEN `na2d_qk` CUDA kernel over the down-sampled (H/2 × W/2) grid (input
# tokens unfolded into 2×2 patches → a 4-"head" tensor), and performs the
# column-normalisation / value-aggregation via precomputed reverse-neighbour
# gathers. This avoids the O(N_in·N_out) matrix during the L refinement
# iterations (the source of the naive path's quadratic memory).
#
# Boundary convention: NATTEN uses *window-shift* neighbourhoods (the window
# slides to stay in-bounds near borders), whereas `build_M_loc` / `build_qidx_dense`
# use *clamp*. The two therefore agree exactly in the interior but differ on the
# ≤ (window//2)-pixel border. This matches the paper, which uses the NATTEN
# kernels for local grouping.
# -----------------------------------------------------------------------------
def build_nb_windowshift(Ho: int, Wo: int, window: int = 3):
    """Neighbour-index map matching NATTEN's window-shift rule.

    Returns NB of shape (N_out, window²) where NB[p, k] is the flat index of the
    k-th (raster-ordered) neighbour of output token p on the Ho×Wo grid. For a
    query at coordinate i (size L, half=window//2) the window start is
    clamp(i-half, 0, L-window); neighbours are start..start+window-1.
    """
    half = window // 2
    pr = torch.arange(Ho)
    pc = torch.arange(Wo)
    sr = (pr - half).clamp(0, max(Ho - window, 0))   # (Ho,)
    sc = (pc - half).clamp(0, max(Wo - window, 0))   # (Wo,)
    a = torch.arange(window)
    rows = (sr[:, None] + a[None, :])                # (Ho, window)
    cols = (sc[:, None] + a[None, :])                # (Wo, window)
    # NB[(pr,pc), (kr,kc)] = rows[pr,kr]*Wo + cols[pc,kc]
    NB = (rows[:, None, :, None] * Wo + cols[None, :, None, :])  # (Ho, Wo, window, window)
    return NB.reshape(Ho * Wo, window * window).contiguous()


def build_reverse_gather(NB: torch.Tensor, N_out: int, window: int):
    """Reverse-neighbour structure for column-normalisation / aggregation.

    For each output token j, collect every (g, n) such that NB[g, n] == j, i.e.
    every input grid-cell g that assigns to j (and the slot n carrying that
    weight). Returns:
        rg_flat : (N_out, Mr) long — flat index g*window^ndim + n into the sparse
                  a_ups tensor (per sub-token head).
        rgrid   : (N_out, Mr) long — the grid cell g (for gathering values).
        rvalid  : (N_out, Mr) float — 1 for real entries, 0 for padding.
        Mr      : int — max reverse-neighbour count (padded width).

    Dimension-agnostic: the per-output neighbour count M is taken from NB's
    second axis (window² in 2D, window³ in 3D), so the same routine serves both.
    """
    M = NB.shape[1]
    buckets = [[] for _ in range(N_out)]
    NB_l = NB.tolist()
    for g in range(N_out):
        row = NB_l[g]
        for n in range(M):
            buckets[row[n]].append((g, n))
    Mr = max(len(b) for b in buckets)
    rg_flat = torch.zeros(N_out, Mr, dtype=torch.long)
    rgrid = torch.zeros(N_out, Mr, dtype=torch.long)
    rvalid = torch.zeros(N_out, Mr)
    for j in range(N_out):
        for m, (g, n) in enumerate(buckets[j]):
            rg_flat[j, m] = g * M + n
            rgrid[j, m] = g
            rvalid[j, m] = 1.0
    return rg_flat, rgrid, rvalid, Mr


def build_sparse_to_dense_idx(NB: torch.Tensor, Hi: int, Wi: int, window: int):
    """Flat (N_in·N_out) scatter index to densify the sparse a_ups for return
    (downstream Markov-chain composition uses dense matrices). Order matches the
    sparse layout a_ups.reshape(B, 4·N_out·window²) with axes (sub, pr, pc, n).
    """
    Ho, Wo = Hi // 2, Wi // 2
    N_in, N_out, M = Hi * Wi, Ho * Wo, window * window
    NB_l = NB.tolist()
    lin = torch.empty(4 * N_out * M, dtype=torch.long)
    f = 0
    for s in range(4):
        ar, ac = s // 2, s % 2                # sub-token offset within the 2×2 patch
        for pr in range(Ho):
            r = 2 * pr + ar
            for pc in range(Wo):
                c = 2 * pc + ac
                i = r * Wi + c                # input flat index
                row = NB_l[pr * Wo + pc]
                for n in range(M):
                    lin[f] = i * N_out + row[n]   # (i, j) flattened
                    f += 1
    return lin




# -----------------------------------------------------------------------------
# 3D geometry helpers — volumetric counterparts of the 2D builders above.
#
# Everything generalises the 2D logic from (Hi, Wi) grids and 2×2 patches to
# (Di, Hi, Wi) grids and 2×2×2 patches. Grouping halves all three spatial dims,
# so N_out = N_in / 8 and the local window is window³ (instead of window²).
# The 8 sub-tokens of a 2×2×2 patch are ordered s = (a_d*2 + a_h)*2 + a_w, which
# matches the unfold/permute used in `SparseGroupingLayer._sparse_forward_efficient`.
# -----------------------------------------------------------------------------
def build_M_loc_3d(Di: int, Hi: int, Wi: int, window: int = 3, dtype=torch.float32):
    """3D local attention mask (N_in, N_out): 0 inside the window³ neighbourhood
    of each output token, -1e4 otherwise (clamp boundary convention)."""
    Do, Ho, Wo = Di // 2, Hi // 2, Wi // 2
    N_in, N_out = Di * Hi * Wi, Do * Ho * Wo
    large_neg = -1e4
    mask = torch.full((N_in, N_out), large_neg, dtype=dtype)

    in_d, in_h, in_w = torch.meshgrid(
        torch.arange(Di), torch.arange(Hi), torch.arange(Wi), indexing="ij"
    )
    in_d, in_h, in_w = in_d.flatten(), in_h.flatten(), in_w.flatten()
    out_d0 = (in_d // 2).clamp(0, Do - 1)
    out_h0 = (in_h // 2).clamp(0, Ho - 1)
    out_w0 = (in_w // 2).clamp(0, Wo - 1)

    half = window // 2
    in_idx = torch.arange(N_in)
    for dd in range(-half, half + 1):
        for dh in range(-half, half + 1):
            for dw in range(-half, half + 1):
                od = (out_d0 + dd).clamp(0, Do - 1)
                oh = (out_h0 + dh).clamp(0, Ho - 1)
                ow = (out_w0 + dw).clamp(0, Wo - 1)
                out_idx = (od * Ho + oh) * Wo + ow
                mask[in_idx, out_idx] = 0.0
    return mask


def build_qidx_dense_3d(Di: int, Hi: int, Wi: int, window: int = 3):
    """3D relative-position index (N_in, N_out) in {0 .. window³-1}, -1 outside."""
    Do, Ho, Wo = Di // 2, Hi // 2, Wi // 2
    N_in, N_out = Di * Hi * Wi, Do * Ho * Wo
    half = window // 2
    idx = torch.full((N_in, N_out), -1, dtype=torch.long)

    in_d, in_h, in_w = torch.meshgrid(
        torch.arange(Di), torch.arange(Hi), torch.arange(Wi), indexing="ij"
    )
    in_d, in_h, in_w = in_d.flatten(), in_h.flatten(), in_w.flatten()
    out_d0, out_h0, out_w0 = in_d // 2, in_h // 2, in_w // 2

    off2i = {}
    k = 0
    for dd in range(-half, half + 1):
        for dh in range(-half, half + 1):
            for dw in range(-half, half + 1):
                off2i[(dd, dh, dw)] = k
                k += 1

    in_idx = torch.arange(N_in)
    for dd in range(-half, half + 1):
        for dh in range(-half, half + 1):
            for dw in range(-half, half + 1):
                od = (out_d0 + dd).clamp(0, Do - 1)
                oh = (out_h0 + dh).clamp(0, Ho - 1)
                ow = (out_w0 + dw).clamp(0, Wo - 1)
                out_idx = (od * Ho + oh) * Wo + ow
                idx[in_idx, out_idx] = off2i[(dd, dh, dw)]
    return idx


# === efficent geometry ===


def build_nb_windowshift_3d(Do: int, Ho: int, Wo: int, window: int = 3):
    """3D neighbour-index map matching NATTEN's window-shift rule.

    Returns NB (N_out, window³) where NB[p, k] is the flat index of the k-th
    (raster-ordered over d,h,w) neighbour of output token p on the Do×Ho×Wo grid.
    """
    half = window // 2
    sd = (torch.arange(Do) - half).clamp(0, max(Do - window, 0))
    sh = (torch.arange(Ho) - half).clamp(0, max(Ho - window, 0))
    sw = (torch.arange(Wo) - half).clamp(0, max(Wo - window, 0))
    a = torch.arange(window)
    dd = sd[:, None] + a[None, :]   # (Do, window)
    hh = sh[:, None] + a[None, :]   # (Ho, window)
    ww = sw[:, None] + a[None, :]   # (Wo, window)
    # NB[(pd,ph,pw),(kd,kh,kw)] = (dd[pd,kd]*Ho + hh[ph,kh])*Wo + ww[pw,kw]
    NB = (
        (dd[:, None, None, :, None, None] * Ho + hh[None, :, None, None, :, None]) * Wo
        + ww[None, None, :, None, None, :]
    )  # (Do, Ho, Wo, window, window, window)
    return NB.reshape(Do * Ho * Wo, window ** 3).contiguous()

def build_sparse_to_dense_idx_3d(NB: torch.Tensor, Di: int, Hi: int, Wi: int, window: int):
    """Flat (N_in·N_out) scatter index to densify the sparse 3D a_ups for return.
    Order matches a_ups.reshape(B, 8·N_out·window³) with axes (sub, pd, ph, pw, n),
    where sub = (a_d*2 + a_h)*2 + a_w over the 2×2×2 patch."""
    Do, Ho, Wo = Di // 2, Hi // 2, Wi // 2
    N_in, N_out, M = Di * Hi * Wi, Do * Ho * Wo, window ** 3
    NB_l = NB.tolist()
    lin = torch.empty(8 * N_out * M, dtype=torch.long)
    f = 0
    for s in range(8):
        a_d, a_h, a_w = s // 4, (s // 2) % 2, s % 2     # sub-token offset in the 2×2×2 patch
        for pd in range(Do):
            d_ = 2 * pd + a_d
            for ph in range(Ho):
                h_ = 2 * ph + a_h
                for pw in range(Wo):
                    w_ = 2 * pw + a_w
                    i = (d_ * Hi + h_) * Wi + w_          # input flat index
                    row = NB_l[(pd * Ho + ph) * Wo + pw]
                    for n in range(M):
                        lin[f] = i * N_out + row[n]       # (i, j) flattened
                        f += 1
    return lin

# functions for attention blocks

# RoPE helpers — ported verbatim from attn_gym.paged_attention.model so the
# rotary embedding is numerically identical to the parent repo (which imported
# these from attn_gym). Kept byte-for-byte, including precompute_freqs_cis's
# bfloat16 cast and device="cuda", so bit/allclose parity holds.
def apply_rotary_emb(x, freqs_cis):
    # x: [B, S, H, D], freqs_cis: [B, S, D//2, 2]
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)  # [B, S, H, D//2, 2]
    freqs_cis = freqs_cis.view(
        xshaped.size(0), xshaped.size(1), 1, xshaped.size(3), 2
    )  # [B, S, 1, D//2, 2]
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
        ],
        -1,
    )

    x_out2 = x_out2.flatten(3)
    return x_out2.type_as(x)


def apply_rope_scaling(freqs, rope_scaling):
    factor = rope_scaling["factor"]
    low_freq_factor = rope_scaling["low_freq_factor"]
    high_freq_factor = rope_scaling["high_freq_factor"]
    old_context_len = rope_scaling["original_max_position_embeddings"]

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    new_freqs = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            new_freqs.append(freq)
        elif wavelen > low_freq_wavelen:
            new_freqs.append(freq / factor)
        else:
            assert low_freq_wavelen != high_freq_wavelen
            smooth = (old_context_len / wavelen - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            new_freqs.append((1 - smooth) * freq / factor + smooth * freq)
    return torch.tensor(new_freqs, dtype=freqs.dtype, device=freqs.device)


def precompute_freqs_cis(
    seq_len: int,
    n_elem: int,
    base: int = 10000,
    dtype: torch.dtype = torch.bfloat16,
    rope_scaling=None,
):
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    if rope_scaling is not None:
        freqs = apply_rope_scaling(freqs, rope_scaling)
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=dtype, device="cuda")


def _get_rope(freq_cache, seq_len, dim, device, batch_size):
    key = (seq_len, dim, device, batch_size)
    if key not in freq_cache:
        freqs = precompute_freqs_cis(seq_len=seq_len, n_elem=dim)
        freqs = freqs.to(device)  # [S, D//2, 2]
        freqs = freqs.unsqueeze(0).expand(batch_size, -1, -1, -1)  # -> [B, S, D//2, 2]
        freq_cache[key] = freqs
    return freq_cache[key]

def _get_rope_axial(freq_cache, spatial_shape, dim, device, batch_size, base: int = 10000):
    """Axial RoPE for N-D grids (used for 3D; 2D keeps the 1D `_get_rope`).

    The 1D RoPE above rotates by each token's *flattened* index, so in 3D two
    voxels that are spatially adjacent across depth end up H*W apart in position
    space. This splits the head_dim's frequency pairs into one contiguous block
    per spatial axis, and rotates each block by that axis's coordinate, so the
    positional signal reflects true (d, h, w) locality.

    Returns [B, N, dim//2, 2] with N = prod(spatial_shape) in raster order (first
    axis outermost, last innermost) — matching the token layout in the attention
    modules. Same `inv_freq` schedule as `precompute_freqs_cis`.
    """
    key = ("axial", tuple(spatial_shape), dim, device, batch_size)
    if key not in freq_cache:
        nd = len(spatial_shape)
        pairs = dim // 2
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, device=device)[:pairs].float() / dim)
        )  # [pairs]
        # block-assign each frequency pair to one axis (e.g. 16 pairs -> 6/5/5 in 3D)
        per_axis = [pairs // nd + (1 if i < pairs % nd else 0) for i in range(nd)]
        axis_of_pair = torch.repeat_interleave(
            torch.arange(nd, device=device),
            torch.tensor(per_axis, device=device),
        )  # [pairs]
        grids = torch.meshgrid(
            *[torch.arange(s, device=device) for s in spatial_shape], indexing="ij"
        )
        coords = torch.stack([g.reshape(-1).float() for g in grids], dim=0)  # [nd, N]
        # angle[n, j] = coord_{axis(j)}(n) * inv_freq[j]
        angle = (coords[axis_of_pair] * inv_freq.unsqueeze(1)).transpose(0, 1)  # [N, pairs]
        freqs = torch.stack([angle.cos(), angle.sin()], dim=-1)  # [N, pairs, 2]
        freqs = freqs.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()
        freq_cache[key] = freqs
    return freq_cache[key]
