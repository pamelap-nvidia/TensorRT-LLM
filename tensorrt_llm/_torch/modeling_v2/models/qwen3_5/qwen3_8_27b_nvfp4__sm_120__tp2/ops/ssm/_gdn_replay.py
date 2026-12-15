# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cached-replay verify of the Gated-DeltaNet layer over the quantized (int16-row) state pool.

The legacy verify (``_gdn_verify``) stores the state after each of the ``P`` verify tokens to a
per-step snapshot buffer ``[batch, P, HV, 2V+4, K]`` (~1.6 MB per request, token and layer: about
9.8 GB at 32 requests, 4 tokens, 48 layers) and the cache manager copies the accepted snapshot
into the pool. Here the verify kernel stores no state: it saves the raw bf16 inputs it consumed
(k per key head, v / a / b per value head; ~16 KB per request, token and layer), and after
acceptance ``gdn_replay`` reloads the pre-step state from the pool and re-applies the accepted
tokens' updates. Both kernels run the same update and per-token requantization, in the same
tiling (``t1_config``), so the replayed pool state is bitwise the legacy promoted snapshot.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._gdn_decode_t1 import SOFTPLUS_BETA, SOFTPLUS_THRESHOLD, t1_config
from ._gdn_state_q8 import q8_load_rows


@triton.jit
def _gdn_update(b_h, b_k, b_v, b_a, b_b, b_A_log, b_dt_bias, softplus_beta, softplus_threshold):
    """One token's state update (``_gdn_verify_kernel`` arithmetic, same order). Returns the new
    fp32 state and the decay-normalized k used for the output."""
    x = b_a + b_dt_bias
    beta_x = softplus_beta * x
    softplus_x = tl.where(
        beta_x <= softplus_threshold,
        (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
        x,
    )
    b_g = -tl.exp(b_A_log) * softplus_x
    b_beta = 1.0 / (1.0 + tl.exp(-b_b))
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_h *= tl.exp(b_g)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= b_beta
    b_h += b_k[None, :] * b_v[:, None]
    return b_h


@triton.jit
def _requant(b_h):
    """Row-wise int16 requantization (``q8_store_rows`` arithmetic): codes, scales."""
    amax = tl.max(tl.abs(b_h), axis=1)
    qmax = 32767.0
    nz = amax > 0.0
    inv = tl.where(nz, qmax / tl.where(nz, amax, 1.0), 0.0)
    s = amax / qmax
    y = tl.minimum(tl.maximum(libdevice.rint(b_h * inv[:, None]), -qmax), qmax)
    return y, s


@triton.jit
def _gdn_verify_save_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    pool,
    slots,
    k_save,
    v_save,
    ab_save,
    scale,
    stride_q,
    stride_k,
    stride_v,
    stride_a,
    stride_b,
    s_pool_0,
    pool_dim0,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    P: tl.constexpr,
):
    NV: tl.constexpr = V // BV
    pid = tl.program_id(0)
    i_nh = pid // NV
    i_v = pid % NV
    i_n = (i_nh // HV).to(tl.int64)
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    head_bytes: tl.constexpr = (2 * V + (V * 4) // K) * K
    idx = tl.load(slots + i_n).to(tl.int64)
    has_state = idx >= 0
    tl.device_assert(idx < pool_dim0, "slot out of bounds")
    b_h = q8_load_rows(pool + idx * s_pool_0 + i_hv * head_bytes, o_v, o_k, has_state, K, V)
    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)
    for t in tl.static_range(P):
        row = i_n * P + t
        b_q = tl.load(q + row * stride_q + i_h * K + o_k).to(tl.float32)
        r_k = tl.load(k + row * stride_k + i_h * K + o_k)
        r_v = tl.load(v + row * stride_v + i_hv * V + o_v)
        r_b = tl.load(b + row * stride_b + i_hv)
        r_a = tl.load(a + row * stride_a + i_hv)
        # Save the raw inputs the replay re-reads (k once per key head, a / b once per value head).
        if i_v == 0:
            if i_hv % (HV // H) == 0:
                tl.store(k_save + row * (H * K) + i_h * K + o_k, r_k)
            tl.store(ab_save + row * (2 * HV) + i_hv, r_a)
            tl.store(ab_save + row * (2 * HV) + HV + i_hv, r_b)
        tl.store(v_save + row * (HV * V) + i_hv * V + o_v, r_v)
        b_k = r_k.to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q = b_q * scale
        b_h = _gdn_update(
            b_h,
            b_k,
            r_v.to(tl.float32),
            r_a.to(tl.float32),
            r_b.to(tl.float32),
            b_A_log,
            b_dt_bias,
            softplus_beta,
            softplus_threshold,
        )
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o + (row * HV + i_hv) * V + o_v, b_o.to(o.dtype.element_ty))
        y, s = _requant(b_h)
        b_h = y * s[:, None]


@triton.jit
def _gdn_replay_kernel(
    A_log,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    pool,
    slots,
    n_acc,
    k_save,
    v_save,
    ab_save,
    s_pool_0,
    pool_dim0,
    s_layer_pool,
    s_layer_k,
    s_layer_v,
    s_layer_ab,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    P: tl.constexpr,
):
    NV: tl.constexpr = V // BV
    pid = tl.program_id(0)
    # Program axis 1 walks stacked layers (`gdn_replay_layers`); one layer has stride 0.
    i_l = tl.program_id(1).to(tl.int64)
    pool += i_l * s_layer_pool
    k_save += i_l * s_layer_k
    v_save += i_l * s_layer_v
    ab_save += i_l * s_layer_ab
    A_log += i_l * HV
    dt_bias += i_l * HV
    i_nh = pid // NV
    i_v = pid % NV
    i_n = (i_nh // HV).to(tl.int64)
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    head_bytes: tl.constexpr = (2 * V + (V * 4) // K) * K
    idx = tl.load(slots + i_n).to(tl.int64)
    n = tl.load(n_acc + i_n)
    act = (idx >= 0) & (n > 0)
    tl.device_assert(idx < pool_dim0, "slot out of bounds")
    p_head = pool + idx * s_pool_0 + i_hv * head_bytes
    b_h = q8_load_rows(p_head, o_v, o_k, act, K, V)
    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)
    y = tl.zeros([BV, K], dtype=tl.float32)
    s = tl.zeros([BV], dtype=tl.float32)
    for t in tl.static_range(P):
        if t < n:
            row = i_n * P + t
            b_k = tl.load(k_save + row * (H * K) + i_h * K + o_k).to(tl.float32)
            b_v = tl.load(v_save + row * (HV * V) + i_hv * V + o_v).to(tl.float32)
            b_a = tl.load(ab_save + row * (2 * HV) + i_hv).to(tl.float32)
            b_b = tl.load(ab_save + row * (2 * HV) + HV + i_hv).to(tl.float32)
            b_h = _gdn_update(
                b_h, b_k, b_v, b_a, b_b, b_A_log, b_dt_bias, softplus_beta, softplus_threshold
            )
            y, s = _requant(b_h)
            b_h = y * s[:, None]
    p_q = p_head.to(tl.pointer_type(tl.int16))
    tl.store(p_q + o_v[:, None] * K + o_k[None, :], y.to(tl.int16), mask=act)
    p_s = (p_head + 2 * V * K).to(tl.pointer_type(tl.float32))
    tl.store(p_s + o_v, s, mask=act)


def replay_buffers(
    max_batch: int, p: int, h: int, hv: int, kd: int, vd: int, device, layers: int | None = None
) -> tuple:
    """Saved-input buffers: k ``[max_batch * p, H * K]``, v ``[.., HV * V]``, a|b ``[.., 2 * HV]`` (bf16);
    with ``layers``, each stacked over a leading layer axis (index it for one layer's buffers)."""
    rows = max_batch * p
    lead = () if layers is None else (layers,)
    return (
        torch.empty(*lead, rows, h * kd, dtype=torch.bfloat16, device=device),
        torch.empty(*lead, rows, hv * vd, dtype=torch.bfloat16, device=device),
        torch.empty(*lead, rows, 2 * hv, dtype=torch.bfloat16, device=device),
    )


def gdn_verify_save(q, k, v, a, b, A_log, dt_bias, pool, slots, saved, out, n: int, p: int):
    """The verify recurrence without state snapshots: writes ``out`` `[n*p, HV, V]` and saves the
    raw inputs into ``saved`` (`replay_buffers`); the pool is not written."""
    _, _, h, kd = k.shape
    hv, vd = v.shape[2], v.shape[3]
    bv, warps = t1_config(n * hv, vd)
    ks, vs, abs_ = saved
    with torch.cuda.device(q.device.index):
        _gdn_verify_save_kernel[(n * hv * (vd // bv),)](
            A_log,
            a,
            dt_bias,
            SOFTPLUS_BETA,
            SOFTPLUS_THRESHOLD,
            q,
            k,
            v,
            b,
            out,
            pool,
            slots,
            ks,
            vs,
            abs_,
            kd**-0.5,
            q.stride(1),
            k.stride(1),
            v.stride(1),
            a.stride(-2),
            b.stride(-2),
            pool.stride(0),
            pool.shape[0],
            H=h,
            HV=hv,
            K=kd,
            V=vd,
            BV=bv,
            P=p,
            num_warps=warps,
            num_stages=1,
        )
    return out


def gdn_replay(A_log, dt_bias, pool, slots, n_acc, saved, n: int, p: int, h: int, kd: int):
    """Fold the first ``n_acc[i]`` saved tokens of request ``i`` into its pool state (in place)."""
    ks, vs, abs_ = saved
    hv = A_log.shape[0]
    vd = vs.shape[1] // hv
    bv, warps = t1_config(n * hv, vd)
    with torch.cuda.device(pool.device.index):
        _gdn_replay_kernel[(n * hv * (vd // bv),)](
            A_log,
            dt_bias,
            SOFTPLUS_BETA,
            SOFTPLUS_THRESHOLD,
            pool,
            slots,
            n_acc,
            ks,
            vs,
            abs_,
            pool.stride(0),
            pool.shape[0],
            0,
            0,
            0,
            0,
            H=h,
            HV=hv,
            K=kd,
            V=vd,
            BV=bv,
            P=p,
            num_warps=warps,
            num_stages=1,
        )


def gdn_replay_layers(
    A_log, dt_bias, pools, slots, n_acc, saved, n: int, p: int, h: int, kd: int
) -> None:
    """`gdn_replay` of every layer in one launch. ``A_log`` / ``dt_bias`` are ``[L, HV]``, ``pools`` a
    ``[L, slots, ...]`` view whose layers sit at a constant stride, ``saved`` stacked
    ``replay_buffers(..., layers=L)``."""
    ks, vs, abs_ = saved
    layers, hv = A_log.shape
    assert dt_bias.shape == A_log.shape and A_log.is_contiguous() and dt_bias.is_contiguous()
    assert pools.shape[0] == layers and ks.shape[0] == layers, (tuple(pools.shape), tuple(ks.shape))
    assert pools[0, 0].is_contiguous(), "each slot's state must be one contiguous block"
    vd = vs.shape[2] // hv
    bv, warps = t1_config(n * hv, vd)
    with torch.cuda.device(pools.device.index):
        _gdn_replay_kernel[(n * hv * (vd // bv), layers)](
            A_log,
            dt_bias,
            SOFTPLUS_BETA,
            SOFTPLUS_THRESHOLD,
            pools,
            slots,
            n_acc,
            ks,
            vs,
            abs_,
            pools.stride(1),
            pools.shape[1],
            pools.stride(0),
            ks.stride(0),
            vs.stride(0),
            abs_.stride(0),
            H=h,
            HV=hv,
            K=kd,
            V=vd,
            BV=bv,
            P=p,
            num_warps=warps,
            num_stages=1,
        )
