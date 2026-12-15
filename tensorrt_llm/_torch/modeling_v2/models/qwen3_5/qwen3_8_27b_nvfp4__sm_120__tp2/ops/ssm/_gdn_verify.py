# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Speculative-decoding verify step of the Gated-DeltaNet layer over the quantized state pool.

``P`` consecutive tokens of each sequence run in one launch: the state is dequantized from
the pool once, every token applies the single-token update of ``_gdn_decode_t1`` (same math,
same order), and the state after each token is requantized (and, between tokens, read back
through its quantization, exactly as ``P`` separate single-token launches would) and stored
to that token's row of the per-step snapshot buffer. The pool itself is not written: the
cache manager promotes the snapshot of the last accepted token after verification.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ._gdn_decode_t1 import SOFTPLUS_BETA, SOFTPLUS_THRESHOLD, t1_config
from ._gdn_state_q8 import q8_load_rows


@triton.jit
def _gdn_verify_kernel(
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
    snap,
    scale,
    stride_q,
    stride_k,
    stride_v,
    stride_a,
    stride_b,
    s_pool_0,
    s_snap_n,
    s_snap_t,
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
    p_head = pool + idx * s_pool_0 + i_hv * head_bytes
    b_h = q8_load_rows(p_head, o_v, o_k, has_state, K, V)

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

    for t in tl.static_range(P):
        row = i_n * P + t
        b_q = tl.load(q + row * stride_q + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(k + row * stride_k + i_h * K + o_k).to(tl.float32)
        b_v = tl.load(v + row * stride_v + i_hv * V + o_v).to(tl.float32)
        b_b = tl.load(b + row * stride_b + i_hv).to(tl.float32)
        b_a = tl.load(a + row * stride_a + i_hv).to(tl.float32)

        x = b_a + b_dt_bias
        beta_x = softplus_beta * x
        softplus_x = tl.where(
            beta_x <= softplus_threshold,
            (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
            x,
        )
        b_g = -tl.exp(b_A_log) * softplus_x
        b_beta = 1.0 / (1.0 + tl.exp(-b_b))

        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale

        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        b_h += b_k[None, :] * b_v[:, None]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o + (row * HV + i_hv) * V + o_v, b_o.to(o.dtype.element_ty))

        # Requantize (the `q8_store_rows` arithmetic) into this token's snapshot row, and read
        # the state back through the quantization for the next token.
        amax = tl.max(tl.abs(b_h), axis=1)
        qmax = 32767.0
        nz = amax > 0.0
        inv = tl.where(nz, qmax / tl.where(nz, amax, 1.0), 0.0)
        s = amax / qmax
        y = tl.minimum(tl.maximum(libdevice.rint(b_h * inv[:, None]), -qmax), qmax)
        sp = snap + i_n * s_snap_n + t * s_snap_t + i_hv * head_bytes
        p_q = sp.to(tl.pointer_type(tl.int16))
        tl.store(p_q + o_v[:, None] * K + o_k[None, :], y.to(tl.int16), mask=has_state)
        p_s = (sp + 2 * V * K).to(tl.pointer_type(tl.float32))
        tl.store(p_s + o_v, s, mask=has_state)
        b_h = y * s[:, None]


def gdn_verify(q, k, v, a, b, A_log, dt_bias, pool, slots, snap, out, n: int, p: int):
    """``q, k`` `[1, n*p, H, K]`, ``v`` `[1, n*p, HV, V]` (request-major rows), ``a, b``
    `[n*p, HV]`; ``snap`` the per-step snapshot buffer `[>= n, >= p, HV, 2V+4, K]` (int8);
    writes ``out`` `[n*p, HV, V]`."""
    _, _, h, kd = k.shape
    hv, vd = v.shape[2], v.shape[3]
    bv, warps = t1_config(n * hv, vd)
    grid = (n * hv * (vd // bv),)
    with torch.cuda.device(q.device.index):
        _gdn_verify_kernel[grid](
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=SOFTPLUS_BETA,
            softplus_threshold=SOFTPLUS_THRESHOLD,
            q=q,
            k=k,
            v=v,
            b=b,
            o=out,
            pool=pool,
            slots=slots,
            snap=snap,
            scale=kd**-0.5,
            stride_q=q.stride(1),
            stride_k=k.stride(1),
            stride_v=v.stride(1),
            stride_a=a.stride(-2),
            stride_b=b.stride(-2),
            s_pool_0=pool.stride(0),
            s_snap_n=snap.stride(0),
            s_snap_t=snap.stride(1),
            pool_dim0=pool.shape[0],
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


@triton.jit
def _conv_snap_kernel(
    x,
    x_stride,
    conv,
    conv_s0,
    conv_s1,
    slots,
    snap,
    snap_s0,
    snap_s1,
    snap_s2,
    D,
    P: tl.constexpr,
    W: tl.constexpr,
    BD: tl.constexpr,
):
    """Conv-state snapshots for all `P` tokens, from the state before the step and the raw
    (pre-conv) inputs: snapshot t holds the last `W` inputs ending at token t, oldest first."""
    n = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    m = d < D
    slot = tl.load(slots + n).to(tl.int64)
    ok = slot >= 0
    for t in tl.static_range(P):
        for c in tl.static_range(W):
            j = t - (W - 1) + c  # token index of window column c
            if j < 0:
                val = tl.load(conv + slot * conv_s0 + d * conv_s1 + (W + j), mask=m & ok, other=0.0)
            else:
                val = tl.load(x + (n * P + j) * x_stride + d, mask=m & ok, other=0.0)
            tl.store(snap + n * snap_s0 + t * snap_s1 + d * snap_s2 + c, val, mask=m & ok)


def conv_snapshots(mixed_qkv, conv, slots, snap, n: int, p: int):
    """Fill ``snap[:n, :p]`` (`[B, T, D, W]`, the cache manager's intermediate conv windows)
    for the step about to run; must be called before the conv update modifies the state."""
    d, w = conv.shape[1], conv.shape[2]
    bd = 256
    _conv_snap_kernel[(n, triton.cdiv(d, bd))](
        mixed_qkv,
        mixed_qkv.stride(0),
        conv,
        conv.stride(0),
        conv.stride(1),
        slots,
        snap,
        snap.stride(0),
        snap.stride(1),
        snap.stride(2),
        d,
        P=p,
        W=w,
        BD=bd,
    )


@triton.jit
def _conv_verify_kernel(
    x,
    x_stride,
    conv,
    conv_s0,
    conv_s1,
    conv_s2,
    w,
    w_s0,
    slots,
    snap,
    snap_s0,
    snap_s1,
    snap_s2,
    D,
    P: tl.constexpr,
    BD: tl.constexpr,
):
    """The verify step's whole conv in one launch: for each token in order, its window snapshot
    (`_conv_snap_kernel`'s), the causal conv step (``causal_conv1d_update``'s seqlen-1 kernel:
    the `fmaf` chain over the taps from 0, ``v * rcp_rn(1 + __expf(-v))``, one rounding to the
    row's dtype, written over the input), and the window's advance; the state is written once."""
    n = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    m = d < D
    slot = tl.load(slots + n).to(tl.int64)
    ok = m & (slot >= 0)
    w0 = tl.load(w + d * w_s0 + 0, mask=m, other=0.0).to(tl.float32)
    w1 = tl.load(w + d * w_s0 + 1, mask=m, other=0.0).to(tl.float32)
    w2 = tl.load(w + d * w_s0 + 2, mask=m, other=0.0).to(tl.float32)
    w3 = tl.load(w + d * w_s0 + 3, mask=m, other=0.0).to(tl.float32)
    cp = conv + slot * conv_s0 + d * conv_s1
    s0 = tl.load(cp, mask=ok, other=0.0)
    s1 = tl.load(cp + conv_s2, mask=ok, other=0.0)
    s2 = tl.load(cp + 2 * conv_s2, mask=ok, other=0.0)
    for t in tl.static_range(P):
        xp = x + (n * P + t) * x_stride + d
        xt = tl.load(xp, mask=ok, other=0.0)
        sp = snap + n * snap_s0 + t * snap_s1 + d * snap_s2
        tl.store(sp, s1, mask=ok)
        tl.store(sp + 1, s2, mask=ok)
        tl.store(sp + 2, xt, mask=ok)
        acc = tl.fma(w0, s0.to(tl.float32), 0.0)
        acc = tl.fma(w1, s1.to(tl.float32), acc)
        acc = tl.fma(w2, s2.to(tl.float32), acc)
        acc = tl.fma(w3, xt.to(tl.float32), acc)
        y = acc * libdevice.rcp_rn(1.0 + libdevice.fast_expf(-acc))
        tl.store(xp, y.to(xp.dtype.element_ty), mask=ok)
        s0 = s1
        s1 = s2
        s2 = xt
    tl.store(cp, s0, mask=ok)
    tl.store(cp + conv_s2, s1, mask=ok)
    tl.store(cp + 2 * conv_s2, s2, mask=ok)


def conv_verify(mixed_qkv, conv, weight, slots, snap, n: int, p: int):
    """``conv_snapshots`` followed by ``p`` single-token ``causal_conv1d_update`` steps (SiLU, no
    bias) over ``mixed_qkv`` `[n*p, D]` (request-major rows, any row stride), in one launch and
    bitwise equal to that sequence: fills ``snap[:n, :p]``, writes the conv output over
    ``mixed_qkv`` and advances each named slot of ``conv`` `[S, D, 3]` by ``p`` tokens. Width 4 only
    (the model's ``conv_w`` `[D, 4]`); a slot of -1 is skipped."""
    d = conv.shape[1]
    assert conv.shape[2] == 3 and weight.shape == (d, 4), (tuple(conv.shape), tuple(weight.shape))
    assert weight.stride(1) == 1 and snap.stride(3) == 1 and mixed_qkv.stride(1) == 1
    assert conv.dtype == mixed_qkv.dtype == weight.dtype == snap.dtype
    bd = 128
    _conv_verify_kernel[(n, triton.cdiv(d, bd))](
        mixed_qkv,
        mixed_qkv.stride(0),
        conv,
        conv.stride(0),
        conv.stride(1),
        conv.stride(2),
        weight,
        weight.stride(0),
        slots,
        snap,
        snap.stride(0),
        snap.stride(1),
        snap.stride(2),
        d,
        P=p,
        BD=bd,
        num_warps=4,
    )
