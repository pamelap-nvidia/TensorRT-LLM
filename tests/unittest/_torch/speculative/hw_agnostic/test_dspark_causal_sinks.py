# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal DSpark drafters with attention sinks and NVFP4 head tensors.

NVIDIA's Nemotron-3.5-Lightning DSpark drafter attends causally within the
block (``dflash_config.causal``) over a 1024-token sliding window, adds a
learned per-head sink logit to every softmax denominator, and ships its fc
and Markov ``w2`` as NVFP4. These tests check the mask resolution and the
heads' guards (CPU), the NVFP4 dequantization against a per-element decode
(CPU), and the VANILLA block attention with sinks against a dense fp32 oracle
(CUDA with flash-attn).
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.modeling_dflash import (
    dequantize_nvfp4_weight,
    dflash_apply_attention_sinks,
    take_nvfp4_dequantized,
)
from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM, MLADSparkForCausalLM


def _wrapper(cls, config, layer_windows=()):
    wrapper = cls.__new__(cls)
    torch.nn.Module.__init__(wrapper)
    wrapper.config = config
    wrapper._is_dflash2 = False
    wrapper._uses_lilicorr = False
    wrapper._sliding_layers_causal = False
    wrapper.dflash_attention_backend = "VANILLA"
    wrapper._layer_windows = list(layer_windows)
    return wrapper


def _lightning_like_config(num_layers=2, window=1024, **extra):
    return SimpleNamespace(
        num_hidden_layers=num_layers,
        layer_types=["sliding_attention"] * num_layers,
        sliding_window=window,
        dflash_config={
            "causal": True,
            "use_swa": True,
            "swa_window_size": window,
            "attention_sink_bias": True,
        },
        **extra,
    )


@pytest.mark.cpu_only
def test_causal_drafter_is_causal_with_a_left_window_on_every_layer():
    config = _lightning_like_config()
    wrapper = _wrapper(GQADSparkForCausalLM, config, layer_windows=[(1023, 1023)] * 2)
    for layer_idx in range(2):
        assert wrapper._get_attention_mask_args(layer_idx) == (True, (1023, 0))
        assert wrapper._resolve_block_attention(layer_idx) == (True, (1023, 0))
    assert wrapper.validate_block_attention_windows() == []  # VANILLA takes both bounds as given


@pytest.mark.cpu_only
def test_causal_drafter_without_a_window_is_plain_causal():
    config = SimpleNamespace(
        num_hidden_layers=2, layer_types=["full_attention"] * 2, dflash_query_causal=True
    )
    wrapper = _wrapper(GQADSparkForCausalLM, config)
    for layer_idx in range(2):
        assert wrapper._get_attention_mask_args(layer_idx) == (True, (-1, -1))
        assert wrapper._resolve_block_attention(layer_idx) == (True, (-1, -1))


@pytest.mark.cpu_only
def test_non_causal_drafter_resolution_is_unchanged():
    config = _lightning_like_config()
    config.dflash_config["causal"] = False
    wrapper = _wrapper(GQADSparkForCausalLM, config, layer_windows=[(1023, 1023)] * 2)
    assert wrapper._get_attention_mask_args(0) == (False, (1023, 1023))
    assert wrapper._resolve_block_attention(0) == (False, (1023, 1023))


@pytest.mark.cpu_only
def test_only_the_gqa_block_decode_accepts_a_causal_drafter():
    config = SimpleNamespace(dflash_config={"causal": True})
    gqa = GQADSparkForCausalLM.__new__(GQADSparkForCausalLM)
    torch.nn.Module.__init__(gqa)
    gqa._init_dspark_heads(config)
    assert gqa.shift_label is True and not gqa.has_markov_head

    mla = MLADSparkForCausalLM.__new__(MLADSparkForCausalLM)
    torch.nn.Module.__init__(mla)
    with pytest.raises(ValueError, match="non-causal DSpark convention"):
        mla._init_dspark_heads(config)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "dflash_config, top_level, shift_label",
    [
        ({}, {}, True),  # undeclared: the DSpark default
        ({"sample_from_anchor": False}, {}, False),  # NVIDIA Lightning DSpark: slots 1..K
        ({}, {"sample_from_anchor": False}, False),
        ({"sample_from_anchor": True}, {}, True),
        (
            {"shift_label": True, "sample_from_anchor": False},
            {},
            True,
        ),  # an explicit shift_label wins
        ({"shift_label": False}, {"sample_from_anchor": True}, False),
    ],
)
def test_sample_from_anchor_selects_the_slot_layout(dflash_config, top_level, shift_label):
    config = SimpleNamespace(dflash_config=dict(dflash_config), **top_level)
    gqa = GQADSparkForCausalLM.__new__(GQADSparkForCausalLM)
    torch.nn.Module.__init__(gqa)
    gqa._init_dspark_heads(config)
    assert gqa.shift_label is shift_label


@pytest.mark.cpu_only
def test_sink_declaration_is_read_from_the_dflash_config():
    assert GQADSparkForCausalLM._declares_attention_sinks(_lightning_like_config())
    assert not GQADSparkForCausalLM._declares_attention_sinks(SimpleNamespace(dflash_config={}))


# ---------------------------------------------------------------------------
# NVFP4 dequantization
# ---------------------------------------------------------------------------

_E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _random_nvfp4(rows, cols, group=16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (rows, cols), generator=gen, dtype=torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scale = (torch.rand(rows, cols // group, generator=gen) * 4 + 0.01).to(torch.float8_e4m3fn)
    scale_2 = torch.tensor(0.0123, dtype=torch.float32)
    return codes, packed, scale, scale_2


def _decode_reference(codes, scale, scale_2, group=16):
    rows, cols = codes.shape
    out = torch.empty(rows, cols, dtype=torch.float32)
    for r in range(rows):
        for c in range(cols):
            code = int(codes[r, c])
            value = _E2M1_MAGNITUDES[code & 7] * (-1.0 if code & 8 else 1.0)
            out[r, c] = value * float(scale[r, c // group].float()) * float(scale_2)
    return out


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dequantize_nvfp4_weight_matches_a_per_element_decode(dtype):
    codes, packed, scale, scale_2 = _random_nvfp4(6, 64)
    got = dequantize_nvfp4_weight(packed, scale, scale_2, dtype, device="cpu")
    assert got.shape == (6, 64) and got.dtype == dtype
    torch.testing.assert_close(
        got, _decode_reference(codes, scale, scale_2).to(dtype), atol=0, rtol=0
    )


@pytest.mark.cpu_only
def test_dequantize_nvfp4_weight_rejects_a_scale_that_does_not_tile():
    _, packed, scale, scale_2 = _random_nvfp4(4, 64)
    with pytest.raises(ValueError, match="does not tile"):
        dequantize_nvfp4_weight(packed, scale[:, :3], scale_2, torch.float32, device="cpu")


@pytest.mark.cpu_only
def test_take_nvfp4_dequantized_consumes_scales_and_leaves_plain_tensors(monkeypatch):
    codes, packed, scale, scale_2 = _random_nvfp4(4, 32)
    plain = torch.randn(4, 4)
    weights = {
        "fc.weight": packed,
        "fc.weight_scale": scale,
        "fc.weight_scale_2": scale_2,
        "hidden_norm.weight": plain,
    }
    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_dflash.dequantize_nvfp4_weight",
        lambda w, s, s2, dtype: dequantize_nvfp4_weight(w, s, s2, dtype, device="cpu"),
    )
    out = take_nvfp4_dequantized(weights, ("fc", "markov_head.markov_w2"), torch.float32)
    assert set(out) == {"fc.weight", "hidden_norm.weight"}
    assert out["hidden_norm.weight"] is plain
    torch.testing.assert_close(out["fc.weight"], _decode_reference(codes, scale, scale_2))
    assert "fc.weight_scale" in weights  # the caller's dict is not mutated

    with pytest.raises(ValueError, match="cannot dequantize"):
        take_nvfp4_dequantized(
            {"fc.weight": packed, "fc.weight_scale": scale}, ("fc",), torch.float32
        )


# ---------------------------------------------------------------------------
# GPU: the drafter's head tensors and the VANILLA block attention with sinks
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _sink_stub(num_layers=2, num_heads=4, backend="VANILLA", declares=True):
    wrapper = GQADSparkForCausalLM.__new__(GQADSparkForCausalLM)
    torch.nn.Module.__init__(wrapper)
    wrapper.config = SimpleNamespace(
        num_attention_heads=num_heads,
        dflash_config={"attention_sink_bias": True} if declares else {},
    )
    wrapper.dflash_attention_backend = backend
    wrapper.model = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=SimpleNamespace(num_heads=num_heads))] * num_layers
    )
    wrapper.model_config = SimpleNamespace(mapping=SimpleNamespace(tp_rank=0))
    return wrapper


@requires_cuda
def test_attention_sinks_are_taken_per_layer_as_float32():
    wrapper = _sink_stub()
    sinks = [torch.randn(4, dtype=torch.bfloat16) for _ in range(2)]
    weights = {f"layers.{i}.self_attn.attention_sink_bias": s for i, s in enumerate(sinks)}
    weights["layers.0.self_attn.q_proj.weight"] = torch.zeros(1)
    rest = wrapper._take_attention_sinks(weights)
    assert set(rest) == {"layers.0.self_attn.q_proj.weight"}
    assert wrapper._attention_sinks.dtype == torch.float32
    for i in range(2):
        torch.testing.assert_close(wrapper._block_attention_sinks(i).cpu(), sinks[i].float())


@requires_cuda
def test_attention_sink_guards():
    with pytest.raises(ValueError, match="ships no"):
        _sink_stub()._take_attention_sinks({"layers.0.self_attn.q_proj.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="one per draft layer"):
        _sink_stub()._take_attention_sinks(
            {"layers.0.self_attn.attention_sink_bias": torch.zeros(4)}
        )
    two_layers = {f"layers.{i}.self_attn.attention_sink_bias": torch.zeros(4) for i in range(2)}
    with pytest.raises(ValueError, match="does not apply"):
        _sink_stub(backend="TRTLLM")._take_attention_sinks(two_layers)
    # Shipped but not declared: still applied, never dropped.
    stub = _sink_stub(declares=False)
    stub._take_attention_sinks(two_layers)
    assert stub._attention_sinks.shape == (2, 4)


@requires_cuda
def test_markov_w2_is_dequantized_to_markov_w1_dtype():
    vocab, rank = 64, 32
    codes, packed, scale, scale_2 = _random_nvfp4(vocab, rank)
    w1 = torch.randn(vocab, rank, dtype=torch.bfloat16)
    wrapper = GQADSparkForCausalLM.__new__(GQADSparkForCausalLM)
    torch.nn.Module.__init__(wrapper)
    wrapper._init_dspark_heads(SimpleNamespace(dflash_config={"markov_rank": rank}))
    wrapper.config = SimpleNamespace(vocab_size=vocab, hidden_size=16)
    wrapper.model_config = SimpleNamespace(torch_dtype=torch.float16)
    rest, _ = wrapper._take_dspark_head_weights(
        {
            "markov_head.markov_w1.weight": w1,
            "markov_head.markov_w2.weight": packed,
            "markov_head.markov_w2.weight_scale": scale,
            "markov_head.markov_w2.weight_scale_2": scale_2,
            "fc.weight": torch.zeros(1),
        }
    )
    assert set(rest) == {"fc.weight"}
    assert wrapper.markov_w2.dtype == torch.bfloat16 and wrapper.markov_w2.shape == (vocab, rank)
    torch.testing.assert_close(
        wrapper.markov_w2.cpu(), _decode_reference(codes, scale, scale_2).to(torch.bfloat16)
    )


def _flash_attn_with_kvcache():
    try:
        from flash_attn import flash_attn_with_kvcache
    except ImportError:
        pytest.skip("flash-attn is not installed")
    return flash_attn_with_kvcache


def _dense_oracle(query, k_cache, v_cache, slots, ctx_lens, window_left, sinks):
    """fp32 block attention: query j at position C + j sees keys in [C + j - window_left, C + j], plus a sink."""
    batch, blk, num_heads, head_dim = query.shape
    group = num_heads // k_cache.shape[2]
    out = torch.empty(batch, blk, num_heads, head_dim, dtype=torch.float32, device=query.device)
    for b in range(batch):
        total = ctx_lens[b] + blk
        keys = k_cache[slots[b], :total].float().repeat_interleave(group, dim=1)
        values = v_cache[slots[b], :total].float().repeat_interleave(group, dim=1)
        for j in range(blk):
            pos = ctx_lens[b] + j
            lo = 0 if window_left < 0 else max(0, pos - window_left)
            logits = torch.einsum("hd,khd->hk", query[b, j].float(), keys[lo : pos + 1])
            logits = logits / math.sqrt(head_dim)
            if sinks is not None:
                logits = torch.cat([logits, sinks.view(-1, 1)], dim=1)
            probs = torch.softmax(logits, dim=1)[:, : pos + 1 - lo]
            out[b, j] = torch.einsum("hk,khd->hd", probs, values[lo : pos + 1])
    return out


@requires_cuda
@pytest.mark.parametrize("window_left", [1023, 63, -1])
@pytest.mark.parametrize("with_sinks", [True, False])
def test_vanilla_block_attention_with_sinks_matches_the_oracle(window_left, with_sinks):
    """The VANILLA call of the block decode (causal, left window, sinks via the LSE) against the dense oracle,
    for requests whose context is shorter and longer than the window, in a pool addressed by slot."""
    flash_attn_with_kvcache = _flash_attn_with_kvcache()
    torch.manual_seed(0)
    device, dtype = "cuda", torch.bfloat16
    num_heads, num_kv_heads, head_dim, blk = 32, 2, 128, 8
    ctx_lens = [5, 700, 1500]
    slots = [2, 0, 3]
    capacity = max(ctx_lens) + blk
    k_cache = torch.randn(4, capacity, num_kv_heads, head_dim, device=device, dtype=dtype)
    v_cache = torch.randn(4, capacity, num_kv_heads, head_dim, device=device, dtype=dtype)
    # Peaky rows (O(1) outputs) and sinks near the rows' LSE, so that a dropped
    # or misapplied sink is far outside the tolerance.
    query = (torch.randn(len(slots), blk, num_heads, head_dim, device=device) * 3).to(dtype)
    sinks = (torch.randn(num_heads, device=device) * 2 + 9).float() if with_sinks else None
    seq_lens_after = torch.tensor(ctx_lens, device=device, dtype=torch.int32) + blk
    out = flash_attn_with_kvcache(
        q=query,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=seq_lens_after,
        cache_batch_idx=torch.tensor(slots, device=device, dtype=torch.int32),
        causal=True,
        window_size=(window_left, 0) if window_left >= 0 else (-1, -1),
        return_softmax_lse=with_sinks,
    )
    if with_sinks:
        out = dflash_apply_attention_sinks(*out, sinks)
    expected = _dense_oracle(query, k_cache, v_cache, slots, ctx_lens, window_left, sinks)
    assert out.dtype == dtype
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
    if with_sinks:
        without = _dense_oracle(query, k_cache, v_cache, slots, ctx_lens, window_left, None)
        assert (without - expected).abs().max() > 0.2


@requires_cuda
def test_sink_correction_is_exact_on_the_lse():
    """sigmoid(lse - sink) is the exact Z / (Z + exp(sink)) rescale, including for a dominant sink."""
    torch.manual_seed(0)
    out = torch.randn(2, 3, 4, 8, device="cuda")
    lse = torch.randn(2, 4, 3, device="cuda") * 5
    sinks = torch.tensor([-30.0, 0.0, 3.0, 40.0], device="cuda")
    got = dflash_apply_attention_sinks(out, lse, sinks)
    z = lse.exp()
    expected = out * (z / (z + sinks.exp().view(1, -1, 1))).transpose(1, 2).unsqueeze(-1)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
