# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's KV cache manager: the Qwen3.5 hybrid manager without in-forward snapshots, and
with the speculative recurrent state replayed instead of snapshotted.

The built-in Gated-DeltaNet mixer implements the in-forward snapshot split (it writes the
state at a planned snapshot position P into staging rows while the chunk runs on to the
prompt end), and `Qwen35HybridCacheManager` declares that support. This target's prefill
writes only the chunk's final state, so the manager declares no support: the scheduler then
cuts a prompt at P into two context steps, and the state at P is the first step's final
state. Declared through `RuntimeHooks.kv_cache_manager_cls`.

Speculation: the stock conventional state (`GDNIntermediateState`) keeps the recurrent state
after every verify token of every request, `[layers, max_batch, 1 + draft_len]` states (48 x 32
x 4 x 1.6 MB = 9.8 GB at MTP-3), allocated outside the KV budget. `GDNConvSnapshotState` keeps
only the conv-window snapshots; the target's verify saves each token's raw inputs instead and
registers a replay (`register_recurrent_replay`) that `update_mamba_states` runs after the conv
promotion: it folds each request's accepted tokens into its pool slot, bitwise the promoted
snapshot (`ops/ssm/_gdn_replay.py`). ``TRTLLM_Q27_GDN_REPLAY=0`` restores the stock state.
"""

import os
import sys
from typing import Callable

import torch

from tensorrt_llm._torch.modules.fla.cache_manager import (
    GDNIntermediateState,
    Qwen35HybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaStateLayout,
    _promote_intermediate_states,
    _stack_state_views,
)

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

#: "0": the stock per-step recurrent snapshots (`GDNIntermediateState`).
_GDN_REPLAY = os.environ.get("TRTLLM_Q27_GDN_REPLAY", "1") != "0"


class GDNConvSnapshotState(GDNIntermediateState):
    """`GDNIntermediateState` without the recurrent-state snapshots: the conv windows after each
    verify token are kept and promoted as there; the recurrent state is advanced by the
    replay the target registers (`replay`), called with the same acceptance batch."""

    def __init__(self) -> None:
        super().__init__()
        self.replay: Callable[[MambaAcceptanceBatch], None] | None = None

    @override
    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        self._ssm_states = tuple(ssm_states)
        self._conv_states = tuple(conv_states)
        self._stacked_conv = _stack_state_views(conv_states)
        if not context.mamba_pp_layers or context.spec_config is None:
            return
        device = conv_states[0].device
        shape = [
            len(context.mamba_pp_layers),
            context.max_batch_size,
            context.spec_config.tokens_per_gen_step,
        ]
        self.intermediate_conv = torch.zeros(
            shape + list(context.conv_state_shape),
            dtype=context.conv_state_dtype,
            device=device,
        )
        self.intermediate_indices = torch.arange(
            context.max_batch_size, dtype=torch.int32, device=device
        )

    @override
    def update(self, batch: MambaAcceptanceBatch) -> None:
        if self.intermediate_indices is None:
            return
        assert self.replay is not None, "the model registered no recurrent-state replay"
        _promote_intermediate_states(
            self._conv_states, self.intermediate_conv, batch, self._stacked_conv
        )
        self.replay(batch)

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self.replay = None


class Qwen3827BSm120Tp1CacheManager(Qwen35HybridCacheManager):
    """`Qwen35HybridCacheManager` with no in-forward snapshot staging rows and, under
    speculation, `GDNConvSnapshotState`."""

    _supports_inforward_snapshot = False

    @override
    def _initialize_spec_state(self) -> GDNIntermediateState:
        if self.spec_config is None or not _GDN_REPLAY:
            return super()._initialize_spec_state()
        return GDNConvSnapshotState()

    @property
    def replays_recurrent_state(self) -> bool:
        """Whether acceptance runs the model's registered recurrent-state replay."""
        return isinstance(self._speculative_state, GDNConvSnapshotState)

    def register_recurrent_replay(self, replay: Callable[[MambaAcceptanceBatch], None]) -> None:
        """Install the model's replay: ``replay(batch)`` folds each generation request's first
        ``batch.num_accepted_tokens`` verify tokens into ``batch.destination_state_indices``."""
        assert self.replays_recurrent_state, "this manager keeps per-step recurrent snapshots"
        self._speculative_state.replay = replay
