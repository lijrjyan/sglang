"""BF16 routed experts on SM90 as two QuACK varlen grouped GEMMs.

One stable sort over the flattened top-k ids groups the routed rows of every
expert, so a call takes any number of experts. GEMM1 gathers its rows from
``hidden_states`` and applies the gated activation in the epilogue, storing only
the activation; GEMM2 runs on the sorted rows; ``shuffle_weighted_sum`` then adds
each token's top-k rows in slot order in FP32. Every step is deterministic.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

from sglang.kernels.ops.moe.shuffle_weighted_sum import shuffle_weighted_sum
from sglang.srt.utils.custom_op import register_custom_op


@functools.cache
def _gemm_configs(gemm1_cluster_m: int):
    from quack.gemm_config import GemmConfig

    # QuACK's autotuner picks these on H100 for 768 experts at 64 to 57611 tokens;
    # pinning them keeps its 8-30 s sweep off the first call of every new shape.
    gemm1 = GemmConfig(
        tile_m=128,
        tile_n=256,
        pingpong=False,
        cluster_m=gemm1_cluster_m,
        cluster_n=1,
        is_dynamic_persistent=False,
        device_capacity=9,
    )
    gemm2 = GemmConfig(
        tile_m=192,
        tile_n=128,
        pingpong=True,
        cluster_m=1,
        cluster_n=2,
        is_dynamic_persistent=False,
        device_capacity=9,
    )
    return gemm1, gemm2


@functools.cache
def _gated_epilogue(alpha: Optional[float], limit: Optional[float]):
    from quack.activation import swiglu, swiglu_oai
    from quack.epilogue import gemm_epilogue, unpack

    if alpha is None:

        @gemm_epilogue(outputs=("postact",), mode="acc_pair")
        def silu_epilogue(acc):
            gate, up = unpack(acc)
            return {"postact": swiglu(gate, up)}

        return silu_epilogue

    @gemm_epilogue(outputs=("postact",), mode="acc_pair")
    def swiglu_oai_epilogue(acc):
        gate, up = unpack(acc)
        return {"postact": swiglu_oai(gate, up, alpha=alpha, limit=limit)}

    return swiglu_oai_epilogue


def _fused_experts_quack_fake(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


@register_custom_op(mutates_args=[], fake_impl=_fused_experts_quack_fake)
def fused_experts_quack(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
) -> torch.Tensor:
    """``sum_j topk_weights[:, j] * expert_j(hidden_states)`` with a gated SiLU.

    ``hidden_states`` is ``[tokens, hidden]``, ``w13`` is ``[experts, 2 * inter,
    hidden]``, ``w2`` is ``[experts, hidden, inter]``, all BF16. ``w13`` holds
    gate and up rows interleaved, or as ``[gate; up]`` halves when
    ``gate_up_interleaved`` is False; GEMM1 reads the halves in place.
    ``topk_ids`` is int32 or int64 in ``[0, experts)`` and ``topk_weights``
    FP32, both ``[tokens, top_k]``. Without ``gemm1_alpha`` the activation is
    ``silu(g) * u``; with it, the gpt-oss ``g * sigmoid(gemm1_alpha * g) *
    (u + 1)`` after clamping ``g`` from above and ``u`` on both sides at
    ``gemm1_clamp_limit``. Warm a shape outside CUDA graph capture first: its
    first call compiles the GEMMs.
    """
    from quack.epilogue.library import identity_epi

    num_experts, hidden = w13.shape[0], w13.shape[2]
    top_k = topk_ids.shape[1]
    num_routed = topk_ids.numel()

    sorted_ids, order = torch.sort(topk_ids.view(-1), stable=True)
    cu_seqlens = torch.searchsorted(
        sorted_ids,
        torch.arange(num_experts + 1, dtype=sorted_ids.dtype, device=order.device),
        out_int32=True,
    )
    token_of_row = torch.div(order, top_k, rounding_mode="floor").to(torch.int32)
    row_of_slot = torch.empty(num_routed, dtype=torch.int32, device=order.device)
    row_of_slot.scatter_(
        0, order, torch.arange(num_routed, dtype=torch.int32, device=order.device)
    )

    # GEMM1 runs without a CTA pair at hidden 256 or below 192 routed rows per expert.
    # On H100, MAGI-2 (hidden 256) is 1.01x to 1.5x faster unpaired at 16 to 1350 rows
    # on its recorded routing; Qwen3 and Qwen3.5 (hidden 2048 and 4096) are 1.1x to
    # 1.3x faster unpaired below 128 rows and 0.75x to 1.03x from 192 rows up.
    gemm1_config, gemm2_config = _gemm_configs(
        1 if hidden <= 256 or num_routed < 192 * num_experts else 2
    )
    activated = _gated_epilogue(gemm1_alpha, gemm1_clamp_limit)(
        hidden_states,
        w13.mT,
        out={"postact": hidden_states.new_empty(num_routed, w2.shape[2])},
        store_d=False,
        config=gemm1_config,
        tuned=False,
        cu_seqlens_m=cu_seqlens,
        A_idx=token_of_row,
        concat_layout=None if gate_up_interleaved else ("B",),
    )["postact"]
    expert_out = identity_epi(
        activated,
        w2.mT,
        out={"D": hidden_states.new_empty(num_routed, hidden)},
        config=gemm2_config,
        tuned=False,
        cu_seqlens_m=cu_seqlens,
    )["D"]

    out = torch.empty_like(hidden_states)
    shuffle_weighted_sum(expert_out, out, row_of_slot, topk_weights)
    return out
