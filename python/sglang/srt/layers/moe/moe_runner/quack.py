"""BF16 routed experts as QuACK varlen grouped GEMMs for large-M prefill on SM90.

The unquantized MoE method keeps Triton as its runner and adds this one beside it
for calls with enough rows per expert; see ``UnquantizedFusedMoEMethod``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )

# Measured on H100 against Triton with separately tuned up and down configs for four
# Qwen3 and Qwen3.5 MoE shapes: at 512 routed rows per expert on average QuACK is
# 1.03x to 1.13x on all of them, at 192 to 384 it ranges from 0.97x to 1.13x
# depending on the shape, and at 128 it is slower.
MIN_ROWS_PER_EXPERT = 512


@dataclass
class QuackMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    gate_up_interleaved: bool


@register_fused_func("none", "quack")
def fused_experts_none_to_quack(
    dispatch_output: StandardDispatchOutput,
    quant_info: QuackMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.kernels.ops.moe.fused_experts_quack import fused_experts_quack
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    topk_weights, topk_ids, _ = dispatch_output.topk_output
    if runner_config.routed_scaling_factor not in (None, 1.0):
        topk_weights = topk_weights * runner_config.routed_scaling_factor
    output = fused_experts_quack(
        dispatch_output.hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_ids,
        topk_weights,
        runner_config.gemm1_alpha,
        runner_config.gemm1_clamp_limit,
        quant_info.gate_up_interleaved,
    )
    return StandardCombineInput(hidden_states=output)
