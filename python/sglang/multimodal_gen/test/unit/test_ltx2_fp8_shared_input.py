# SPDX-License-Identifier: Apache-2.0
"""LTX-2 under online per-token FP8: projections of the same rows share one
quantization, with unchanged outputs."""

import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import sglang.multimodal_gen.runtime.models.dits.ltx_2 as ltx_2
from sglang.multimodal_gen.configs.models.dits.ltx_2 import LTX2ArchConfig, LTX2Config
from sglang.multimodal_gen.runtime.layers.attention import layer
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPABackend
from sglang.multimodal_gen.runtime.layers.linear import LinearBase
from sglang.multimodal_gen.runtime.layers.quantization import fp8
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.srt.layers.quantization import fp8_utils

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or not fp8_utils.cutlass_fp8_supported(),
        reason="CUDA FP8 channelwise GEMM required",
    ),
    pytest.mark.usefixtures("single_process_model_parallel"),
]


def _model(quant_config) -> ltx_2.LTX2VideoTransformer3DModel:
    torch.manual_seed(0)
    arch = LTX2ArchConfig(
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=16,
        out_channels=16,
        cross_attention_dim=64,
        caption_channels=64,
        audio_num_attention_heads=2,
        audio_attention_head_dim=16,
        audio_in_channels=16,
        audio_out_channels=16,
        audio_cross_attention_dim=32,
        apply_gated_attention=True,
        cross_attention_adaln=True,
    )
    model = ltx_2.LTX2VideoTransformer3DModel(
        LTX2Config(arch_config=arch), hf_config={}, quant_config=quant_config
    ).to("cuda", torch.bfloat16)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.05)
    for module in model.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
    return model


def _forward(model, counts=None):
    generator = torch.Generator().manual_seed(1)

    def bf16(*size):
        return torch.randn(size, generator=generator).to("cuda", torch.bfloat16)

    mask = torch.ones(1, 6, dtype=torch.int64, device="cuda")
    mask[:, 4:] = 0
    kwargs = dict(
        hidden_states=bf16(1, 32, 16),
        audio_hidden_states=bf16(1, 5, 16),
        encoder_hidden_states=bf16(1, 6, 64),
        audio_encoder_hidden_states=bf16(1, 6, 64),
        timestep=torch.tensor([500.0], device="cuda"),
        encoder_attention_mask=mask,
        audio_encoder_attention_mask=mask,
        num_frames=2,
        height=4,
        width=4,
        audio_num_frames=5,
        return_latents=False,
    )
    with ExitStack() as stack:
        for name, value in (
            ("get_attn_backend", SDPABackend),
            ("get_compute_dtype", torch.bfloat16),
            ("_resolve_sp_attention_mode", ("ulysses", False)),
            ("_maybe_install_backend_autotune", None),
        ):
            stack.enter_context(patch.object(layer, name, return_value=value))
        stack.enter_context(set_forward_context(0, None))
        quantize = fp8_utils.sglang_per_token_quant_fp8
        spies = [
            stack.enter_context(patch.object(module, name, wraps=target))
            for module, name, target in (
                (fp8_utils, "sglang_per_token_quant_fp8", quantize),
                (fp8, "sglang_per_token_quant_fp8", quantize),
            )
        ]
        with torch.no_grad():
            out = model(**kwargs)
    if counts is not None:
        counts.append(spies[0].call_count + spies[1].call_count)
    return out


def test_online_fp8_shares_input_quantization_bit_exactly():
    model = _model(Fp8Config())
    counts = []
    with patch.object(ltx_2, "fp8_rowwise_input", side_effect=lambda x, _: x):
        expected = _forward(model, counts)
    actual = _forward(model, counts)

    unfused_quants, quants = counts
    blocks = len(model.transformer_blocks)
    # Saved per stream of a block: 3 of the self-attention's 4 (q, k, v, gate),
    # 1 of 2 for q and gate of the text and of the cross-modal attention, and 1
    # of 2 for the cross-modal k and v.
    # Saved once per block: 1 of 2 for each stream's text k and v.
    assert unfused_quants - quants == blocks * (2 * (3 + 1 + 1 + 1) + 2)
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a, e)


def test_unquantized_model_keeps_its_bf16_inputs():
    counts = []
    _forward(_model(None), counts)
    assert counts == [0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
