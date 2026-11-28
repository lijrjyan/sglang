# SPDX-License-Identifier: Apache-2.0
"""Online per-token FP8 linears reading an activation their producer quantized."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.quantization.fp8_utils import cutlass_fp8_supported

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not cutlass_fp8_supported(),
    reason="CUDA FP8 channelwise GEMM required",
)


def _linear(in_features: int, out_features: int, quant_config, cls=None, **kwargs):
    from sglang.multimodal_gen.runtime.layers.linear import ColumnParallelLinear

    layer = (cls or ColumnParallelLinear)(
        in_features,
        out_features,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        **kwargs,
    ).to("cuda")
    with torch.no_grad():
        layer.weight.copy_(0.05 * torch.randn(out_features, in_features))
        layer.bias.copy_(torch.randn(out_features))
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def _fp8_config():
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config

    return Fp8Config()


@pytest.mark.parametrize("shape", [(33, 512), (2, 40, 512)])
def test_rowwise_fp8_input_matches_bf16_input(shape, single_process_model_parallel):
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
        accepts_fp8_rowwise_input,
    )

    layer = _linear(shape[-1], 768, _fp8_config())
    assert accepts_fp8_rowwise_input(layer)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    q, scales = sglang_per_token_quant_fp8(x.reshape(-1, shape[-1]))

    expected, _ = layer(x)
    actual, _ = layer((q.view(shape), scales))

    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_shared_input_is_quantized_once(single_process_model_parallel):
    from sglang.multimodal_gen.runtime.layers.quantization import fp8

    layers = (_linear(512, 768, _fp8_config()), _linear(512, 64, _fp8_config()))
    # a permuted view, as backbones hand over
    x = torch.randn(40, 2, 512, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    expected = [layer(x)[0] for layer in layers]

    with patch.object(
        fp8, "sglang_per_token_quant_fp8", wraps=sglang_per_token_quant_fp8
    ) as quantize:
        shared = fp8.fp8_rowwise_input(x, layers)
        actual = [layer(shared)[0] for layer in layers]

    assert isinstance(shared, tuple) and quantize.call_count == 1
    for a, e in zip(actual, expected):
        assert torch.equal(a, e)


def test_input_stays_bf16_for_other_readers(single_process_model_parallel):
    from sglang.multimodal_gen.runtime.layers.linear import RowParallelLinear
    from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
        accepts_fp8_rowwise_input,
        fp8_rowwise_input,
    )
    from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config

    fp8_layer = _linear(512, 768, _fp8_config())
    x = torch.randn(40, 512, device="cuda", dtype=torch.bfloat16)

    unquantized = _linear(512, 768, None)
    assert not accepts_fp8_rowwise_input(unquantized)
    assert fp8_rowwise_input(x, (fp8_layer, unquantized)) is x
    assert fp8_rowwise_input(x, (fp8_layer, torch.nn.Linear(512, 8))) is x
    assert fp8_rowwise_input(x.float(), (fp8_layer,)).dtype == torch.float32

    # splits its input per rank before quantizing it
    splitting = _linear(
        512, 768, _fp8_config(), RowParallelLinear, input_is_parallel=False
    )
    assert not accepts_fp8_rowwise_input(splitting)

    # block-scaled on Blackwell, the per-token path before it
    mxfp8 = _linear(512, 768, MXFP8Config())
    assert accepts_fp8_rowwise_input(mxfp8) is not mxfp8.mxfp8
    if not mxfp8.mxfp8:
        shared = fp8_rowwise_input(x, (mxfp8,))
        assert torch.equal(mxfp8(shared)[0], mxfp8(x)[0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
