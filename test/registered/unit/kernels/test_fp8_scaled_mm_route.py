# SPDX-License-Identifier: Apache-2.0
"""Which row/column-scaled FP8 GEMM shapes leave the AOT kernel on SM90."""

import sys

import pytest
import torch

from sglang.kernels.ops.gemm import _prefer_torch_rowwise_fp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize(
    "m,k,n,expected",
    [
        pytest.param(3570, 4096, 16384, True, id="ltx2_ffn_up_49_frames"),
        pytest.param(8160, 4096, 16384, True, id="ltx2_ffn_up_121_frames"),
        pytest.param(2176, 4096, 16384, True, id="ltx2_ffn_up_lower_bound"),
        pytest.param(2048, 4096, 16384, False, id="ltx2_ffn_up_at_parity"),
        pytest.param(3570, 16384, 4096, False, id="ltx2_ffn_down"),
        pytest.param(3570, 4096, 4096, False, id="ltx2_attention"),
        pytest.param(51, 2048, 8192, False, id="ltx2_audio_ffn_up"),
        pytest.param(3570, 4096, 14336, False, id="llama3_8b_up"),
        pytest.param(8192, 4096, 14336, True, id="existing_wide_output"),
    ],
)
def test_sm90_nvjet_shapes(m, k, n, expected):
    a = torch.empty((m, k), dtype=torch.float8_e4m3fn, device="cuda")
    b = torch.empty((n, k), dtype=torch.float8_e4m3fn, device="cuda").t()
    a_scale = torch.empty((m, 1), device="cuda")
    b_scale = torch.empty((1, n), device="cuda")
    assert _prefer_torch_rowwise_fp8(a, b, a_scale, b_scale, torch.bfloat16, None) is (
        expected
    )
    bias = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    assert not _prefer_torch_rowwise_fp8(a, b, a_scale, b_scale, torch.bfloat16, bias)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
