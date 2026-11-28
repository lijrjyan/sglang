"""When the unquantized MoE method adds the QuACK prefill runner, which calls it
takes, and its output against the Triton runner it stands in for."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.quack import MIN_ROWS_PER_EXPERT
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import unquant
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

NUM_EXPERTS, HIDDEN, INTER, TOP_K = 16, 512, 384, 4
# The output passes three BF16 roundings (activation, expert output, result),
# each at most 2**-8 relative; twice that bounds their RMS sum.
REL_TOL = 2 * 2**-8
SWIGLU_OAI = dict(gemm1_alpha=1.702, gemm1_clamp_limit=7.0)


class _FakeMoELayer(torch.nn.Module):
    """The surface of ``FusedMoE`` the unquantized method reads."""

    def __init__(self, config: MoeRunnerConfig, *, dtype, with_bias):
        super().__init__()
        self.moe_runner_config = config
        self.num_local_experts = config.num_local_experts
        self.method = UnquantizedFusedMoEMethod()
        self.method.create_weights(
            self,
            num_experts=config.num_local_experts,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTER,
            params_dtype=dtype,
            with_bias=with_bias,
        )


def _build(*, sm90=True, dtype=torch.bfloat16, with_bias=False, **config_overrides):
    config = MoeRunnerConfig(
        num_experts=NUM_EXPERTS,
        num_local_experts=NUM_EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        top_k=TOP_K,
        params_dtype=dtype,
        inplace=False,
    )
    for name, value in config_overrides.items():
        setattr(config, name, value)
    layer = _FakeMoELayer(config, dtype=dtype, with_bias=with_bias)
    with patch.object(
        unquant, "get_platform", return_value=SimpleNamespace(is_sm90=sm90)
    ):
        layer.method.create_moe_runner(layer, config)
    return layer


class _MoeFlags(CustomTestCase):
    def setUp(self):
        moe = get_flags().moe
        saved = (moe.runner_backend, moe.a2a_backend)

        def restore():
            moe.runner_backend, moe.a2a_backend = saved

        self.addCleanup(restore)
        self.enterContext(
            get_context().override_server_args(enable_deterministic_inference=False)
        )
        moe.runner_backend, moe.a2a_backend = MoeRunnerBackend.AUTO, MoeA2ABackend.NONE


class TestQuackRunnerSelection(_MoeFlags):
    def test_eligible_layer_adds_quack_beside_triton(self):
        for overrides in ({}, SWIGLU_OAI):
            with self.subTest(**overrides):
                layer = _build(**overrides)
                self.assertTrue(layer.method._quack_runner.runner_backend.is_quack())
                # The layer keeps reporting Triton, so its load-time and decode paths stay.
                self.assertTrue(layer.method.get_moe_runner_backend(layer).is_triton())

    def test_ineligible_layer_keeps_triton_only(self):
        cases = {
            "not_sm90": dict(sm90=False),
            "fp16": dict(dtype=torch.float16),
            "bias": dict(with_bias=True),
            "expert_parallel": dict(num_experts=2 * NUM_EXPERTS),
            "gelu": dict(activation="gelu"),
            "not_gated": dict(is_gated=False),
            "limit_without_alpha": dict(gemm1_clamp_limit=7.0),
            "swiglu_limit": dict(swiglu_limit=10.0),
            "router_weight_on_input": dict(apply_router_weight_on_input=True),
            "no_combine": dict(no_combine=True),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                self.assertIsNone(_build(**kwargs).method._quack_runner)

    def test_deterministic_inference_keeps_triton_only(self):
        with get_exec().deterministic.override(enable_deterministic_inference=True):
            self.assertIsNone(_build().method._quack_runner)

    def test_explicit_backend_or_a2a_keeps_triton_only(self):
        moe = get_flags().moe
        for flag, value in (
            ("runner_backend", MoeRunnerBackend.TRITON),
            ("a2a_backend", MoeA2ABackend.DEEPEP),
        ):
            with self.subTest(flag):
                setattr(moe, flag, value)
                self.assertIsNone(_build().method._quack_runner)
                moe.runner_backend, moe.a2a_backend = (
                    MoeRunnerBackend.AUTO,
                    MoeA2ABackend.NONE,
                )


def _interleave(w13):
    num_experts, two_inter, hidden = w13.shape
    return (
        w13.view(num_experts, 2, two_inter // 2, hidden)
        .transpose(1, 2)
        .reshape(num_experts, two_inter, hidden)
    )


def _reference(x, w13, w2, ids, weights, config):
    """FP32 per-expert MoE over concatenated ``[gate; up]`` rows."""
    out = torch.zeros(x.shape[0], HIDDEN, device="cuda")
    flat = ids.view(-1).long()
    for expert in flat.unique().tolist():
        slot = (flat == expert).nonzero()[:, 0]
        row = slot // ids.shape[1]
        gate, up = (x[row].float() @ w13[expert].float().T).chunk(2, dim=-1)
        if config.gemm1_alpha is None:
            act = torch.nn.functional.silu(gate) * up
        else:
            limit = config.gemm1_clamp_limit
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
            act = gate * torch.sigmoid(config.gemm1_alpha * gate) * (up + 1)
        out.index_add_(
            0, row, (act @ w2[expert].float().T) * weights.view(-1)[slot, None]
        )
    return out * (config.routed_scaling_factor or 1.0)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
    "QuACK varlen grouped GEMM path is SM90 only",
)
class TestQuackRunnerForward(_MoeFlags):
    def setUp(self):
        super().setUp()
        # The Triton runner allocates under the TP group.
        self.enterContext(get_parallel().override(tp_group=None))

    def _layer(self, generator, *, interleaved=False, **overrides):
        layer = _build(**overrides).cuda()
        w13 = torch.randn(
            NUM_EXPERTS, 2 * INTER, HIDDEN, device="cuda", generator=generator
        )
        w2 = torch.randn(NUM_EXPERTS, HIDDEN, INTER, device="cuda", generator=generator)
        layer.w13_concat = (w13 * HIDDEN**-0.5).bfloat16()
        layer.w2_weight.data.copy_(w2 * INTER**-0.5)
        layer.w13_weight.data.copy_(
            _interleave(layer.w13_concat) if interleaved else layer.w13_concat
        )
        if interleaved and layer.moe_runner_config.gemm1_alpha is None:
            # The layout SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED leaves after loading.
            layer.method.w13_swiglu_interleaved = True
        return layer

    def _dispatch(self, num_tokens, generator, *, skew=0.0):
        scores = torch.rand(num_tokens, NUM_EXPERTS, device="cuda", generator=generator)
        scores -= skew * torch.arange(NUM_EXPERTS, device="cuda") / NUM_EXPERTS
        ids = scores.topk(TOP_K, dim=1).indices.int()
        weights = torch.rand(ids.shape, device="cuda", generator=generator)
        # Scaled so a good share of the swiglu_oai pre-activations crosses its clamp.
        x = 4 * torch.randn(num_tokens, HIDDEN, device="cuda", generator=generator)
        return StandardDispatchOutput(
            hidden_states=x.bfloat16(),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=weights, topk_ids=ids, router_logits=torch.empty(0)
            ),
        )

    def _forward(self, layer, dispatch):
        quack = layer.method._quack_runner
        with patch.object(quack, "run", wraps=quack.run) as spy:
            out = layer.method.forward_cuda(layer, dispatch).hidden_states
        return out, spy.called

    def test_quack_takes_calls_from_min_rows_per_expert(self):
        layer = self._layer(torch.Generator(device="cuda").manual_seed(0))
        threshold = MIN_ROWS_PER_EXPERT * NUM_EXPERTS // TOP_K
        for num_tokens, takes_quack in ((threshold - 1, False), (threshold, True)):
            with self.subTest(num_tokens=num_tokens):
                generator = torch.Generator(device="cuda").manual_seed(num_tokens)
                dispatch = self._dispatch(num_tokens, generator)
                self.assertEqual(self._forward(layer, dispatch)[1], takes_quack)

    def test_matches_triton_runner(self):
        num_tokens = MIN_ROWS_PER_EXPERT * NUM_EXPERTS // TOP_K
        cases = {
            "silu_concat": {},
            "silu_interleaved": dict(interleaved=True),
            "swiglu_oai_concat": dict(**SWIGLU_OAI, gate_up_interleaved=False),
            "swiglu_oai_interleaved": dict(interleaved=True, **SWIGLU_OAI),
            "routed_scaling": dict(routed_scaling_factor=2.5),
            "empty_experts": dict(skew=8.0),
        }
        for seed, (name, kwargs) in enumerate(cases.items()):
            with self.subTest(name):
                generator = torch.Generator(device="cuda").manual_seed(seed)
                skew = kwargs.pop("skew", 0.0)
                layer = self._layer(generator, **kwargs)
                dispatch = self._dispatch(num_tokens, generator, skew=skew)
                if skew:
                    counts = torch.bincount(
                        dispatch.topk_output.topk_ids.view(-1).long(),
                        minlength=NUM_EXPERTS,
                    )
                    self.assertGreater(int((counts == 0).sum()), 0)

                got, took_quack = self._forward(layer, dispatch)
                self.assertTrue(took_quack)
                quack, layer.method._quack_runner = layer.method._quack_runner, None
                triton = layer.method.forward_cuda(layer, dispatch).hidden_states
                layer.method._quack_runner = quack

                want = _reference(
                    dispatch.hidden_states,
                    layer.w13_concat,
                    layer.w2_weight,
                    dispatch.topk_output.topk_ids,
                    dispatch.topk_output.topk_weights,
                    layer.moe_runner_config,
                )
                for out in (got, triton):
                    rel = (out.float() - want).norm() / want.norm()
                    self.assertLess(rel.item(), REL_TOL)


if __name__ == "__main__":
    unittest.main()
