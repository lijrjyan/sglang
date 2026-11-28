"""QuACK BF16 routed experts against an FP32 per-expert reference."""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

HIDDEN, INTER, TOPK, ALPHA, LIMIT = 256, 1280, 6, 1.702, 7.0
# The output passes three BF16 roundings (activation, expert output, result),
# each at most 2**-8 relative; twice that bounds their RMS sum.
REL_TOL = 2 * 2**-8


def _weights(num_experts, generator, hidden=HIDDEN):
    w13 = torch.randn(
        num_experts, 2 * INTER, hidden, device="cuda", generator=generator
    )
    w2 = torch.randn(num_experts, hidden, INTER, device="cuda", generator=generator)
    return (w13 * hidden**-0.5).bfloat16(), (w2 * INTER**-0.5).bfloat16()


def _inputs(ids, generator, hidden=HIDDEN):
    # Scaled so a good share of the pre-activations crosses the +-7 clamp.
    x = 4 * torch.randn(ids.shape[0], hidden, device="cuda", generator=generator)
    weights = torch.rand(ids.shape, device="cuda", generator=generator)
    return x.bfloat16(), weights


def _distinct_ids(num_rows, num_experts, generator, *, skew=0.0):
    """Top-k distinct ids per row; ``skew`` > 0 concentrates rows on low ids."""
    scores = torch.rand(num_rows, num_experts, device="cuda", generator=generator)
    scores = scores - skew * torch.arange(num_experts, device="cuda") / num_experts
    return scores.topk(TOPK, dim=1).indices.int()


def _reference(x, w13, w2, ids, weights):
    out = torch.zeros(x.shape[0], x.shape[1], device="cuda")
    flat = ids.view(-1).long()
    for expert in flat.unique().tolist():
        slot = (flat == expert).nonzero()[:, 0]
        row = slot // TOPK
        h = x[row].float() @ w13[expert].float().T
        gate, up = h[:, 0::2].clamp(max=LIMIT), h[:, 1::2].clamp(-LIMIT, LIMIT)
        a = gate * torch.sigmoid(ALPHA * gate) * (up + 1)
        y = a @ w2[expert].float().T
        out.index_add_(0, row, y * weights.view(-1)[slot, None])
    return out


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
    "QuACK varlen grouped GEMM path is SM90 only",
)
class TestFusedExpertsQuack(CustomTestCase):
    def _check(self, ids, num_experts, *, seed=0, hidden=HIDDEN):
        from sglang.kernels.ops.moe.fused_experts_quack import fused_experts_quack

        generator = torch.Generator(device="cuda").manual_seed(seed)
        w13, w2 = _weights(num_experts, generator, hidden)
        x, weights = _inputs(ids, generator, hidden)
        got = fused_experts_quack(x, w13, w2, ids, weights, ALPHA, LIMIT)
        want = _reference(x, w13, w2, ids, weights)
        rel = ((got.float() - want).norm() / want.norm()).item()
        self.assertLess(rel, REL_TOL)
        self.assertTrue(
            torch.equal(
                got, fused_experts_quack(x, w13, w2, ids, weights, ALPHA, LIMIT)
            )
        )
        return got

    def test_uniform_routing_for_each_ep_degree(self):
        # MAGI-2 ranks hold 256 experts per head: 12, 6 and 3 heads at ep 1, 2, 4.
        for num_experts in (3072, 1536, 768):
            with self.subTest(num_experts=num_experts):
                generator = torch.Generator(device="cuda").manual_seed(1)
                self._check(_distinct_ids(4096, num_experts, generator), num_experts)

    def test_skewed_routing_leaves_experts_empty(self):
        generator = torch.Generator(device="cuda").manual_seed(2)
        ids = _distinct_ids(4096, 768, generator, skew=4.0)
        counts = torch.bincount(ids.view(-1).long(), minlength=768)
        self.assertGreater(int((counts == 0).sum()), 0)
        self._check(ids, 768)

    def test_one_expert_takes_every_row(self):
        generator = torch.Generator(device="cuda").manual_seed(3)
        ids = _distinct_ids(16384, 767, generator) + 1
        ids[:, 0] = 0
        self._check(ids, 768)

    def test_few_rows(self):
        for num_rows in (1, 3, 17):
            with self.subTest(num_rows=num_rows):
                generator = torch.Generator(device="cuda").manual_seed(num_rows)
                self._check(_distinct_ids(num_rows, 768, generator), 768)

    def test_gemm1_cta_pair_by_hidden_and_rows_per_expert(self):
        # HIDDEN 256 (MAGI-2) never pairs; at hidden 2048 the pair starts at 192 rows.
        from sglang.kernels.ops.moe import fused_experts_quack as module

        for hidden, rows_per_expert, cluster_m in (
            (HIDDEN, 191, 1),
            (HIDDEN, 192, 1),
            (2048, 191, 1),
            (2048, 192, 2),
        ):
            with self.subTest(hidden=hidden, rows_per_expert=rows_per_expert):
                generator = torch.Generator(device="cuda").manual_seed(rows_per_expert)
                num_experts = 768 if hidden == HIDDEN else 64
                ids = _distinct_ids(
                    rows_per_expert * num_experts // TOPK, num_experts, generator
                )
                with patch.object(
                    module, "_gemm_configs", wraps=module._gemm_configs
                ) as spy:
                    self._check(ids, num_experts, hidden=hidden)
                spy.assert_called_with(cluster_m)

    def test_concat_layout_matches_interleaved_bitwise(self):
        # GEMM1 reads [gate; up] halves through a strided view, so the result must
        # equal the interleaved copy bit for bit, also when inter is not a tile multiple.
        from sglang.kernels.ops.moe.fused_experts_quack import fused_experts_quack

        for inter, alpha, limit in (
            (200, None, None),
            (384, None, None),
            (200, ALPHA, LIMIT),
        ):
            with self.subTest(inter=inter, alpha=alpha):
                generator = torch.Generator(device="cuda").manual_seed(inter)
                concat = torch.randn(
                    64, 2 * inter, HIDDEN, device="cuda", generator=generator
                )
                concat = (concat * HIDDEN**-0.5).bfloat16()
                interleaved = (
                    concat.view(64, 2, inter, HIDDEN)
                    .transpose(1, 2)
                    .reshape(64, 2 * inter, HIDDEN)
                    .contiguous()
                )
                w2 = torch.randn(64, HIDDEN, inter, device="cuda", generator=generator)
                w2 = (w2 * inter**-0.5).bfloat16()
                ids = _distinct_ids(1024, 64, generator)
                x, weights = _inputs(ids, generator)
                got = fused_experts_quack(
                    x, concat, w2, ids, weights, alpha, limit, gate_up_interleaved=False
                )
                want = fused_experts_quack(
                    x, interleaved, w2, ids, weights, alpha, limit
                )
                self.assertTrue(torch.equal(got, want))

    def test_cuda_graph_replay_matches_eager(self):
        from sglang.kernels.ops.moe.fused_experts_quack import fused_experts_quack

        generator = torch.Generator(device="cuda").manual_seed(4)
        ids = _distinct_ids(2048, 768, generator)
        w13, w2 = _weights(768, generator)
        x, weights = _inputs(ids, generator)
        eager = fused_experts_quack(x, w13, w2, ids, weights, ALPHA, LIMIT)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = fused_experts_quack(x, w13, w2, ids, weights, ALPHA, LIMIT)
        graph.replay()
        self.assertTrue(torch.equal(captured, eager))

        # Same buffers, new routing: the replay must follow the new contents.
        ids.copy_(_distinct_ids(2048, 768, generator))
        graph.replay()
        self.assertTrue(
            torch.equal(
                captured, fused_experts_quack(x, w13, w2, ids, weights, ALPHA, LIMIT)
            )
        )


if __name__ == "__main__":
    unittest.main()
