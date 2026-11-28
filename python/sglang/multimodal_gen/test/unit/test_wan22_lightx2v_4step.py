# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    Wan2_2_I2V_A14B_Config,
    Wan2_2_T2V_A14B_Config,
)
from sglang.multimodal_gen.configs.sample.wan import (
    Wan2_2_I2V_A14B_SamplingParam,
    Wan2_2_T2V_A14B_SamplingParam,
    apply_wan22_lightx2v_4step_defaults,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)

VARIANT = SimpleNamespace(model_variant="LightX2V-4step")
CASES = [
    (Wan2_2_T2V_A14B_Config, Wan2_2_T2V_A14B_SamplingParam),
    (Wan2_2_I2V_A14B_Config, Wan2_2_I2V_A14B_SamplingParam),
]


@pytest.mark.parametrize("config_cls,sampling_cls", CASES)
def test_variant_runs_two_steps_on_each_expert_without_cfg(config_cls, sampling_cls):
    config = config_cls()
    config.validate_server_args(VARIANT)
    params = sampling_cls()
    apply_wan22_lightx2v_4step_defaults(params, VARIANT)

    assert params.num_inference_steps == 4
    assert (params.guidance_scale, params.guidance_scale_2) == (1.0, 1.0)
    assert not params.should_use_classifier_free_guidance()

    scheduler = FlowUniPCMultistepScheduler(shift=config.flow_shift)
    scheduler.set_timesteps(params.num_inference_steps)
    # LightX2V's denoising_step_list [1000, 750, 500, 250] under sample_shift 5.0
    assert scheduler.timesteps.tolist() == pytest.approx(
        [1000 * 5 * s / (1 + 4 * s) for s in (1.0, 0.75, 0.5, 0.25)], abs=1.0
    )
    boundary = config.boundary_ratio * scheduler.config.num_train_timesteps
    assert [bool(t >= boundary) for t in scheduler.timesteps] == [
        True,
        True,
        False,
        False,
    ]


@pytest.mark.parametrize("config_cls,sampling_cls", CASES)
def test_default_deployment_is_untouched(config_cls, sampling_cls):
    server_args = SimpleNamespace(model_variant=None)
    config = config_cls()
    config.validate_server_args(server_args)
    params = sampling_cls()
    apply_wan22_lightx2v_4step_defaults(params, server_args)

    assert config.flow_shift == config_cls().flow_shift
    assert params == sampling_cls()


def test_request_values_win_over_the_variant_defaults():
    params = Wan2_2_T2V_A14B_SamplingParam(num_inference_steps=8)
    params._explicit_fields = {"num_inference_steps"}
    apply_wan22_lightx2v_4step_defaults(params, VARIANT)

    assert params.num_inference_steps == 8
    assert params.guidance_scale == 1.0
