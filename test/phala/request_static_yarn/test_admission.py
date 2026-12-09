"""Scheduler intake of request-static YaRN: selection on the expanded prompt
before output clipping, and request-local rejection; no inference."""

import functools
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.request_static_yarn import RequestStaticYarnConfig
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler import Scheduler, _MultimodalInputProcessingError
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def yarn_config():
    return RequestStaticYarnConfig.from_hf_config(
        SimpleNamespace(
            rope_parameters={
                "rope_type": "yarn",
                "factor": 4.0,
                "request_static_factors": [1, 2, 4],
                "original_max_position_embeddings": 262144,
                "mrope_section": [11, 11, 10],
            }
        )
    )


def make_req(output, factor=None):
    params = SamplingParams(
        temperature=0,
        max_new_tokens=output,
        custom_params={"yarn_factor": factor} if factor is not None else None,
    )
    params.normalize(None)
    return Req(
        "intake-fixture",
        "",
        array("q", range(23)),
        params,
        extra_key="caller-namespace",
    )


def make_scheduler(config=yarn_config()):
    scheduler = MagicMock()
    scheduler.enable_session_radix_cache = False
    scheduler.tree_cache.supports_media_prefix = False
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.validate_dllm_request.return_value = None
    scheduler._validate_bidir_prompt_cut.return_value = None
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler._try_apply_padded_mm_input_ids.return_value = False
    scheduler._lacks_decode_peer.return_value = False
    scheduler.uocr_runtime = None
    scheduler._uses_pp_linker_boundary.return_value = False
    scheduler.dllm_config = None
    scheduler.max_req_input_len = 999999
    scheduler.model_config.context_len = 1000000
    scheduler.request_static_yarn_config = config
    for name in ("_handle_generate_request", "_reject_bad_request"):
        setattr(scheduler, name, functools.partial(getattr(Scheduler, name), scheduler))
    return scheduler


def handle(scheduler, req, *, mm=False, validate_error=None, **kwargs):
    recv = MagicMock(
        session_params=None,
        session_id=None,
        input_embeds=None,
        bootstrap_port=1,
        pp_prefetch_ticketed=False,
        return_logprob=False,
        logprob_start_len=-1,
        token_ids_logprob_rows=None,
        return_routed_experts=False,
        mm_inputs=object() if mm else None,
        lora_name="adapter",
    )
    req.return_sampling_mask = False
    scheduler._create_generation_req.return_value = req
    if mm:
        # 23 text IDs expand to 95 multimodal IDs.
        image_inputs = MagicMock(
            mrope_positions=torch.arange(95, dtype=torch.int64).expand(3, -1),
            has_causal_image_positions=False,
        )
        scheduler._get_multimodal_inputs.return_value = image_inputs
        req.extend_image_inputs = MagicMock(
            side_effect=lambda inputs, **_: setattr(req, "multimodal_inputs", inputs)
        )
    with (
        patch(
            "sglang.srt.managers.scheduler.BeamCoordinator.request_beam_width",
            return_value=1,
        ),
        patch(
            "sglang.srt.managers.scheduler.duplicate_pad_mm_input_ids",
            return_value=array("q", range(95)),
        ),
        patch("sglang.srt.managers.scheduler.SessionController"),
        patch("sglang.srt.managers.scheduler.get_serving") as get_serving,
        patch("sglang.srt.managers.scheduler.get_exec") as get_exec,
        patch("sglang.srt.managers.scheduler.get_device") as get_device,
        patch("sglang.srt.managers.scheduler.get_disagg") as get_disagg,
        patch("sglang.srt.managers.scheduler.get_parallel"),
        patch("sglang.srt.managers.req.get_spec") as get_spec,
        patch(
            "sglang.srt.managers.req.get_parallel",
            return_value=SimpleNamespace(tp_rank=1),
        ),
        patch(
            "sglang.srt.managers.scheduler.validate_input_length",
            return_value=validate_error,
        ) as validate,
    ):
        get_serving.return_value.allow_auto_truncate = True
        get_exec.return_value.kernel.sampling_backend = "flashinfer"
        get_device.return_value.mlx_enable_sampling = False
        get_disagg.return_value.language_only = False
        get_spec.return_value.speculative_algorithm = None
        Scheduler.handle_generate_request(scheduler, recv, **kwargs)
    return validate


def assert_rejected(scheduler, req, message):
    scheduler.request_retirer.retire_unadmitted.assert_called_once_with(req)
    scheduler._add_request_to_queue.assert_not_called()
    scheduler.init_req_max_new_tokens.assert_not_called()
    assert req.rope_profile is None
    assert req.extra_key == "caller-namespace"
    assert isinstance(req.finished_reason, FINISH_ABORT)
    assert req.finished_reason.status_code == HTTPStatus.BAD_REQUEST
    assert message in req.finished_reason.message


@pytest.mark.parametrize(
    "output,factor,message",
    [
        (1000000, None, "server context length"),
        (524266, 2, "selected YaRN profile capacity"),
        (1, 3, "configured factor"),
    ],
)
def test_policy_rejections_are_request_local(output, factor, message):
    scheduler, req = make_scheduler(), make_req(output, factor)
    handle(scheduler, req)
    assert_rejected(scheduler, req, message)


def test_explicit_factor_on_disabled_feature_is_rejected():
    scheduler, req = make_scheduler(None), make_req(1, 1)
    handle(scheduler, req)
    assert_rejected(scheduler, req, "requires request-static YaRN")


def test_mm_expansion_undercoverage_is_request_local():
    # 95 expanded IDs + 262050 output = 262145 > the factor-1 table.
    scheduler, req = make_scheduler(), make_req(262050, 1)
    handle(scheduler, req, mm=True)
    assert_rejected(scheduler, req, "selected YaRN profile capacity")


def test_auto_selection_uses_expanded_prompt_before_clipping():
    scheduler, req = make_scheduler(), make_req(262050)
    validate = handle(scheduler, req, mm=True)
    assert req.rope_profile.factor == 1
    assert req.rope_profile.budget == 262144
    assert req.sampling_params.max_new_tokens == 262049
    assert req.extra_key != "caller-namespace"
    scheduler.init_req_max_new_tokens.assert_called_once_with(req)
    scheduler._finish_generate_request.assert_called_once_with(req)
    # The LoRA event name is recorded again under the namespaced key.
    assert scheduler._record_kv_event_lora_name.call_args_list[-1].args == (
        req,
        "adapter",
    )
    scheduler.request_retirer.retire_unadmitted.assert_not_called()
    # The feature turns scheduler-side prompt truncation off.
    assert validate.call_args.args[2] is False


def test_feature_disabled_keeps_auto_truncate():
    scheduler, req = make_scheduler(None), make_req(1)
    validate = handle(scheduler, req)
    assert req.rope_profile is None
    assert req.extra_key == "caller-namespace"
    assert validate.call_args.args[2] is True


def queue_case(config=yarn_config()):
    scheduler = make_scheduler(config)
    req = make_req(1)
    req.to_finish = FINISH_ABORT("intake abort")
    return scheduler, req


def test_unprofiled_intake_abort_is_retired_not_queued():
    scheduler, req = queue_case()
    Scheduler._add_request_to_queue(scheduler, req)
    scheduler.request_retirer.retire_unadmitted.assert_called_once_with(req)
    scheduler._set_or_validate_priority.assert_not_called()


@pytest.mark.parametrize("state", ["disabled", "retracted", "holds-kv"])
def test_other_aborts_keep_the_queue_path(state):
    scheduler, req = queue_case(None if state == "disabled" else yarn_config())
    if state == "retracted":
        req.is_retracted = True
    elif state == "holds-kv":
        req.kv.req_pool_idx = 0
    scheduler._set_or_validate_priority.return_value = False
    Scheduler._add_request_to_queue(scheduler, req)
    scheduler.request_retirer.retire_unadmitted.assert_not_called()
    scheduler._set_or_validate_priority.assert_called_once_with(req)


def test_legal_request_after_rejection_keeps_normal_path():
    scheduler = make_scheduler()
    rejected = make_req(262050, 1)
    handle(scheduler, rejected, mm=True)
    assert_rejected(scheduler, rejected, "selected YaRN profile capacity")
    legal = make_req(1, 2)
    handle(scheduler, legal)
    assert legal.rope_profile.factor == 2
    assert legal.rope_profile.budget == 24
    assert not legal.finished()
    scheduler._finish_generate_request.assert_called_once_with(legal)
    scheduler.request_retirer.retire_unadmitted.assert_called_once_with(rejected)


@pytest.mark.parametrize("failure", ["expanded-length", "processing", "fanout"])
def test_pre_admission_mm_abort_never_enters_prefill(failure):
    scheduler, req = make_scheduler(), make_req(1, 1)
    scheduler._add_request_to_queue = functools.partial(
        Scheduler._add_request_to_queue, scheduler
    )
    if failure == "expanded-length":
        handle(scheduler, req, mm=True, validate_error="Multimodal prompt is too long")
        message = "Multimodal prompt is too long"
    elif failure == "processing":
        scheduler._get_multimodal_inputs.side_effect = _MultimodalInputProcessingError(
            "fixture MM processing failure"
        )
        handle(scheduler, req, mm=True)
        message = "fixture MM processing failure"
    else:
        handle(scheduler, req, mm_input_error="fixture MM fanout failure")
        message = "fixture MM fanout failure"
    scheduler.request_retirer.retire_unadmitted.assert_called_once_with(req)
    scheduler._set_or_validate_priority.assert_not_called()
    scheduler._finish_generate_request.assert_not_called()
    assert isinstance(req.to_finish, FINISH_ABORT)
    assert message in req.to_finish.message
