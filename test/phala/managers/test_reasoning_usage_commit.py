"""Reported reasoning usage never counts tokens a step discards at a stop or the
length cap (the fork's 3c22413ca1 / bf320a4ccc; upstream #47116 clamps it in
the output streamer). Drives the real Req and the real stream accumulator."""

import unittest
from array import array

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.managers.io_struct import RequestOutputStats  # noqa: E402
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.scheduler_components.output_streamer import (  # noqa: E402
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

EOS, END_A, END_B = 2, 90, 91
_STATS = RequestOutputStats(
    prompt_tokens=0,
    cached_tokens=0,
    cached_tokens_details=None,
    retraction_count=0,
    image_tokens=0,
    audio_tokens=0,
    video_tokens=0,
    time_stats=None,
)


class _Tokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "a" * len(ids)

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))


def make(max_new_tokens=512):
    sp = SamplingParams(max_new_tokens=max_new_tokens)
    sp.normalize(tokenizer=_Tokenizer())
    req = Req(
        rid="t",
        origin_input_text="",
        origin_input_ids=array("q", [0]),
        sampling_params=sp,
        eos_token_ids={EOS},
        vocab_size=1000,
        require_reasoning=True,
    )
    req.tokenizer = _Tokenizer()
    return req


def step(req, tokens):
    """The scheduler's order: count reasoning, then resolve the finish."""
    req.output_ids.extend(tokens)
    req.update_reasoning_tokens(tokens, [END_A, END_B])
    req.update_finish_state(len(tokens))


def reported(req):
    accumulator = _GenerationStreamAccumulator(
        return_logprob=False,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        default_stream_interval=1,
        default_force_stream_interval=1,
        build_request_stats=lambda req: _STATS,
        output_sink=OutputSink.DETOKENIZER,
        is_request_level_customized_info_key=lambda key: False,
        current_weight_version=None,
    )
    accumulator.accept(req=req)
    return accumulator.reasoning_tokens[0], len(req.output_ids_through_stop)


class TestReportedReasoningUsage(unittest.TestCase):
    def test_length_overshoot_is_not_reported(self):
        req = make()
        step(req, [10] * 510)
        step(req, [10] * 3)
        self.assertTrue(req.finished())
        self.assertEqual(reported(req), (512, 512))

    def test_tokens_after_eos_are_not_reported(self):
        req = make()
        step(req, [10] * 117)
        step(req, [10, EOS, 10])
        self.assertEqual(reported(req), (119, 119))

    def test_end_inside_kept_prefix_stays_counted(self):
        req = make(3)
        step(req, [10, END_A, END_B, 10])
        self.assertEqual(reported(req), (3, 3))


if __name__ == "__main__":
    unittest.main()
