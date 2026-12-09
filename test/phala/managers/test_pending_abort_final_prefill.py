"""A pending abort discards the uncommitted final-prefill output (sgl-project/sglang#34153)."""

import unittest
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskStatus,
)
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.scheduler_test_utils import empty_request_lists, release_only_retirer


def _req(rid, ids, **kwargs):
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", ids),
        sampling_params=SamplingParams(max_new_tokens=8),
        **kwargs,
    )
    req.sampling_params.normalize(None)
    return req


def _make_processor(case) -> SchedulerBatchResultProcessor:
    override = get_context().override_server_args(
        enable_return_hidden_states=True, return_hidden_states_mode="last"
    )
    override.install()
    case.addCleanup(override.restore)
    metrics_reporter = Mock()
    metrics_reporter.num_generated_tokens = 0
    metrics_reporter.forward_ct_decode = 0
    tree_cache = SimpleNamespace(
        lease_checkpoint_state_slots=lambda reqs: nullcontext(), finish=Mock()
    )
    model_config = SimpleNamespace(
        token_id_vocab_size=1000, think_end_ids=None, self_opened_think_start_ids=None
    )
    return SchedulerBatchResultProcessor(
        is_generation=True,
        model_config=model_config,
        token_to_kv_pool_allocator=Mock(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=metrics_reporter,
        draft_worker=None,
        model_worker=Mock(),
        logprob_result_processor=SchedulerLogprobResultProcessor(
            model_config=model_config
        ),
        output_streamer=Mock(),
        beam_coordinator=Mock(),
        request_retirer=release_only_retirer(tree_cache=tree_cache),
        abort_request=lambda *args, **kwargs: None,
        still_in_batch=lambda req: True,
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
    )


class TestAbortedFinalPrefillResult(CustomTestCase):
    def test_discard_drops_metadata_but_keeps_the_next_rows_packed_offsets(self):
        """Dropping an aborted prefill must neither attach its metadata nor shift
        the next live row's hidden states or input logprobs."""
        for sampling_status in (None, SamplingMaskStatus.OVERFLOW):
            with self.subTest(sampling_status=sampling_status):
                aborted, live = [
                    _req(rid, ids, return_logprob=True, return_hidden_states="last")
                    for rid, ids in (("aborted", [1, 2]), ("live", [3, 4, 5]))
                ]
                for req in (aborted, live):
                    req.logprob_start_len = 0
                reason = FINISH_ABORT("Running request timeout", 503)
                aborted.request_finish(reason)
                aborted.request_discard(reason)
                aborted.kv.req_pool_idx = 0
                aborted.return_sampling_mask = sampling_status is not None
                aborted.grammar = Mock()
                batch = ScheduleBatch(
                    reqs=[aborted, live],
                    return_logprob=True,
                    return_hidden_states=True,
                    return_hidden_states_mode=CaptureHiddenMode.LAST,
                )
                result = GenerationBatchResult(
                    logits_output=LogitsProcessorOutput(
                        next_token_logits=None,
                        hidden_states=torch.tensor([[10.0], [20.0]]),
                        customized_info={"tag": ["abort-meta", "live-meta"]},
                        next_token_logprobs=torch.tensor([-0.5, -0.25]),
                        input_token_logprobs=torch.tensor(
                            [-1.0, -2.0, -10.0, -11.0, -12.0]
                        ),
                        next_token_sampling_mask_status=[sampling_status, None],
                    ),
                    next_token_ids=torch.tensor([101, 202]),
                    extend_input_len_per_req=[2, 3],
                    extend_logprob_start_len_per_req=[0, 0],
                )
                processor = _make_processor(self)
                cache = processor.tree_cache

                def assert_clean_before_stream(*_):
                    self.assertFalse(aborted.output_ids)
                    self.assertFalse(aborted.hidden_states)
                    self.assertIsNone(aborted.customized_info)

                processor.output_streamer.stream_output.side_effect = (
                    assert_clean_before_stream
                )
                with (
                    patch(
                        "sglang.srt.managers.scheduler_components."
                        "request_retirer.release_kv_cache"
                    ) as release,
                    patch(
                        "sglang.srt.managers.scheduler_components."
                        "batch_result_processor.checkpoint_kv_cache"
                    ),
                ):
                    processor.process_batch_result_prefill(batch, result)

                self.assertIs(aborted.finished_reason, reason)
                self.assertFalse(aborted.output_ids)
                self.assertFalse(aborted.hidden_states)
                self.assertIsNone(aborted.customized_info)
                self.assertIsNone(aborted.logprob.input_token_logprobs_val)
                self.assertEqual(aborted.logprob.output_token_logprobs_val, [])
                aborted.grammar.accept_token.assert_not_called()
                release.assert_called_once_with(aborted, cache, checkpoint=False)
                self.assertEqual(list(live.output_ids), [202])
                self.assertEqual(live.hidden_states, [[20.0]])
                self.assertEqual(live.customized_info, {"tag": ["live-meta"]})
                self.assertEqual(
                    live.logprob.input_token_logprobs_val, [None, -10.0, -11.0]
                )
                self.assertEqual(live.logprob.output_token_logprobs_val, [-0.25])
                self.assertEqual(live.logprob.output_token_logprobs_idx, [202])

    def test_grammar_barrier_skips_discarded_and_middle_chunk_rows(self):
        """The sampling barrier must not advance the FSM over a discarded token."""
        discarded, live, middle = [_req(rid, [1, 2, 3]) for rid in "abc"]
        for req in (discarded, live, middle):
            req.grammar = Mock(**{"is_terminated.return_value": False})
        discarded.request_discard(FINISH_ABORT())
        batch = ScheduleBatch(
            reqs=[discarded, live, middle], forward_mode=ForwardMode.EXTEND
        )
        batch.chunked_req = middle
        result = GenerationBatchResult(next_token_ids=torch.tensor([101, 202, 303]))

        _make_processor(self).resolve_output_ids(result, batch)

        discarded.grammar.accept_token.assert_not_called()
        live.grammar.accept_token.assert_called_once_with(202)
        middle.grammar.accept_token.assert_not_called()


class TestPendingPrefillAbortGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(model_path="dummy")
        override.install()
        self.addCleanup(override.restore)
        mode = patch.object(
            Scheduler,
            "disaggregation_mode",
            new_callable=PropertyMock,
            return_value=DisaggregationMode.NULL,
        )
        self.disaggregation_mode = mode.start()
        self.addCleanup(mode.stop)
        self.scheduler = Scheduler.__new__(Scheduler)
        empty_request_lists(self.scheduler)
        self.scheduler.enable_continuous_input_polling = False
        self.scheduler.enable_skip_finishing_decode = True
        self.scheduler.mm_receiver = None
        self.reqs = [
            _req(rid, [1, 2, 3])
            for rid in ("aborted-prefill", "live-prefill", "aborted-decode")
        ]
        self.reqs[2].output_ids.append(7)
        move([self.reqs[2]], self.scheduler.running_reqs)
        self.scheduler.running_batch = ScheduleBatch(reqs=[self.reqs[2]])
        self.batch = ScheduleBatch(
            reqs=self.reqs,
            forward_mode=ForwardMode.EXTEND,
            decoding_reqs=[self.reqs[2]],
        )
        self.batch.add_inflight_step()
        move(self.reqs[:2], self.scheduler.prefill_launched_reqs)
        self.scheduler.last_batch = self.batch

    def test_abort_discards_only_the_inflight_prefill_before_decode(self):
        """An abort between final-prefill launch and commit must not schedule
        another step; a decode row in the same batch keeps its partial output."""
        for message in (None, "Running request timeout"):
            with self.subTest(message=message):
                self.scheduler.abort_request(
                    AbortReq(rid="aborted", abort_message=message)
                )
                prefill, live, decode = self.reqs
                self.assertIsInstance(prefill.discard_output_reason, FINISH_ABORT)
                self.assertIs(prefill.discard_output_reason, prefill.to_finish)
                self.assertEqual(prefill.to_finish.message, message or "Aborted")
                self.assertEqual(
                    prefill.to_finish.status_code, 503 if message else None
                )
                self.assertIsNone(live.to_finish)
                self.assertIsNone(decode.discard_output_reason)
                self.assertIsInstance(decode.to_finish, FINISH_ABORT)
                self.assertEqual(list(decode.output_ids), [7])
                self.assertFalse(prefill.finished())
                self.assertEqual(
                    self.scheduler._reqs_finishing_inflight(self.batch), [prefill]
                )
                next_batch = self.scheduler.update_running_batch(
                    ScheduleBatch(reqs=[prefill])
                )
                self.assertTrue(next_batch.is_empty())
                self.assertEqual(prefill.decode_batch_idx, 0)

    def test_processed_prefill_and_pd_keep_existing_abort_semantics(self):
        """A committed prefill or a PD transfer must not acquire discard semantics."""
        for mode, inflight_steps in (
            (DisaggregationMode.NULL, 0),
            (DisaggregationMode.PREFILL, 1),
            (DisaggregationMode.DECODE, 1),
        ):
            with self.subTest(mode=mode):
                self.disaggregation_mode.return_value = mode
                prefill = self.reqs[0]
                prefill.inflight_steps = inflight_steps
                self.scheduler.abort_request(AbortReq(rid=prefill.rid))
                self.assertIsInstance(prefill.to_finish, FINISH_ABORT)
                self.assertIsNone(prefill.discard_output_reason)


if __name__ == "__main__":
    unittest.main()
