"""Requests whose text alone is over the context budget are rejected before
their media are decoded."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager


class _MMProcessorEntered(RuntimeError):
    pass


def _make_manager(*, allow_auto_truncate=False):
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.max_req_input_len = 8
    manager.max_req_len = 8
    manager.num_reserved_tokens = 1
    manager.validate_total_tokens = True
    manager.allow_auto_truncate = allow_auto_truncate
    manager.tokenizer = MagicMock()
    manager.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[]),
    )
    manager._validate_mm_limits = MagicMock()
    manager.mm_processor = MagicMock()
    manager.mm_processor.prefer_tokenized_input = True
    manager.mm_processor.process_mm_data_async = AsyncMock(
        side_effect=_MMProcessorEntered("mm processor entered")
    )
    return manager


def _make_request(
    *, input_tokens, max_new_tokens=0, image_data=b"not-an-image", cls=GenerateReqInput
):
    request = MagicMock(spec=cls)
    request.text = "ignored because input_ids are supplied"
    request.input_embeds = None
    request.input_ids = None if input_tokens is None else [1] * input_tokens
    request.image_data = image_data
    request.video_data = None
    request.audio_data = None
    request.mm_content_hashes = None
    request.bidir_prefix_len = None
    request.sampling_params = {"max_new_tokens": max_new_tokens}
    request.embedding_truncate = None
    request.is_cross_encoder_request = False
    request.contains_mm_input.return_value = True
    return request


def _run_tokenize(manager, request):
    with patch(
        "sglang.srt.managers.tokenizer_manager.get_disagg",
        return_value=SimpleNamespace(
            language_model_only=False,
            language_only=False,
            encoder_transfer_backend=None,
        ),
    ):
        return asyncio.run(manager._tokenize_one_request(request))


class TestPreMultimodalLengthValidation(unittest.TestCase):
    def test_text_over_input_budget_rejects_before_media_decode(self):
        manager = _make_manager()
        with self.assertRaisesRegex(
            ValueError, "exceeds the maximum allowed length"
        ) as ctx:
            _run_tokenize(manager, _make_request(input_tokens=9))
        self.assertNotIn("after expanding", str(ctx.exception))
        manager._validate_mm_limits.assert_not_called()
        manager.mm_processor.process_mm_data_async.assert_not_awaited()

    def test_input_plus_requested_output_rejects_before_media_decode(self):
        manager = _make_manager()
        with self.assertRaisesRegex(ValueError, "Requested token count exceeds"):
            _run_tokenize(manager, _make_request(input_tokens=5, max_new_tokens=3))
        manager.mm_processor.process_mm_data_async.assert_not_awaited()

    def test_raw_prompt_still_checks_max_new_tokens_before_media_decode(self):
        manager = _make_manager()
        manager.mm_processor.generates_input_ids_from_raw_prompt = True
        with self.assertRaisesRegex(ValueError, "Requested token count exceeds"):
            _run_tokenize(manager, _make_request(input_tokens=None, max_new_tokens=8))
        manager.mm_processor.process_mm_data_async.assert_not_awaited()

    def test_embedding_request_rejects_before_media_decode(self):
        manager = _make_manager()
        request = _make_request(input_tokens=9, cls=EmbeddingReqInput)
        with self.assertRaisesRegex(ValueError, "exceeds the maximum allowed length"):
            _run_tokenize(manager, request)
        manager.mm_processor.process_mm_data_async.assert_not_awaited()

    def test_truncated_embedding_defers_to_post_mm_validation(self):
        manager = _make_manager()
        request = _make_request(input_tokens=9, cls=EmbeddingReqInput)
        request.embedding_truncate = "END"
        with self.assertRaises(_MMProcessorEntered):
            _run_tokenize(manager, request)

    def test_request_within_budget_reaches_media_processor(self):
        manager = _make_manager()
        request = _make_request(input_tokens=5, max_new_tokens=2)
        with self.assertRaises(_MMProcessorEntered):
            _run_tokenize(manager, request)
        manager._validate_mm_limits.assert_called_once_with(request)
        manager.mm_processor.process_mm_data_async.assert_awaited_once()

    def test_auto_truncate_defers_to_post_mm_validation(self):
        manager = _make_manager(allow_auto_truncate=True)
        with self.assertRaises(_MMProcessorEntered):
            _run_tokenize(manager, _make_request(input_tokens=9))
        manager.mm_processor.process_mm_data_async.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
