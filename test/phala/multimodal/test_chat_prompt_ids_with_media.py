"""A processor that expands a tokenized prompt's placeholders gets the rendered
prompt's ids with the media instead of text decoded for it."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat

engine_prompt = OpenAIServingChat._engine_prompt
render_and_encode = OpenAIServingChat._render_and_encode_chat_template


def _server(sends_ids_with_media):
    return SimpleNamespace(
        _sends_prompt_ids_with_media=sends_ids_with_media,
        _prompt_text_round_trip_is_lossy=False,
        _uses_mistral_common_tokenizer=False,
        chat_encoding_spec=None,
    )


def _messages(prompt_ids, prompt="", **media):
    return SimpleNamespace(
        prompt=prompt,
        prompt_ids=prompt_ids,
        image_data=media.get("image_data"),
        video_data=media.get("video_data"),
        audio_data=media.get("audio_data"),
    )


class TestEnginePromptWithMedia(unittest.TestCase):
    def test_media_sends_ids_to_a_processor_that_expands_them(self):
        messages = _messages([1, 3, 4], image_data=["img"])
        self.assertEqual(
            engine_prompt(_server(True), messages, is_multimodal=True),
            ("input_ids", [1, 3, 4]),
        )
        self.assertEqual(
            engine_prompt(
                _server(False),
                _messages([1, 3, 4], "text", image_data=["img"]),
                is_multimodal=True,
            ),
            ("text", "text"),
        )

    def test_no_ids_keep_the_text(self):
        messages = _messages([], "text", image_data=["img"])
        self.assertEqual(
            engine_prompt(_server(True), messages, is_multimodal=True),
            ("text", "text"),
        )


class TestSendsPromptIdsWithMedia(unittest.TestCase):
    def _resolve(self, mm_processor, ids_match_text=True):
        server = SimpleNamespace(
            tokenizer_manager=SimpleNamespace(mm_processor=mm_processor),
            _prompt_ids_match_text=lambda: ids_match_text,
        )
        return OpenAIServingChat._resolve_sends_prompt_ids_with_media(server)

    def test_follows_prefer_tokenized_input(self):
        self.assertTrue(self._resolve(SimpleNamespace(prefer_tokenized_input=True)))
        self.assertFalse(self._resolve(SimpleNamespace(prefer_tokenized_input=False)))
        self.assertFalse(self._resolve(None))

    def test_needs_ids_that_match_the_text(self):
        processor = SimpleNamespace(prefer_tokenized_input=True)
        self.assertFalse(self._resolve(processor, ids_match_text=False))

    def test_a_mock_attribute_is_not_a_preference(self):
        self.assertFalse(self._resolve(MagicMock()))


class TestNoDecodeForIdsWithMedia(unittest.TestCase):
    def test_cached_render_skips_the_decode(self):
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "rendered"
        tokenizer.chat_template = None
        server = SimpleNamespace(
            tokenizer_manager=SimpleNamespace(tokenizer=tokenizer),
            template_manager=SimpleNamespace(python_chat_template=None),
            _prompt_text_round_trip_is_lossy=False,
            _sends_prompt_ids_with_media=True,
            _chat_template_cache={},
        )
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.parallel_prompt_encode",
            return_value=[1, 3, 4],
        ):
            ids, decoded = render_and_encode(
                server,
                [{"role": "user", "content": "x"}],
                tools=None,
                template_kwargs={},
                encode_kwargs={},
                use_cache=True,
            )
        self.assertEqual((ids, decoded), ([1, 3, 4], None))
        tokenizer.decode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
