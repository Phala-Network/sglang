"""Qwen3 reasoning ends only at the </think> control token when output IDs are known."""

import unittest

from sglang.srt.parser.reasoning_parser import ReasoningParser

_VOCAB = ["<think>", "</think>", "</", "think", ">", "a", "b", "\n", "ok"]


class _Tokenizer:
    def convert_tokens_to_ids(self, token):
        return _VOCAB.index(token)

    def decode(self, ids, **_):
        return "".join(_VOCAB[i] for i in ids)


def _ids(*pieces):
    return [_VOCAB.index(piece) for piece in pieces]


# "</think>" spelled with ordinary pieces inside the thought, then the real closer.
_PIECES = ("a", "</", "think", ">", "b", "</think>", "ok")
_TEXT = "".join(_PIECES)


def _parser(model_type="qwen3", stream_reasoning=False):
    return ReasoningParser(
        model_type,
        stream_reasoning=stream_reasoning,
        force_reasoning=True,
        tokenizer=_Tokenizer(),
    )


class TestQwen3ReasoningTokenBoundary(unittest.TestCase):
    def test_non_stream_splits_at_the_control_token(self):
        self.assertEqual(
            _parser().parse_non_stream(_TEXT, output_ids=_ids(*_PIECES)),
            ("a</think>b", "ok"),
        )
        # Without output IDs, or for another parser name, the text boundary stays.
        self.assertEqual(_parser().parse_non_stream(_TEXT), ("a", "b</think>ok"))
        self.assertEqual(
            _parser("qwen3-thinking").parse_non_stream(
                _TEXT, output_ids=_ids(*_PIECES)
            ),
            ("a", "b</think>ok"),
        )

    def test_stream_splits_at_the_control_token(self):
        for incremental in (True, False):
            with self.subTest(incremental=incremental):
                parser = _parser(stream_reasoning=True)
                reasoning, content = [], []
                for n, piece in enumerate(_PIECES, 1):
                    ids = _ids(piece) if incremental else _ids(*_PIECES[:n])
                    r, c = parser.parse_stream_chunk(
                        piece, output_ids=ids, incremental_output=incremental
                    )
                    reasoning.append(r or "")
                    content.append(c or "")
                self.assertEqual(
                    ("".join(reasoning), "".join(content)), ("a</think>b", "ok")
                )

    def test_misaligned_text_falls_back_to_the_text_boundary(self):
        with self.assertLogs("sglang.srt.parser.reasoning_parser", "WARNING") as logs:
            result = _parser().parse_non_stream(
                "xa</think>ok", output_ids=_ids("a", "</think>", "ok")
            )
        self.assertEqual(result, ("xa", "ok"))
        self.assertIn("differs from detokenized text", logs.output[0])


if __name__ == "__main__":
    unittest.main()
