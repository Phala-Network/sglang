"""K3 response_format: the JSON grammar owns the whole output, reasoning included."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import xgrammar as xgr
from transformers import AutoTokenizer

from sglang.srt.constrained.base_grammar_backend import (
    InvalidGrammarObject,
    grammar_stop_token_ids,
)
from sglang.srt.constrained.reasoner_grammar_backend import (
    ReasonerGrammarBackend,
    ReasonerGrammarObject,
)
from sglang.srt.constrained.xgrammar_backend import (
    XGrammarGrammar,
    XGrammarGrammarBackend,
)
from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.parser.reasoning_parser import KimiK3Detector


class Tokenizer:
    def __init__(self):
        self.vocab = [bytes([i]) for i in range(256)] + [
            x.encode()
            for x in (
                "<|open|>",
                "<|close|>",
                "<|sep|>",
                "[EOS]",
                "<|end_of_msg|>",
                "[EOT]",
                "think",
                "tools",
                "message",
                "response",
            )
        ]
        self.crossing_valid = len(self.vocab)
        self.vocab.append((RESPONSE_OPEN + '{"ok":true}').encode())
        self.crossing_invalid = len(self.vocab)
        self.vocab.append((RESPONSE_OPEN + '{"ok":false}').encode())
        self.vocab_size = len(self.vocab)
        self.eos_token_id = 259
        self.model_eos = 260
        self.additional_stop_token_ids = None

    def encode(self, text, add_special_tokens=False):
        data = text.encode()
        result = []
        while data:
            token = next(
                (
                    i
                    for i in range(256, self.crossing_valid)
                    if data.startswith(self.vocab[i])
                ),
                data[0],
            )
            result.append(token)
            data = data[len(self.vocab[token]) :]
        return result

    def init_xgrammar(self):
        return xgr.TokenizerInfo(self.vocab, stop_token_ids=[self.model_eos]), None

    def decode(self, ids, **kwargs):
        return b"".join(self.vocab[i] for i in ids).decode()


@pytest.fixture(scope="module", params=["synthetic", "production"])
def engine(request):
    if request.param == "production":
        path = os.environ.get("KIMIK3_TOKENIZER_DIR")
        if not path:
            pytest.skip("set KIMIK3_TOKENIZER_DIR for the production tokenizer")
        tok = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, local_files_only=True
        )
        tok.model_eos = json.loads((Path(path) / "config.json").read_text())[
            "eos_token_id"
        ]
    else:
        tok = Tokenizer()
    return tok, base_backend(tok)


def base_backend(tok, **kwargs):
    # As create_grammar_backend: the tokenizer EOS stops too.
    stops = sorted(grammar_stop_token_ids(tok, [tok.model_eos]))
    return XGrammarGrammarBackend(
        tok, tok.vocab_size, model_eos_token_ids=stops, **kwargs
    )


SCHEMA = {
    "type": "object",
    "properties": {"ok": {"const": True}},
    "required": ["ok"],
    "additionalProperties": False,
}


def reasoner(engine, detector=None, base=None):
    return ReasonerGrammarBackend(
        base or engine[1],
        SimpleNamespace(detector=detector or KimiK3Detector()),
        engine[0],
    )


def request_key(backend, schema, thinking):
    return backend.get_request_grammar_key(
        ("json", json.dumps(schema)),
        input_ids=[],
        thinking_budget=None,
        require_reasoning=thinking,
    )


def make(engine, thinking=True, schema=SCHEMA):
    backend = reasoner(engine)
    return backend._init_value_dispatch(
        request_key(backend, schema, thinking), thinking
    )


def mask(obj, engine):
    bits = obj.allocate_vocab_mask(engine[0].vocab_size, 1, "cpu")
    bits.fill_(-1)
    obj.fill_vocab_mask(bits, 0)
    return bits


def allowed(bits, token):
    return bool(int(bits[0, token // 32]) & (1 << (token % 32)))


def ids(engine, text):
    return (
        engine[0].encode(text, add_special_tokens=False)
        if isinstance(text, str)
        else text
    )


def feed(obj, engine, text):
    tokens = ids(engine, text)
    for token in tokens:
        assert allowed(mask(obj, engine), token), ("masked", token)
        obj.accept_token(token)
    return tokens


def rejects(obj, engine, text):
    for token in ids(engine, text):
        if not allowed(mask(obj, engine), token):
            return True
        obj.accept_token(token)
    return False


def finish(obj, engine):
    feed(obj, engine, [engine[0].model_eos])
    assert obj.is_terminated()


@pytest.mark.parametrize(
    "payload",
    [
        "analysis" + RESPONSE_OPEN + "plain answer" + RESPONSE_CLOSE + MESSAGE_CLOSE,
        "plain answer" + RESPONSE_CLOSE + MESSAGE_CLOSE,
        "analysis" + TOOLS_OPEN + "plain answer",
    ],
)
def test_no_implicit_boundary_bypass(engine, payload):
    assert rejects(make(engine), engine, payload)


@pytest.mark.parametrize("schema", [{"type": "object"}, SCHEMA])
def test_eos_not_allowed_during_reasoning(engine, schema):
    obj = make(engine, schema=schema)
    feed(obj, engine, "analysis")
    assert not allowed(mask(obj, engine), engine[0].model_eos)
    assert not allowed(mask(obj, engine), engine[0].eos_token_id)


@pytest.mark.parametrize(
    "thinking,prefix,suffix",
    [
        (True, "analysis" + THINK_CLOSE, ""),
        (
            True,
            "analysis" + THINK_CLOSE + RESPONSE_OPEN,
            RESPONSE_CLOSE + MESSAGE_CLOSE,
        ),
        (True, "analysis" + RESPONSE_OPEN, RESPONSE_CLOSE + MESSAGE_CLOSE),
        (False, "", ""),
        (False, RESPONSE_OPEN, RESPONSE_CLOSE + MESSAGE_CLOSE),
    ],
)
def test_valid_native_json_and_parser_agree(engine, thinking, prefix, suffix):
    native = prefix + '{"ok":true}' + suffix
    obj = make(engine, thinking)
    feed(obj, engine, native)
    finish(obj, engine)
    parsed = KimiK3Detector(force_reasoning=thinking).detect_and_parse(native)
    assert json.loads(parsed.normal_text) == {"ok": True}
    for width in (1, 7, 1000):
        detector = KimiK3Detector(force_reasoning=thinking)
        content = "".join(
            detector.parse_streaming_increment(native[i : i + width]).normal_text or ""
            for i in range(0, len(native), width)
        )
        assert json.loads(content) == {"ok": True}


@pytest.mark.parametrize("prefix", [THINK_CLOSE, RESPONSE_OPEN])
def test_schema_stays_active(engine, prefix):
    obj = make(engine)
    feed(obj, engine, "analysis" + prefix)
    assert rejects(obj, engine, '{"ok":false}' + RESPONSE_CLOSE)


def test_rollback_and_copy(engine):
    obj = make(engine)
    feed(obj, engine, "analysis" + RESPONSE_OPEN)
    answer = feed(obj, engine, '{"ok":true}')
    obj.rollback(len(answer))
    accepted = len(obj.accepted_tokens)
    assert rejects(obj, engine, '{"ok":false}')
    obj.rollback(len(obj.accepted_tokens) - accepted)
    feed(obj, engine, '{"ok":true}' + RESPONSE_CLOSE + MESSAGE_CLOSE)
    finish(obj, engine)


def test_thinking_modes_have_their_own_cache_entries(engine):
    backend = reasoner(engine)
    keys = [request_key(backend, SCHEMA, thinking) for thinking in (False, True)]
    assert keys[0] != keys[1]
    for thinking, key in zip((False, True), keys):
        backend.set_cache(key, backend._init_value_dispatch(key, thinking))
    for thinking, key in zip((False, True), keys):
        obj, hit = backend.get_cached_or_future_value(key, not thinking)
        assert hit and isinstance(obj, XGrammarGrammar)
        if thinking:
            feed(obj, engine, "analysis" + THINK_CLOSE)
        else:
            assert rejects(obj.copy(), engine, "analysis")
        feed(obj, engine, '{"ok":true}' + RESPONSE_CLOSE + MESSAGE_CLOSE)
        finish(obj, engine)


def test_alias_token_boundaries(engine):
    if not isinstance(engine[0], Tokenizer):
        pytest.skip("synthetic byte aliases")
    obj = make(engine)
    feed(obj, engine, list(("analysis" + RESPONSE_OPEN).encode()))
    assert rejects(obj, engine, '{"ok":false}')


def test_one_token_crossing_boundary_is_constrained(engine):
    tok = engine[0]
    if not isinstance(tok, Tokenizer):
        pytest.skip("synthetic crossing token")
    obj = make(engine)
    assert not allowed(mask(obj, engine), tok.crossing_invalid)
    feed(obj, engine, [tok.crossing_valid])
    feed(obj, engine, RESPONSE_CLOSE + MESSAGE_CLOSE)
    finish(obj, engine)


def test_json_looking_reasoning_needs_explicit_boundary(engine):
    obj = make(engine)
    reasoning = '{"note":"reasoning only"}'
    assert rejects(obj.copy(), engine, reasoning + RESPONSE_CLOSE + MESSAGE_CLOSE)
    native = reasoning + THINK_CLOSE + '{"ok":true}'
    feed(obj, engine, native)
    finish(obj, engine)
    parsed = KimiK3Detector(force_reasoning=True).detect_and_parse(native)
    assert parsed.reasoning_text == reasoning
    assert json.loads(parsed.normal_text) == {"ok": True}


@pytest.mark.parametrize("thinking", [True, False])
def test_truncation_cannot_become_success(engine, thinking):
    obj = make(engine, thinking)
    if thinking:
        feed(obj, engine, THINK_CLOSE)
    feed(obj, engine, '{"ok":')
    assert not allowed(mask(obj, engine), engine[0].model_eos)
    assert not obj.is_terminated()


def test_unsupported_schema_is_a_400(engine):
    obj = make(engine, schema={"type": "array", "uniqueItems": True})
    assert isinstance(obj, InvalidGrammarObject) and obj.status_code == 400


def test_non_k3_keeps_the_deferred_reasoning_boundary(engine):
    detector = SimpleNamespace(
        think_end_token=THINK_CLOSE,
        think_excluded_tokens=[],
        get_think_end_token_ids=lambda tok: tok.encode(
            THINK_CLOSE, add_special_tokens=False
        ),
        get_answer_frame=lambda: None,
    )
    backend = reasoner(engine, detector)
    key = request_key(backend, SCHEMA, True)
    assert key == ("json", json.dumps(SCHEMA))
    obj = backend._init_value_dispatch(key, True)
    assert isinstance(obj, ReasonerGrammarObject)
    feed(obj, engine, "ordinary reasoning" + THINK_CLOSE + '{"ok":true}')
    finish(obj, engine)


def test_fixed_whitespace_keeps_the_deferred_reasoning_boundary():
    tok = Tokenizer()
    base = base_backend(tok, any_whitespace=False)
    backend = reasoner((tok, base), base=base)
    assert request_key(backend, SCHEMA, True) == ("json", json.dumps(SCHEMA))


def test_strict_thinking_keeps_the_deferred_reasoning_boundary(engine):
    # Thinking bounds need the strict filter, which the turn-owning grammar
    # would bypass.
    backend = ReasonerGrammarBackend(
        engine[1],
        SimpleNamespace(detector=KimiK3Detector()),
        engine[0],
        enable_strict_thinking=True,
    )
    key = request_key(backend, SCHEMA, True)
    assert key == ("json", json.dumps(SCHEMA))
    assert isinstance(backend._init_value_dispatch(key, True), ReasonerGrammarObject)
