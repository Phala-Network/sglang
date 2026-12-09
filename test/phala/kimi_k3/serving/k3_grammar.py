"""XGrammar masks on CPU over a byte-level tokenizer whose K3 markers are also
single tokens, so a marker can be spelled with ordinary tokens."""

from types import SimpleNamespace

import xgrammar as xgr

from sglang.srt.constrained.base_grammar_backend import grammar_stop_token_ids
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.parser.reasoning_parser import KimiK3Detector

_SPECIAL = ("<|open|>", "<|close|>", "<|sep|>", "[EOS]", "[EOT]", "tools", "think")


class _Tokenizer:
    def __init__(self):
        self.vocab = [bytes([i]) for i in range(256)] + [t.encode() for t in _SPECIAL]
        self.vocab_size = len(self.vocab)
        self.eos_token_id = 256 + _SPECIAL.index("[EOT]")
        self.model_eos = 256 + _SPECIAL.index("[EOS]")
        self.additional_stop_token_ids = None

    def encode(self, text, add_special_tokens=False):
        data, tokens = text.encode(), []
        while data:
            token = next(
                (
                    i
                    for i in range(256, self.vocab_size)
                    if data.startswith(self.vocab[i])
                ),
                data[0],
            )
            tokens.append(token)
            data = data[len(self.vocab[token]) :]
        return tokens

    def init_xgrammar(self):
        # Only the model config's end token, as K3.1's config names only
        # <|end_of_msg|>; the backend adds the tokenizer's own EOS.
        info = xgr.TokenizerInfo(self.vocab, stop_token_ids=[self.model_eos])
        return info, None

    def decode(self, token_ids, **kwargs):
        return b"".join(self.vocab[t] for t in token_ids).decode()


TOKENIZER = _Tokenizer()
EOS = (TOKENIZER.model_eos, TOKENIZER.eos_token_id)


def compile_tag(tag, *, reasoning_in_grammar=False):
    """The scheduler's grammar object for a K3 structural tag."""
    backend = ReasonerGrammarBackend(
        XGrammarGrammarBackend(
            TOKENIZER,
            TOKENIZER.vocab_size,
            # What create_grammar_backend passes: every token the Req stops on.
            model_eos_token_ids=list(
                grammar_stop_token_ids(TOKENIZER, {TOKENIZER.model_eos})
            ),
        ),
        SimpleNamespace(detector=KimiK3Detector()),
        TOKENIZER,
    )
    value = backend._init_value_dispatch(
        ("structural_tag", tag.model_dump_json(by_alias=True)), reasoning_in_grammar
    )
    if reasoning_in_grammar:
        value.set_reasoning_in_grammar()
    return value


def allowed(grammar, token):
    value = grammar.allocate_vocab_mask(TOKENIZER.vocab_size, 1, "cpu")
    value.fill_(-1)
    grammar.fill_vocab_mask(value, 0)
    return allowed_in(value, token)


def accepts(grammar, value):
    """Feed ``value`` (text or token ids) while the mask allows it."""
    tokens = TOKENIZER.encode(value) if isinstance(value, str) else value
    for token in tokens:
        if not allowed(grammar, token):
            return False
        grammar.accept_token(token)
    return True


def mask(grammar):
    """The set of token ids the grammar allows next."""
    value = grammar.allocate_vocab_mask(TOKENIZER.vocab_size, 1, "cpu")
    value.fill_(-1)
    grammar.fill_vocab_mask(value, 0)
    return {t for t in range(TOKENIZER.vocab_size) if allowed_in(value, t)}


def allowed_in(value, token):
    return bool(int(value[0, token // 32]) >> (token % 32) & 1)
