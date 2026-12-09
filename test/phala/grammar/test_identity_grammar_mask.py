"""An identity grammar mask is neither built nor applied; constraints still are."""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.constrained.torch_ops.token_filter_torch_ops import (
    set_token_filter_torch,
)
from sglang.srt.sampling.grammar_mask import (
    build_grammar_mask,
    build_verify_grammar_mask,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree


def allocate(vocab_size, batch_size, device):
    return torch.full((batch_size, (vocab_size + 31) // 32), -1, dtype=torch.int32)


def reasoner(*, thinking=False, inner=None):
    grammar = ReasonerGrammarObject(
        inner,
        [9, 10],
        think_excluded_token_ids=[7],
        enable_token_filter=True,
        token_filter_fn=set_token_filter_torch,
        allocate_vocab_mask_fn=Mock(side_effect=allocate),
        move_vocab_mask_fn=Mock(side_effect=lambda mask, device: mask),
        apply_vocab_mask_fn=Mock(),
    )
    grammar.maybe_init_reasoning(thinking)
    return grammar


def tree():
    return HostVerifyTree.from_host(
        torch.tensor([[1, 2, 3, -1]], dtype=torch.int64),
        torch.tensor([[-1, -1, -1, -1]], dtype=torch.int64),
        torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
    )


class Constraint(BaseGrammarObject):
    def __init__(self):
        super().__init__()
        self.allocations = 0
        self.accepted = []

    def allocate_vocab_mask(self, vocab_size, batch_size, device):
        self.allocations += 1
        return allocate(vocab_size, batch_size, device)

    def fill_vocab_mask(self, mask, idx):
        mask[idx, 0] &= ~(1 << 5)

    def move_vocab_mask(self, mask, device):
        return mask

    def accept_token(self, token):
        self.accepted.append(token)

    def rollback(self, k):
        del self.accepted[-k:]


def build(grammars):
    return build_grammar_mask(grammars, vocab_size=32, device="cpu")


def build_verify(grammars):
    return build_verify_grammar_mask(
        grammars=grammars, tree=tree(), vocab_size=32, device="cpu"
    )


class IdentityGrammarMaskTest(unittest.TestCase):
    def test_generation_without_inner_grammar_builds_nothing(self):
        grammar = reasoner()
        self.assertTrue(grammar.vocab_mask_is_unconstrained)
        self.assertIsNone(build([grammar, None]))
        grammar.allocate_vocab_mask_fn.assert_not_called()
        grammar.move_vocab_mask_fn.assert_not_called()

    def test_thinking_and_inner_constraints_still_mask(self):
        for grammar in (reasoner(thinking=True), reasoner(inner=Constraint())):
            self.assertFalse(grammar.vocab_mask_is_unconstrained)
            self.assertIsNotNone(build([grammar]))

    def test_rollback_across_thinking_end_revokes_identity(self):
        grammar = reasoner(thinking=True)
        grammar.accept_token(9)
        grammar.accept_token(10)
        self.assertTrue(grammar.vocab_mask_is_unconstrained)
        grammar.rollback(1)
        self.assertFalse(grammar.vocab_mask_is_unconstrained)
        self.assertIsNotNone(build([grammar]))

    def test_mixed_batch_keeps_rows_and_real_constraint(self):
        noop, constrained = reasoner(), Constraint()
        mask = build([noop, None, constrained]).vocab_mask
        self.assertEqual(mask.shape, (3, 1))
        self.assertEqual(mask[:2, 0].tolist(), [-1, -1])
        self.assertEqual(int(mask[2, 0]) & (1 << 5), 0)
        noop.allocate_vocab_mask_fn.assert_not_called()
        self.assertEqual(constrained.allocations, 1)

    def test_verify_identity_skips_copy_and_keeps_walk_state(self):
        baseline, candidate = reasoner(), reasoner()
        original = build_verify([baseline])
        self.assertIsNone(original)
        with patch.object(
            torch.Tensor, "to", side_effect=AssertionError("identity mask copied")
        ):
            self.assertIsNone(build_verify([candidate]))
        for field in (
            "current_token",
            "tokens_after_end",
            "tokens_in_think",
            "_thinking_match_history",
        ):
            self.assertEqual(getattr(candidate, field), getattr(baseline, field))

    def test_verify_thinking_constraints_still_apply(self):
        result = build_verify([reasoner(thinking=True)])
        self.assertIsNotNone(result)
        self.assertEqual(int(result.vocab_mask[0, 0]) & (1 << 7), 0)


if __name__ == "__main__":
    unittest.main()
