"""An unconstrained answer still participates in grammar synchronization."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from xgrammar import TokenizerInfo

from sglang.srt.constrained.reasoner_grammar_backend import (
    ErgoReasonerGrammarObject,
    ReasonerGrammarObject,
)
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.grammar_mask import (
    build_grammar_mask,
    build_verify_grammar_mask,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline, VerifyStep
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import accept_draft_tokens
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def reasoner(*, thinking=False, inner=None):
    grammar = ReasonerGrammarObject(
        inner,
        [9, 10],
        think_excluded_token_ids=[7],
        enable_token_filter=True,
        token_filter_fn=XGrammarGrammarBackend.set_token_filter,
        allocate_vocab_mask_fn=XGrammarGrammarBackend.allocate_vocab_mask,
        move_vocab_mask_fn=XGrammarGrammarBackend.move_vocab_mask,
        apply_vocab_mask_fn=XGrammarGrammarBackend.apply_vocab_mask,
    )
    grammar.maybe_init_reasoning(thinking)
    return grammar


def mask(*grammars):
    return build_grammar_mask(grammars, vocab_size=32, device="cpu")


class IdentityGrammarMaskTest(CustomTestCase):
    def test_thinking_answer_and_rollback(self):
        grammar = reasoner(thinking=True)
        grammar.accept_token(9)
        self.assertFalse(int(mask(grammar).vocab_mask[0, 0]) & (1 << 7))
        grammar.accept_token(10)
        with patch.object(grammar, "allocate_vocab_mask", side_effect=AssertionError):
            self.assertIsNone(mask(grammar, None))
        grammar.rollback(1)
        self.assertFalse(int(mask(grammar).vocab_mask[0, 0]) & (1 << 7))
        self.assertIsNone(mask(None, None))

    def test_reopenable_answer_still_masks_exhausted_opener(self):
        grammar = ErgoReasonerGrammarObject(
            None,
            [9],
            think_open_id=8,
            max_think_tokens=0,
            enable_token_filter=True,
            token_filter_fn=XGrammarGrammarBackend.set_token_filter,
            allocate_vocab_mask_fn=XGrammarGrammarBackend.allocate_vocab_mask,
        )
        grammar.maybe_init_reasoning(False)
        self.assertFalse(int(mask(grammar).vocab_mask[0, 0]) & (1 << 8))

    def test_mixed_schema_and_thinking_rows(self):
        vocab = list("0123456789truefalsn") + ["x"] * 13
        info = TokenizerInfo(vocab, stop_token_ids=[31])
        backend = XGrammarGrammarBackend(
            SimpleNamespace(init_xgrammar=lambda: (info, None)), 32
        )
        schema = reasoner(inner=backend.dispatch_json('{"type":"boolean"}'))
        grammars = [reasoner(), None, schema, reasoner(thinking=True)]
        draft = torch.tensor([[0, 1]] * 4)
        verify = build_verify_grammar_mask(
            grammars=grammars,
            tree=HostVerifyTree.from_block(draft),
            vocab_size=32,
            device="cpu",
        )
        ordinary = mask(*grammars)
        torch.testing.assert_close(verify.vocab_mask[::2], ordinary.vocab_mask)
        rows = ordinary.vocab_mask[:, 0].tolist()
        self.assertEqual(rows[:2], [-1, -1])
        self.assertTrue(rows[2] & (1 << vocab.index("t")))
        self.assertFalse(rows[2] & 1)
        self.assertFalse(rows[3] & (1 << 7))

    def test_dspark_verify_after_barrier_keeps_tree_and_skips_identity_work(self):
        grammar = reasoner(thinking=True)
        grammar.accept_token(9)
        draft = torch.tensor([[0, 1, 2, 3]])
        info = SamplingBatchInfo(
            vocab_size=32,
            device="cpu",
            grammars=[grammar],
            facts=SamplingFacts(grammar=True, all_greedy=True, any_greedy=True),
        )
        batch = SimpleNamespace(
            sampling_info=info, forward_mode=ForwardMode.TARGET_VERIFY
        )
        pipeline = SamplingPipeline(sampler=None, watermark=None)
        step = pipeline.bind_verify(
            batch, VerifyRows.block(draft, positions=torch.arange(4).view(1, 4))
        )
        self.assertTrue(step.needs_host_tree)
        output = SimpleNamespace(next_token_logits=torch.zeros(4, 32))
        output.next_token_logits[torch.arange(4), torch.arange(1, 5)] = 1
        barrier = Mock(side_effect=lambda: grammar.accept_token(10))
        with (
            patch.object(
                torch.Tensor, "to", side_effect=AssertionError("identity transfer")
            ),
            patch.object(
                VerifyStep, "_run_stages", side_effect=AssertionError("identity stages")
            ),
        ):
            logits, sampled = step.adjust(
                output, host_tree=HostVerifyTree.from_block(draft), barrier=barrier
            )
        barrier.assert_called_once()
        self.assertIs(logits, output.next_token_logits)
        self.assertEqual(sampled.grammars, [grammar])
        self.assertEqual(grammar.current_token, 3)
        self.assertEqual(grammar.tokens_after_end, 0)
        accepted, bonus, _ = accept_draft_tokens(
            candidates=draft,
            target_logits=logits,
            sampling_info=sampled,
            draft_block=DraftBlockResult(
                draft_tokens=draft[:, 1:],
                corrected_logits=None,
                greedy_mask=torch.ones(1, dtype=torch.bool),
                temperatures=torch.ones(1),
                greedy_draft=True,
            ),
            draft_input=None,
            gamma=3,
            verify_num_draft_tokens=4,
        )
        self.assertEqual(accepted.item(), 3)
        self.assertEqual(bonus.item(), 4)
        self.assertIsNone(
            build_verify_grammar_mask(
                grammars=[None],
                tree=HostVerifyTree.from_block(draft),
                vocab_size=32,
                device="cpu",
            )
        )

    def test_identity_keeps_other_logit_edits(self):
        draft = torch.tensor([[0, 1]])
        info = SamplingBatchInfo(
            vocab_size=32,
            device="cpu",
            grammars=[reasoner()],
            facts=SamplingFacts(grammar=True, logit_bias=True),
            logit_bias=LogitBiasRows(
                torch.tensor([0]), torch.tensor([5]), torch.tensor([3.0])
            ),
        )
        batch = SimpleNamespace(
            sampling_info=info, forward_mode=ForwardMode.TARGET_VERIFY
        )
        step = VerifyStep(batch=batch, rows=VerifyRows.block(draft), watermark=None)
        logits = torch.zeros(2, 32)
        output = SimpleNamespace(
            next_token_logits=logits, gather_vocab_shard=lambda: logits
        )
        step.adjust(output, host_tree=HostVerifyTree.from_block(draft), barrier=None)
        self.assertEqual(logits[:, 5].tolist(), [3.0, 3.0])


if __name__ == "__main__":
    unittest.main()
