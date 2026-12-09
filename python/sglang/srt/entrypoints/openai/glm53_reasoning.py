"""GLM-5.3 reasoning-off and bounded thinking for OpenAI chat serving (phala).

GLM-5.3's template always opens <think> and has no thinking toggle, so a
reasoning-off request closes the final generation prefill, and under
--enable-strict-thinking an omitted effort gets a default thinking budget.
"""

from typing import Optional

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.runtime_context import get_serving

GLM53_DEFAULT_REASONING_BUDGET = 1024


class Glm53ReasoningMixin:
    """Mixed into OpenAIServingChat."""

    def _uses_glm53_chat_template(self) -> bool:
        config = self.template_manager.reasoning_config
        return (
            self.reasoning_parser == "glm45"
            and getattr(
                self.tokenizer_manager.model_config.hf_config, "model_type", None
            )
            == "glm_moe_dsa"
            and config is not None
            and config.special_case == "always"
        )

    @staticmethod
    def _glm53_reasoning_enabled(request: ChatCompletionRequest) -> bool:
        kwargs = request.chat_template_kwargs or {}
        return (
            request.reasoning_effort != "none"
            and kwargs.get("enable_thinking") is not False
            and kwargs.get("thinking") is not False
        )

    def _should_force_reasoning(self, request: ChatCompletionRequest) -> bool:
        """The force_reasoning flag of the chat output reasoning parsers, for every
        model; GLM-5.3 drops the template's always-on flag when reasoning is off."""
        if self._uses_glm53_chat_template():
            return self._get_reasoning_from_request(request)
        return (
            self.template_manager.force_reasoning
            or self._get_reasoning_from_request(request)
        )

    def _glm53_max_thinking_tokens(
        self,
        reasoning_effort: Optional[str],
        max_new_tokens: Optional[int],
        reasoning_max_tokens: Optional[int] = None,
    ) -> Optional[int]:
        """Bound GLM-5.3 reasoning without imposing a minimum thinking length."""
        if (
            not self._uses_glm53_chat_template()
            or get_serving().enable_strict_thinking is not True
            or reasoning_effort == "none"
        ):
            return None
        budget = reasoning_max_tokens
        if budget is None:
            if reasoning_effort is not None:
                # An explicit effort keeps the template's low/high/max semantics;
                # only an omitted effort gets the default cap.
                return None
            budget = GLM53_DEFAULT_REASONING_BUDGET
        return self._cap_reasoning_budget(budget, max_new_tokens)

    def _check_glm53_continuation(
        self, request: ChatCompletionRequest, assistant_prefix: str
    ) -> None:
        if (
            self._uses_glm53_chat_template()
            and not self._get_reasoning_from_request(request)
            and assistant_prefix.rfind("<think>") > assistant_prefix.rfind("</think>")
        ):
            raise ValueError(
                "GLM-5.3 reasoning-off cannot continue an unclosed "
                "<think> assistant message. Close the reasoning "
                "block or provide a final-answer prefix."
            )

    def _close_glm53_reasoning_prefill(
        self, request: ChatCompletionRequest, prompt_ids: list[int]
    ) -> list[int]:
        if not self._uses_glm53_chat_template() or self._get_reasoning_from_request(
            request
        ):
            return prompt_ids
        # The template has no thinking toggle. Change only the final generation
        # prefill and leave caller-owned ids and history untouched.
        ids = self._glm53_marker_ids()
        generation_prefix_ids = ids["<|assistant|><think>"]
        closing_ids = ids["</think>"]
        if generation_prefix_ids and (
            prompt_ids[-len(generation_prefix_ids) :] == generation_prefix_ids
        ):
            return prompt_ids + closing_ids
        if request.input_ids is not None:
            # Raw ids may hold an assistant continuation rather than the template's
            # empty generation prefix. Inspect only its final turn.
            role_sequences = [
                (role, ids[f"<|{role}|>"])
                for role in ("system", "user", "assistant", "observation")
            ]
            marker_sequences = (("open", ids["<think>"]), ("closed", closing_ids))
            last_thinking_marker = None
            for index in range(len(prompt_ids) - 1, -1, -1):
                token = prompt_ids[index]
                for role, sequence in role_sequences:
                    if (
                        sequence
                        and token == sequence[0]
                        and prompt_ids[index : index + len(sequence)] == sequence
                    ):
                        if role == "assistant" and last_thinking_marker == "open":
                            raise ValueError(
                                "GLM-5.3 reasoning-off cannot continue an unclosed "
                                "<think> assistant input_ids prefix."
                            )
                        return prompt_ids
                if last_thinking_marker is None:
                    for marker, sequence in marker_sequences:
                        if (
                            sequence
                            and token == sequence[0]
                            and prompt_ids[index : index + len(sequence)] == sequence
                        ):
                            last_thinking_marker = marker
                            break
        return prompt_ids

    def _glm53_marker_ids(self) -> dict[str, list[int]]:
        tokenizer = self.tokenizer_manager.tokenizer
        cached = getattr(self, "_glm53_marker_cache", None)
        if cached is None or cached[0] is not tokenizer:
            markers = ("<|assistant|><think>", "<think>", "</think>") + tuple(
                f"<|{role}|>" for role in ("system", "user", "assistant", "observation")
            )
            cached = (
                tokenizer,
                {m: tokenizer.encode(m, add_special_tokens=False) for m in markers},
            )
            self._glm53_marker_cache = cached
        return cached[1]
