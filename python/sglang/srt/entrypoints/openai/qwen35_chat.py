"""Qwen3.5-family chat templates in OpenAI chat serving (phala).

The Qwen3.5 template accepts one leading system message and only the low, medium
and xhigh effort tiers, and hides reasoning on assistant tool-call turns. This
folds later system messages into the first, maps the OpenAI effort vocabulary
onto the native tiers with prompt guidance, keeps client-sent tool-turn
reasoning visible, and under --enable-strict-thinking bounds thinking per tier.
"""

import copy
from typing import Any, Optional

from sglang.srt.runtime_context import get_serving

_EFFORT_GUIDANCE = {
    "low": (
        "For this low-effort request, reason briefly in one compact internal "
        "step. Do only the essential calculation. Do not restate the problem, "
        "justify the method, verify the result, or explore alternatives. Stop "
        "thinking as soon as you have a candidate answer."
    ),
    "medium": (
        "For this medium-effort request, reason step by step and perform one "
        "independent verification before answering. Use enough internal detail "
        "to catch arithmetic or logical errors, but avoid exhaustive alternatives."
    ),
    "xhigh": (
        "For this xhigh-effort request, perform a thorough multi-stage analysis. "
        "Decompose the task, check assumptions, solve it, independently verify "
        "it with a different method, and inspect the result for contradictions "
        "before answering. Do not skip these phases even for a simple-looking "
        "task; use substantially more reasoning than medium when the output "
        "budget permits."
    ),
}

_COMPLETED_TOOL_RESULT_GUIDANCE = (
    "A completed tool result is already available. Use that result as the "
    "authoritative source and produce the requested final answer. Do not "
    "repeat the completed tool call merely to satisfy the verification "
    "instruction; verify the existing result by checking its internal "
    "consistency. Call another tool only if the user requested information "
    "that the available result does not contain."
)

# The closest native tier for each wider OpenAI/OpenRouter effort value.
_EFFORT_ALIASES = {
    "minimal": "low",
    "high": "xhigh",
    "ultra": "xhigh",
    "max": "xhigh",
}
_EFFORT_TOKEN_RANGES = {
    "low": (32, 64),
    "medium": (128, 4096),
    "xhigh": (384, 8192),
}
_EFFORT_FULL_BUDGET = 8192
# Qwen3.8's native default can stay in reasoning until the request limit on some
# prompts; this is the GPQA-validated default budget.
_DEFAULT_REASONING_BUDGET = 8192
_ANSWER_RESERVE_CAP = 256

_SYSTEM_METADATA_KEYS = (
    "tool_call_id",
    "name",
    "reasoning_content",
    "tool_calls",
    "tools",
)


def _native_effort(reasoning_effort: Optional[str]) -> Optional[str]:
    return _EFFORT_ALIASES.get(reasoning_effort, reasoning_effort)


class Qwen35ChatMixin:
    """Mixed into OpenAIServingChat."""

    def _uses_qwen35_chat_template(self) -> bool:
        hf_config = self.tokenizer_manager.model_config.hf_config
        text_config = getattr(hf_config, "text_config", None)
        return (
            getattr(hf_config, "model_type", None) == "qwen3_5"
            or getattr(text_config, "model_type", None) == "qwen3_5_text"
        )

    def _qwen35_template_reasoning_effort(
        self, reasoning_effort: Optional[str]
    ) -> Optional[str]:
        if not self._uses_qwen35_chat_template():
            return reasoning_effort
        return _native_effort(reasoning_effort)

    def _prepare_qwen35_messages(
        self, messages: list[dict[str, Any]], reasoning_effort: Optional[str]
    ) -> list[dict[str, Any]]:
        if not self._uses_qwen35_chat_template():
            return messages
        messages = self._fold_qwen35_system_messages(messages)
        messages = self._apply_qwen35_reasoning_effort_guidance(
            messages, reasoning_effort
        )
        self._expose_qwen35_reasoning_tool_history(messages)
        return messages

    @staticmethod
    def _fold_qwen35_system_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Fold mid-conversation system messages into the leading one."""
        system_indexes = [
            index
            for index, message in enumerate(messages)
            if message.get("role") == "system"
        ]
        if not system_indexes or system_indexes == [0]:
            return messages

        system_messages = [messages[index] for index in system_indexes]
        if not all(
            isinstance(message.get("content"), str) for message in system_messages
        ):
            return messages
        for message in system_messages[1:]:
            if any(
                message.get(key) not in (None, "", [], {})
                for key in _SYSTEM_METADATA_KEYS
            ):
                return messages

        folded_system = copy.deepcopy(system_messages[0])
        folded_system["content"] = "\n\n".join(
            message["content"] for message in system_messages
        )
        return [
            folded_system,
            *(message for message in messages if message.get("role") != "system"),
        ]

    @staticmethod
    def _apply_qwen35_reasoning_effort_guidance(
        messages: list[dict[str, Any]],
        reasoning_effort: Optional[str],
    ) -> list[dict[str, Any]]:
        """Make explicit effort tiers behaviorally distinguishable."""
        native_effort = _native_effort(reasoning_effort)
        guidance = _EFFORT_GUIDANCE.get(native_effort)
        if guidance is None:
            return messages

        if (
            native_effort in ("medium", "xhigh")
            and messages
            and messages[-1].get("role") == "tool"
        ):
            guidance = f"{guidance}\n\n{_COMPLETED_TOOL_RESULT_GUIDANCE}"

        guided_messages = copy.deepcopy(messages)
        if guided_messages and guided_messages[0].get("role") == "system":
            content = guided_messages[0].get("content")
            if not isinstance(content, str):
                return messages
            guided_messages[0]["content"] = (
                f"{guidance}\n\n{content}" if content else guidance
            )
        else:
            guided_messages.insert(0, {"role": "system", "content": guidance})
        return guided_messages

    @staticmethod
    def _expose_qwen35_reasoning_tool_history(messages: list[dict[str, Any]]) -> None:
        """Keep client-sent reasoning visible on content-less tool-call turns."""
        for message in messages:
            reasoning_content = message.get("reasoning_content")
            if (
                message.get("role") != "assistant"
                or not message.get("tool_calls")
                or not isinstance(reasoning_content, str)
                or not reasoning_content.strip()
                or message.get("content") not in (None, "")
            ):
                continue
            message["content"] = f"Prior reasoning:\n{reasoning_content.strip()}"
            message["reasoning_content"] = None

    def _qwen35_reasoning_effort_token_range(
        self,
        reasoning_effort: Optional[str],
        max_new_tokens: Optional[int],
        reasoning_max_tokens: Optional[int] = None,
    ) -> Optional[tuple[int, int]]:
        """The (min, max) thinking tokens of an effort tier under strict thinking."""
        if (
            not self._uses_qwen35_chat_template()
            or get_serving().enable_strict_thinking is not True
        ):
            return None

        if reasoning_effort is None and reasoning_max_tokens is None:
            reasoning_max_tokens = _DEFAULT_REASONING_BUDGET
        reasoning_effort = _native_effort(reasoning_effort or "xhigh")
        if reasoning_effort not in _EFFORT_TOKEN_RANGES:
            return None

        if max_new_tokens is None:
            available_tokens = _EFFORT_FULL_BUDGET
        else:
            if type(max_new_tokens) is not int or max_new_tokens <= 1:
                return None
            answer_reserve = min(max(1, max_new_tokens // 4), _ANSWER_RESERVE_CAP)
            available_tokens = max_new_tokens - answer_reserve

        if reasoning_max_tokens is not None:
            available_tokens = min(available_tokens, reasoning_max_tokens)

        # Too few tokens for the tier minimums: honor only an explicit budget.
        if available_tokens < 3:
            if reasoning_max_tokens is not None:
                return (available_tokens, available_tokens)
            return None

        scale = min(1.0, available_tokens / _EFFORT_FULL_BUDGET)
        low_min = min(max(1, int(32 * scale)), available_tokens - 2)
        low_max = min(max(low_min, int(64 * scale)), available_tokens - 2)
        medium_min = min(max(low_max + 1, int(128 * scale)), available_tokens - 1)
        # The xhigh/default minimum does not follow medium's (larger) ceiling.
        legacy_medium_max = min(max(medium_min, int(256 * scale)), available_tokens - 1)
        xhigh_min = min(max(legacy_medium_max + 1, int(384 * scale)), available_tokens)
        if reasoning_max_tokens is not None:
            xhigh_max = available_tokens
        else:
            xhigh_max = min(
                max(xhigh_min, int(_EFFORT_TOKEN_RANGES["xhigh"][1] * scale)),
                available_tokens,
            )
        medium_max = min(
            available_tokens,
            max(medium_min, int(_EFFORT_TOKEN_RANGES["medium"][1] * scale)),
        )
        return {
            "low": (low_min, low_max),
            "medium": (medium_min, medium_max),
            "xhigh": (xhigh_min, xhigh_max),
        }[reasoning_effort]
