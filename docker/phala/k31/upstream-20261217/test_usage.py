from sglang.srt.entrypoints.openai.kimi_k3_wire import KimiK3WireResponse


def test_choice_usage_limits_cached_tokens_to_visible_prompt():
    response = KimiK3WireResponse(created=0, tokenizer=None)
    for cached, expected in [(-1, 0), (2, 2), (8, 3)]:
        usage = response.choice_usage(
            prompt_tokens=3, completion_tokens=1, reasoning_tokens=0, cached_tokens=cached
        )
        assert usage["prompt_tokens_details"]["cached_tokens"] == expected
