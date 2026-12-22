"""Crash locations must not expose exception messages, values or custom names."""

import pytest

from sglang.srt.utils.framework_log_privacy import safe_exception_trace
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class SecretNamedError(Exception):
    pass


def _fail(value):
    raise SecretNamedError(value)


def _outer(value, mode):
    try:
        _fail(value)
    except SecretNamedError as error:
        if mode == "cause":
            raise ValueError(value) from error
        if mode == "suppressed":
            raise ValueError(value) from None
        raise ValueError(value)


@pytest.mark.parametrize("mode", ["cause", "context", "suppressed"])
def test_trace_locates_chain_without_content(mode):
    with pytest.raises(ValueError) as caught:
        _outer("private-prompt", mode)
    trace = safe_exception_trace(caught.value)
    assert trace.startswith("ValueError at ")
    assert "test_exception_trace.py:" in trace and " _outer" in trace
    assert (" _fail" in trace) == (mode != "suppressed")
    assert "private-prompt" not in trace and "SecretNamedError" not in trace


def test_trace_ends_on_a_cycle_and_bounds_depth():
    def recurse(n):
        if n:
            recurse(n - 1)
        raise KeyError("private-prompt")

    with pytest.raises(KeyError) as caught:
        recurse(50)
    first, second = caught.value, RuntimeError("private-prompt")
    first.__cause__, second.__cause__ = second, first
    trace = safe_exception_trace(first)
    assert trace.count(" recurse") == 12
    assert trace.endswith("RuntimeError at no traceback")
