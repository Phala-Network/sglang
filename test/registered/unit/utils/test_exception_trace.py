"""Crash locations must not expose exception messages, values or custom names."""

import pytest

from sglang.srt.utils import framework_log_privacy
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


@pytest.mark.parametrize(
    "filename", ["private-prompt.py", "/tmp/private-prompt\nx.py", "<private-prompt>"]
)
def test_trace_hides_generated_frames(filename):
    source = "def private_symbol():\n    raise ValueError('private-prompt')\n"
    for name in (__name__, "private_module"):
        scope = {"__name__": name}
        exec(compile(source, filename, "exec"), scope)
        with pytest.raises(RuntimeError) as caught:
            try:
                scope["private_symbol"]()
            except ValueError as error:
                group = ExceptionGroup("private-prompt", [error])
                raise RuntimeError("private-prompt") from group.exceptions[0]
        trace = safe_exception_trace(caught.value)
        assert "private" not in trace and "\n" not in trace
        assert trace.endswith("<unknown>")


@pytest.mark.parametrize("truth", ["raises", "false"])
def test_trace_does_not_evaluate_exceptions(truth):
    class Cause(ValueError):
        def __bool__(self):
            if truth == "raises":
                raise RuntimeError("private-prompt")
            return False

    error = RuntimeError("private-prompt")
    error.__cause__ = Cause("private-prompt")
    trace = safe_exception_trace(error)
    assert trace == (
        "RuntimeError at no traceback; caused by Exception at no traceback"
    )


def test_trace_failure_does_not_escape(monkeypatch):
    def broken(tb):
        raise RuntimeError("private-prompt")

    monkeypatch.setattr(framework_log_privacy, "_frame_location", broken)
    with pytest.raises(ValueError) as caught:
        _outer("private-prompt", "cause")
    assert safe_exception_trace(caught.value) == "trace unavailable"
