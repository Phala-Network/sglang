"""Regression controls for the operator's numeric release gates."""

import accept
import numpy as np
import pytest


def observation(value):
    rows = [(1, value)]
    result = dict(
        single=rows,
        directed=[(-1, value)],
        mixed=rows,
        aligned=rows,
        first=rows,
        retry=rows,
        verify={shape: np.zeros(2) for shape in accept.COMPOSITIONS},
    )
    for order in (False, True):
        for tier in ("warm", "cold"):
            result[tier, order] = rows
    for endpoint in accept.ENDPOINTS:
        result[endpoint] = [{"token": np.exp(value)}]
    return result


REFERENCE = {key: [(1, -2.0)] for key in ("single", "cold", "warm")}


@pytest.fixture
def runs():
    stocks = [{False: observation(-1.0), True: observation(-1.0)} for _ in range(2)]
    candidates = [{False: observation(-1.0), True: observation(-2.0)} for _ in range(2)]
    return stocks, candidates


def test_unrelated_noise_cannot_hide_verify_error(runs):
    stocks, candidates = runs
    stocks[1][True]["mixed"] = [(1, -1.2)]
    stocks[0][True]["verify"][16, 1] = np.array([0.3, 0.3])
    candidates[0][True]["verify"][7, 4] = np.array([0.1, 0.1])
    with pytest.raises(RuntimeError, match="verify outside matched noise"):
        accept.compare(*runs, REFERENCE)


def test_forced_direction(runs):
    accept.compare(*runs, REFERENCE)
    _, candidates = runs
    candidates[1][True]["directed"] = [(-1, -0.5)]
    with pytest.raises(RuntimeError, match="directed weak or reversed"):
        accept.compare(*runs, REFERENCE)


@pytest.mark.parametrize(
    "key,value,reason",
    [
        (("cold", False), -1.0, "weak or reversed"),
        ("single", -3.0, "adapter reference"),
        (("cold", False), -3.0, "adapter reference"),
        (("warm", True), -3.0, "adapter reference"),
    ],
)
def test_consistently_wrong_projection(runs, key, value, reason):
    _, candidates = runs
    for candidate in candidates:
        candidate[True][key] = [(1, value)]
    with pytest.raises(RuntimeError, match=reason):
        accept.compare(*runs, REFERENCE)


def test_scored_mixed_graph_deltas():
    before = {("mixed", "lora"): 9, ("mixed", "prefill"): 1}
    after = {("mixed", "lora"): 11, ("mixed", "prefill"): 2}
    accept.check_replays(before, after, "mixed")
    with pytest.raises(RuntimeError, match="missing target"):
        accept.check_replays(before, before, "mixed")
    with pytest.raises(RuntimeError, match="wrong decode"):
        accept.check_replays(before, {**after, ("mixed", "nolora"): 1}, "mixed")


def test_resolved_boot_and_draft_evidence():
    boots = []
    uid = accept.reference_id(
        dict(identity=dict(mode="lora", adapter="1" * 64), config_sha256="2" * 64)
    )
    info = dict(
        tp_size=8,
        speculative_algorithm="DFLASH",
        speculative_dflash_block_size=4,
        speculative_num_draft_tokens=4,
        internal_states=[dict(env_vars=dict(SGLANG_RAGGED_VERIFY_MODE="static"))],
        enable_hierarchical_cache=False,
        enable_lora=True,
        startup_time=dict(scheduler_e2e=123.1),
        lora_paths=[dict(lora_name="demo", lora_id=uid)],
    )
    accept.validate_boot(info, boots, "demo", uid)
    with pytest.raises(RuntimeError, match="reused"):
        accept.validate_boot(info, boots, "demo", uid)
    with pytest.raises(RuntimeError, match="adapter mismatch"):
        accept.validate_boot(info, [], "demo", "other")
    for change in [
        dict(tp_size=4),
        dict(enable_lora=False),
        dict(enable_hierarchical_cache=True),
        dict(speculative_algorithm=None),
        dict(speculative_num_draft_tokens=2),
        dict(
            internal_states=[dict(env_vars=dict(SGLANG_RAGGED_VERIFY_MODE="compact"))]
        ),
    ]:
        with pytest.raises(RuntimeError, match="configuration"):
            accept.validate_boot({**info, **change}, [], "demo", uid)
    accept.check_verify(dict(spec_verify_ct=2, spec_num_proposed_drafts=6))
    for steps, proposed in [(0, 0), (2, 4)]:
        with pytest.raises(RuntimeError, match="invalid DFLASH"):
            accept.check_verify(
                dict(spec_verify_ct=steps, spec_num_proposed_drafts=proposed)
            )
