"""Regression controls for the operator's numeric release gates."""

import numpy as np
import pytest

import accept


def observation(value):
    rows = [(1, value)]
    result = dict(
        single=rows,
        mixed=rows,
        aligned=rows,
        first=rows,
        retry=rows,
        verify=np.zeros(2),
    )
    for order in (False, True):
        for tier in ("warm", "cold"):
            result[tier, order] = rows
    for endpoint in accept.ENDPOINTS:
        result[endpoint] = [{"token": np.exp(value)}]
    return result


def test_long_prefix_cannot_silently_use_base():
    stocks = [{False: observation(-1.0), True: observation(-1.0)} for _ in range(2)]
    candidates = [{False: observation(-1.0), True: observation(-2.0)} for _ in range(2)]
    for candidate in candidates:
        for tier in ("cold", "warm"):
            candidate[True][tier, False] = [(1, -1.0)]
    with pytest.raises(RuntimeError, match="outside matched noise"):
        accept.compare(stocks, candidates, observation(-2.0), [(1, -1.0)])


def test_unrelated_noise_cannot_hide_verify_error():
    stocks = [{False: observation(-1.0), True: observation(-1.0)} for _ in range(2)]
    stocks[1][True]["mixed"] = [(1, -1.2)]
    candidates = [{False: observation(-1.0), True: observation(-2.0)} for _ in range(2)]
    candidates[0][True]["verify"] = np.array([0.1, 0.1])
    with pytest.raises(RuntimeError, match="verify outside matched noise"):
        accept.compare(stocks, candidates, observation(-2.0), [(1, -1.0)])
