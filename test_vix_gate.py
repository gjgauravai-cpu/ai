"""Causality + behaviour tests for the VIX term-structure gate (agenda #2).

Runs on synthetic series only, so it needs no market-data access:
    python test_vix_gate.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import models
from config import EngineConfig

CFG = EngineConfig()
W, Q, MP = CFG.vix_ts_window, CFG.vix_ts_q, CFG.garch_min_obs


def _series(n: int = 1600, seed: int = 11) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-01", periods=n)
    v3 = pd.Series(20.0 + rng.normal(0, 2, n).cumsum() * 0.05, index=idx).clip(8, 60)
    v = (v3 * (0.90 + rng.normal(0, 0.06, n))).clip(5, 90)
    return v, v3


def test_range_and_warmup() -> None:
    v, v3 = _series()
    g = models.vix_term_gate(v, v3, W, Q, MP)
    assert g.min() >= 0.0 and g.max() <= 1.0, "gate must stay in [0, 1]"
    # first MP observations have no ranked history -> neutral
    assert (g.iloc[:MP] == 1.0).all(), "warmup must be neutral (1.0)"
    assert (g < 1.0).any(), "gate must bind somewhere on a stressed sample"
    print(f"[ok] range/warmup: binds on {(g < 1.0).mean():.1%} of days, "
          f"min multiplier {g.min():.3f}")


def test_truncation_causality() -> None:
    """Gate values up to T must not change when data after T is removed."""
    v, v3 = _series()
    full = models.vix_term_gate(v, v3, W, Q, MP)
    for cut in (900, 1200, 1500):
        t = v.index[cut]
        trunc = models.vix_term_gate(v.loc[:t], v3.loc[:t], W, Q, MP)
        a, b = full.loc[:t], trunc.loc[:t]
        assert a.index.equals(b.index)
        assert np.allclose(a.values, b.values), f"look-ahead detected at cut {cut}"
    print("[ok] truncation causality: past gate values independent of future data")


def test_future_shock_invisible() -> None:
    """A shock to the ratio on day k moves the gate on k+1, never on k or before."""
    v, v3 = _series()
    k = 1200
    base = models.vix_term_gate(v, v3, W, Q, MP)
    v2 = v.copy()
    v2.iloc[k] = v.iloc[k] * 3.0                       # violent backwardation on day k
    shocked = models.vix_term_gate(v2, v3, W, Q, MP)
    assert np.allclose(base.iloc[:k + 1].values, shocked.iloc[:k + 1].values), (
        "a day-k shock changed the gate on day k or earlier -> look-ahead")
    assert shocked.iloc[k + 1] < base.iloc[k + 1], (
        "a day-k backwardation shock must de-leverage on day k+1")
    print(f"[ok] shock timing: gate on k+1 falls {base.iloc[k+1]:.3f} -> "
          f"{shocked.iloc[k+1]:.3f}, days <= k untouched")


def test_threshold_is_not_hardcoded_one() -> None:
    """A sample whose ratio is ALWAYS < 1 must still de-leverage at its own tail."""
    rng = np.random.default_rng(5)
    n = 1600
    idx = pd.bdate_range("2008-01-01", periods=n)
    v3 = pd.Series(25.0, index=idx)
    v = pd.Series(25.0 * rng.uniform(0.60, 0.95, n), index=idx)   # ratio in [0.6, 0.95]
    g = models.vix_term_gate(v, v3, W, Q, MP)
    assert (v / v3).max() < 1.0, "fixture must stay in contango"
    assert (g < 1.0).any(), "a hardcoded 1.0 threshold would never bind here"
    print(f"[ok] relative threshold: binds on {(g < 1.0).mean():.1%} of days "
          f"with the ratio always below 1.0")


if __name__ == "__main__":
    test_range_and_warmup()
    test_truncation_causality()
    test_future_shock_invisible()
    test_threshold_is_not_hardcoded_one()
    print("\nALL VIX-GATE TESTS PASSED")
