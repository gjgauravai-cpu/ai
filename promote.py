"""Research-to-production pipeline: backtest a strategy full-cycle, validate it
(matched-null), and run it through the promotion gate. PASS -> cleared to execute
(paper first); FAIL -> stays in research.

Usage:
    python promote.py vol_target_har_live
    python promote.py vol_target_gjr
This is the ONLY path to execution: nothing goes live without clearing the gate.
"""
from __future__ import annotations

import sys

import data
import gate
import validate
import walkforward
from config import EngineConfig
from run_synthetic import run_one

if __name__ == "__main__":
    name = (sys.argv[1] if len(sys.argv) > 1 else "vol_target_har_live")
    cfg = EngineConfig(start="1999-01-01")

    prices = data.load_prices(["QQQ", cfg.vix_symbol, cfg.vix3m_symbol], cfg.start, None)
    rf = data.risk_free_series(cfg.start, None, cfg.fallback_rf)
    vix = prices[cfg.vix_symbol]["close"] if cfg.vix_symbol in prices else None
    vix3m = prices[cfg.vix3m_symbol]["close"] if cfg.vix3m_symbol in prices else None

    print(f"Backtesting '{name}' full-cycle (synthetic 3x QQQ since 1999)...")
    # reference rules are reported for context only - the gate reads `name` alone
    refs = [s for s in ("buy_hold", "regime_sma", "vol_target_har_live")
            if s != name]
    r = run_one("QQQ", 3.0, prices["QQQ"], rf, cfg, [name] + refs, vix, vix3m)
    row = r["table"].loc[name]
    print("\nFULL-CYCLE TABLE (net of costs) - candidate vs reference rules")
    print(r["table"][["CAGR_net", "Sharpe_net", "MaxDD", "Calmar", "AvgExp",
                      "Turnover"]].to_string())

    print("Validating (matched-null, 400 rotations)...")
    mn = validate.matched_null(r["letf_ret"], r["weights"][name], r["spec"], cfg, rf,
                               n_rotations=400)
    _, _, oos_checks = walkforward.promotion_checks(
        r["letf_ret"], r["weights"][name], r["spec"], cfg, rf)

    verdict = gate.evaluate(
        name,
        net_sharpe=float(row["Sharpe_net"]),
        pvalue=float(mn["p_value"]),
        net_cagr=float(row["CAGR_net"]),
        maxdd=float(row["MaxDD"]),
        additional_checks=oos_checks,
    )
    print("\n" + gate.render(verdict))
