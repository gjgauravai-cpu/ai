# Research Agenda (internal, pre-vetted backlog)

The monthly board works TOP-DOWN through this list when ideas.md has no
gate-worthy web idea. One item per month MAX. promote.py is the judge. Record
the verdict + date in the table below after testing. NEVER tune-to-pass.

## Untested candidates (ranked by a 13-agent review panel, Jun 2026)

| # | Candidate | Spec + causality warnings | Verdict |
|---|---|---|---|
| 1 | Drawdown-throttle overlay | Hysteretic tiers 1.0/0.7/0.5/0.0 on the base rule's SHIFTED equity-proxy drawdown; tiers -15/-30/-45%, 5pp hysteresis. Implemented as vol_target_har_live_dd (causality unit-tested). | **FAIL 2026-08-18** - real-data gate: Sharpe 0.404, CAGR 11.2%, maxDD -41.9%, but matched-null p=0.177 (timing not distinguishable from random de-risking); 7/8 checks passed, killed by the null test. DD-vs-CAGR trade only, no edge. |
| 2 | VIX term-structure gate | ^VIX/^VIX3M backwardation as soft de-leverage multiplier; causal rolling-quantile threshold (never a hardcoded 1.0); must show INCREMENTAL Calmar over regime_sma. Implemented as vol_target_har_live_vix + models.vix_term_gate (2 params: vix_ts_window=756, vix_ts_q=0.90; causality unit-tested in test_vix_gate.py). | **IMPLEMENTED - GATE NOT YET RUN 2026-12-01** - no Sharpe/p-value yet. Cloud board could not run promote.py: every market-data host is blocked for the session (yahoo/stooq/cboe all 403 at the egress proxy) and the CI dispatch of promote.yml was refused by the sandbox permission layer. Needs ONE owner-approved dispatch of promote.yml with strategy=vol_target_har_live_vix; the verdict replaces this cell. Still counts as this month's item - do NOT select a new candidate instead. |
| 3 | Markov-switching regime (Hamilton) | statsmodels MarkovRegression, 2-state, walk-forward refit; replaces 200-DMA as hold/cash. | UNTESTED |
| 4 | Fractional-Kelly ceiling | w = min(vol_target_w, kelly_cap) from slow EWMA drift / slow var; CEILING-ONLY (never increases exposure). | UNTESTED |
| 5 | CVaR throttle | scale = clip(cvar_budget/|trailing 63d 5% CVaR|, 0, 1), smooth clip; overlaps vol-target - must show incremental maxDD benefit. | UNTESTED |
| 6 | BOCPD changepoint floor | Adams-MacKay, hazard 1/250 fixed a priori, de-risk floor 0.5, standalone before any stacking. | UNTESTED |
| 7 | HARQ / realized-GARCH | ONLY if the weekly review flags HAR-vs-realized calibration bias > 15%. | GATED-ON-FLAG |

## REJECTED - do not retest without new data or a regime change
GJR-GARCH-t (p=0.165, worst of family) | IV-floored HAR (neutral after warmup fix)
| sector stat-arb MR (real signal, net Sharpe 0.01 at 2bps) | 9-asset dual momentum
(p=0.243, corr +0.66 to live sleeve) | any additional LETF sleeve (corr 0.83-0.93,
all failed matched-null) | intraday trading (session Sharpe 0.41 vs 0.96 overnight)
| 4-signal combiners / regime routers (overfit trap per panel).

## Board notes
- 2026-12-01: Monthly board. ideas.md still has ZERO rows (no web idea has ever
  been appended, and there is no scanner workflow in .github/workflows), so
  selection fell through to the top UNTESTED agenda item, #2. Implemented and
  causality-tested it (see the row above) but could NOT obtain the gate verdict:
  market data is unreachable from the cloud session and the promote.yml dispatch
  was denied. The implementation is pushed and ready; the gate run is the only
  outstanding step. Efficiency review: the weekly web scanner has produced
  nothing for >=2 months - recommend dropping it to quarterly (or retiring it)
  and verifying it is actually wired, since an empty backlog is indistinguishable
  from a dead scanner. Model routing (no model in the daily trade path, deep
  model monthly) still looks right.
- 2026-08-18: Cloud board implemented item #1 but was blocked (sandbox: all
  market-data hosts 403, repo write 403) AND found promote.py had been crashing
  since c343884 (gate.evaluate lacked additional_checks). Both fixed in this
  commit: gate.py now accepts additional_checks (walkforward + cost-stress
  checks active again), and the REAL gate was run locally with real data ->
  verdict recorded above. promote.yml added so future gate runs can be
  dispatched in CI, where market data IS reachable.

## Literature review: HFT / microstructure corpus (2026-08-20)

21 papers now in `agentic_trading/quant_library/` (LOB dynamics, Hawkes, market
impact, optimal execution, deep-LOB, SEC reports). Reviewed against CRITERIA.md
gate 2 (implementable HERE). **Verdict: the HFT/LOB branch is NOT implementable
in this account and the board should not spend cycles on it.** Reasons, concrete:

- DeepLOB / queue-reactive / Hawkes-microstructure / optimal market making all
  require Level-2 order-book data, sub-second execution, and shorting. This
  account has daily bars, T+1 cash settlement, long-only, fractional shares.
- Our own intraday test already settled the horizon question empirically:
  intraday session Sharpe 0.41 vs overnight 0.96, no intraday momentum
  (hourly autocorr -0.115), and ~1500 trades/yr of cost. See REJECTED list.
- Market-impact papers (Almgren-Chriss, Toth, Lillo, Donier) matter at size.
  At this account size the order is a rounding error - impact is ~0, so the
  optimal-execution machinery has nothing to optimise. Revisit only if capital
  grows enough that a single order moves the book (not remotely the case).

What the corpus DOES earn its place for: it explains the MECHANISM behind
findings we already made empirically (why high-turnover strategies die to costs;
why volatility clusters, which is what HAR already exploits). Education and
execution intuition, not a new edge.

Gate-testable candidates extracted (queued BELOW existing agenda items 2-6,
which have higher priors):
| 8 | Deep-RL daily position sizing (Zhang/Zohren/Roberts 1911.10107) | Their daily-frequency formulation is retail-feasible in principle. HIGH overfit risk (ML on ~6k daily obs); must clear matched-null AND walk-forward, and be compared against vol_target_har_live, not buy&hold. | UNTESTED - LOW PRIOR |

## Intraday / multi-trade-per-day test (2026-09-13) — REJECTED, all 9 variants

`intraday15.py` (in repo). TQQQ 15m/60d and 1h/730d, long-only, causal, 3bps and
5bps per crossing, matched-null (permute WHICH days trade, 500 draws). Strategies:
opening-range breakout (Zarattini-Aziz style), first-bar momentum, first-bar
reversal, VWAP reversion, overnight (daily + alt-day), 3-bar momentum multi
(<=5 RT/day), mean-reversion multi (<=5 RT/day), vs buy_hold and the live
daily_vol_target over the SAME windows.

Result: NOTHING beat daily_vol_target with p<0.05 at both cost levels. Best
challenger first_bar_momentum (1h): net Sharpe 0.56 vs 1.00 for the daily rule,
p=0.052. The multi-trade variants were NET NEGATIVE on both datasets (cost drag
15-21% of capital on the 730d window); overnight_daily earned 258% gross but paid
125% in costs. Cost, not signal, is the killer at retail spreads. Do not re-test
without Level-2 data + sub-bps execution, which this account will never have.

## YouTube-sourced strategies (2026-09-13) — mined 289 transcripts, REJECTED

Channels @moondevonyt (242 trading videos) + @LewisWJackson (47). Haiku pass
extracted 822 high-concreteness windows. Census: 98 = stop/TP settings only,
85 = crypto-perp liquidation/funding cascades (need exchange liquidation feeds,
perps, shorting: not tradable in an equity cash account), 44 = "LLM invents the
strategy" meta-content, remainder generic indicator talk. Headline claims
(2,399%, 977%, 875%, 7,547%) are leveraged crypto perps, self-reported,
in-sample.

The ONE concrete equity-applicable rule (Lewis: EMA21>50>200 + RSI14>50 +
MACD hist>0, long-only) implemented as `ema_confluence_live` and gated:
net Sharpe -0.11, CAGR -3.3%, maxDD -88.7%, p=0.963, 7/8 checks FAIL.
Worse than buy & hold. Trend-confluence family is now rejected three ways
(regime_sma, tsmom, ema_confluence). Do not mine retail trading YouTube again
without a specific, novel, equity-implementable rule in hand first.
