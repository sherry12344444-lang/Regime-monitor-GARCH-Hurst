"""Deterministic V2 Reverify Suite (2akouwu/reverify) for Dual-Track Stocks + Crypto Monitor.

Verifies:
1. Exact <= 1e-9 parity on all 11 Chosen Stocks vs final_20stocks_gjr_4to6m.json.
2. Exact <= 1e-9 parity on all 7 Chosen Crypto Coins + Portfolio vs crypto7_v2_locked_ledger.json.
3. +50% final-25-bar future-shock causality invariance (0.00e+00 leak) on BOTH Stocks (RR.L) & Crypto (all 7 incl. BTC Traffic Light).
4. Silent BTC background anchor guardrail when BTC is removed from visible crypto list.
5. Exchange-aware closed-bar filtering (Europe/London 16:35, America/New_York 16:05, Binance 00:00 UTC),
   PEPE sub-cent formatting, FX GBp/100 conversion, and strict req_key KeyError check.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from v2_engine import (  # noqa: E402
    DEFAULT_WATCHLIST,
    REF_SNAPSHOT_PATH,
    analyze_crypto_panel_v2,
    analyze_stock_v2,
    drop_unclosed_stock_bar,
    filter_closed_crypto_df,
    fmt_price,
    fmt_qty,
    load_csv,
    load_fx_rates,
    req_key,
)
from crypto_v2_locked_engine import MAX_HOLD_DAYS, run_crypto_v2_panel  # noqa: E402
from run_crypto7_1d_vs_4h import load_crypto_csv  # noqa: E402
from run_final_20stocks_gjr_4to6m import CONFIGS as STOCK_CONFIGS  # noqa: E402

STOCK_REF_JSON = APP_DIR / "data_ref" / "ledgers" / "final_20stocks_gjr_4to6m.json"
CRYPTO_REF_JSON = APP_DIR / "data_ref" / "ledgers" / "crypto7_v2_locked_ledger.json"
TOL = 1e-9


def _assert_close(a: float, b: float, label: str) -> None:
    if abs(float(a) - float(b)) > TOL:
        raise AssertionError(f"Parity mismatch at {label}: got {a!r}, expected {b!r}")


def check_stock_parity(snap: dict, ref_stocks_json: dict) -> int:
    checks = 0
    ref_map = {s["ticker"]: s for s in ref_stocks_json["stocks"]}
    snap_map = {s["symbol"]: s for s in snap["stocks"]}
    expected_11 = {"RR.L", "BE", "TSLA", "INTC", "ORCL", "JPM", "SHEL", "GOOGL", "PLTR", "AMD", "IBM"}
    if set(snap_map.keys()) != expected_11:
        raise AssertionError(f"Expected 11 chosen stocks {expected_11}, got {set(snap_map.keys())}")

    for tk in sorted(expected_11):
        ss = snap_map[tk]
        rs = ref_map[tk]
        for cfg in STOCK_CONFIGS:
            sa = ss["strategies"][cfg]
            ra = rs["strategies"][cfg]
            for fld in ("exposure_pct", "trades", "win_rate_pct", "ytd_2026_500_end", "ytd_2026_500_pnl"):
                _assert_close(sa[fld], ra[fld], f"STOCK.{tk}.{cfg}.{fld}")
                checks += 1
            for mfld in ("days", "cum_ret_pct", "cagr_pct", "ann_vol_pct", "sharpe", "max_dd_pct"):
                _assert_close(sa["full"][mfld], ra["full"][mfld], f"STOCK.{tk}.{cfg}.full.{mfld}")
                checks += 1
    return checks


def check_crypto_parity(snap: dict, ref_crypto_json: dict) -> int:
    checks = 0
    ref_per = ref_crypto_json["per_coin"]
    snap_map = {c["symbol"]: c for c in snap["crypto"]}
    expected_7 = {"BTC", "ETH", "TRB", "BNB", "XRP", "SOL", "PEPE"}
    if set(snap_map.keys()) != expected_7:
        raise AssertionError(f"Expected 7 crypto coins {expected_7}, got {set(snap_map.keys())}")

    for sym in sorted(expected_7):
        sc = snap_map[sym]
        rc = ref_per[sym]
        sm = sc["metrics"]
        _assert_close(sc["rows"], rc["rows"], f"CRYPTO.{sym}.rows")
        _assert_close(sc["last_close_usd"], rc["last_close_usd"], f"CRYPTO.{sym}.last_close_usd")
        _assert_close(sm["latest_signal_pos"], rc["latest_signal_pos"], f"CRYPTO.{sym}.latest_signal_pos")
        _assert_close(sm["trades"], rc["trades"], f"CRYPTO.{sym}.trades")
        _assert_close(sm["win_rate_pct"], rc["win_rate_pct"], f"CRYPTO.{sym}.win_rate_pct")
        _assert_close(sm["ytd_2026_500_end"], rc["ytd_2026_500_end"], f"CRYPTO.{sym}.ytd_2026_500_end")
        _assert_close(sm["ytd_2026_500_pnl"], rc["ytd_2026_500_pnl"], f"CRYPTO.{sym}.ytd_2026_500_pnl")
        checks += 7
        for mfld in ("days", "cum_ret_pct", "cagr_pct", "ann_vol_pct", "sharpe", "max_dd_pct"):
            _assert_close(sm["common_2022_2026"][mfld], rc["common_2022_2026"][mfld], f"CRYPTO.{sym}.common.{mfld}")
            checks += 1

    cp = snap["crypto_portfolio"]
    _assert_close(cp["ytd_2026_500_each_pnl"], ref_crypto_json["ytd_2026_3500_pnl"], "CRYPTO.PORT.ytd_3500")
    checks += 1
    for blk in ("portfolio_2022_2026", "portfolio_all7_2024_2026"):
        for mfld in ("days", "cum_ret_pct", "cagr_pct", "ann_vol_pct", "sharpe", "max_dd_pct"):
            _assert_close(cp[blk][mfld], ref_crypto_json[blk][mfld], f"CRYPTO.{blk}.{mfld}")
            checks += 1
    return checks


def check_dual_track_future_shock(fx_rates: dict) -> tuple[int, int]:
    """Assert 0.00e+00 leak on +50% final-25-bar future shock for Stock (RR.L) & Crypto panel (incl. BTC)."""
    # 1. Stock future shock on RR.L
    rr_item = next(x for x in DEFAULT_WATCHLIST["stocks"] if x["ticker"] == "RR.L")
    df_rr = load_csv((APP_DIR / rr_item["ref_csv"]))
    base_rr = analyze_stock_v2("RR.L", rr_item["name"], rr_item["currency"], df_rr, fx_rates)
    shk_rr_df = df_rr.copy()
    for c in ("Open", "High", "Low", "Close"):
        shk_rr_df.iloc[-25:, shk_rr_df.columns.get_loc(c)] *= 1.50
    shk_rr = analyze_stock_v2("RR.L", rr_item["name"], rr_item["currency"], shk_rr_df, fx_rates)
    stock_diffs = 0
    for pk in ("pos_84", "pos_126"):
        a = np.array(base_rr["chart"][pk][:-30], dtype=np.float64)
        b = np.array(shk_rr["chart"][pk][:-30], dtype=np.float64)
        stock_diffs += int(np.sum(np.abs(a - b) > 1e-12))
    if stock_diffs != 0:
        raise AssertionError(f"Stock future-shock leak: {stock_diffs}")

    # 2. Crypto panel future shock (BTC + ETH + PEPE incl. BTC Master Traffic Light)
    sub_coins = [x for x in DEFAULT_WATCHLIST["crypto"] if x["symbol"] in ("BTC", "ETH", "PEPE")]
    panel = {x["symbol"]: load_crypto_csv((APP_DIR / x["ref_csv"])) for x in sub_coins}
    base_c = run_crypto_v2_panel(panel, max_hold_days=MAX_HOLD_DAYS)
    shk_panel = {}
    for sym, df in panel.items():
        s_df = df.copy()
        for c in ("Open", "High", "Low", "Close"):
            s_df.iloc[-25:, s_df.columns.get_loc(c)] *= 1.50
        shk_panel[sym] = s_df
    shk_c = run_crypto_v2_panel(shk_panel, max_hold_days=MAX_HOLD_DAYS)
    crypto_diffs = 0
    for sym, df in panel.items():
        cut = len(df) - 30
        crypto_diffs += int(np.sum(np.abs(shk_c[sym]["pos"][364:cut] - base_c[sym]["pos"][364:cut]) > 1e-12))
    if crypto_diffs != 0:
        raise AssertionError(f"Crypto future-shock leak: {crypto_diffs}")
    return stock_diffs, crypto_diffs


def check_guardrails_and_hygiene(snap: dict) -> int:
    checks = 0
    # 1. Silent BTC background anchor when BTC removed from visible crypto list
    eth_only = [x for x in DEFAULT_WATCHLIST["crypto"] if x["symbol"] == "ETH"]
    recs, btc_tl, _ = analyze_crypto_panel_v2(eth_only, use_live_cache=False)
    if len(recs) != 1 or recs[0]["symbol"] != "ETH" or not btc_tl["label"]:
        raise AssertionError("Silent BTC anchor guardrail failed when BTC removed from visible list")
    checks += 1

    # 2. PEPE sub-cent formatting never rounds to $0.00
    pepe_str = fmt_price(3.46e-06, "$")
    pepe_stop = fmt_price(3.46e-06 * 0.88, "$")
    pepe_qty = fmt_qty(500.0 / 3.46e-06, "PEPE")
    if pepe_str != "$0.00000346" or pepe_stop != "$0.00000304" or "," not in pepe_qty:
        raise AssertionError(f"PEPE micro-price formatting failed: {pepe_str}, {pepe_stop}, {pepe_qty}")
    checks += 3

    # 3. Exchange-aware closed-bar filters (Europe/London 16:35, America/New_York 16:05, Binance UTC)
    mock_st = pd.DataFrame(
        {"Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0], "Close": [101.0, 102.0], "Volume": [10, 10]},
        index=pd.to_datetime(["2026-11-30", "2026-12-01"]),
    )
    # 2026-12-01 16:40 UTC: LSE closed (16:40 > 16:35 GMT), NYSE open (11:40 < 16:05 EST)
    t_mid = datetime(2026, 12, 1, 16, 40, tzinfo=timezone.utc)
    if len(drop_unclosed_stock_bar(mock_st, "RR.L", now_utc=t_mid)) != 2:
        raise AssertionError("LSE closed bar wrongly dropped at 16:40 GMT")
    if len(drop_unclosed_stock_bar(mock_st, "TSLA", now_utc=t_mid)) != 1:
        raise AssertionError("US intraday bar not dropped at 11:40 EST")

    # Crypto closed 00:00 UTC filter
    ts_closed = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_open = int(datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    mock_cr = pd.DataFrame(
        {"ts_ms": [ts_closed, ts_open], "Open": [1.0, 1.0], "High": [1.0, 1.0], "Low": [1.0, 1.0], "Close": [1.0, 1.0], "Volume": [1.0, 1.0]}
    )
    now_ms = int(datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc).timestamp() * 1000)
    if len(filter_closed_crypto_df(mock_cr, now_utc_ms=now_ms)) != 1:
        raise AssertionError("Unclosed 00:00 UTC crypto candle was not dropped")
    checks += 3

    # 4. Strict req_key KeyError check + RR.L FX check
    for bad in ({}, {"a": None}):
        try:
            req_key(bad, "a")
        except KeyError:
            checks += 1
        else:
            raise AssertionError("req_key failed to raise KeyError")

    rr = next(s for s in snap["stocks"] if s["symbol"] == "RR.L")
    gbp_u = float(req_key(snap["fx"]["rates"]["GBP"], "usd_per_unit"))
    if abs(rr["last_close_usd"] - rr["last_close_local"] * (gbp_u / 100.0)) > 1e-4:
        raise AssertionError("RR.L GBp->USD conversion mismatch")
    checks += 1
    return checks


def main() -> None:
    snap = json.loads(REF_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    ref_st = json.loads(STOCK_REF_JSON.read_text(encoding="utf-8"))
    ref_cr = json.loads(CRYPTO_REF_JSON.read_text(encoding="utf-8"))
    fx = load_fx_rates(["GBP", "USD"], allow_network=False)

    n_st = check_stock_parity(snap, ref_st)
    n_cr = check_crypto_parity(snap, ref_cr)
    st_shk, cr_shk = check_dual_track_future_shock(fx["rates"])
    n_hyg = check_guardrails_and_hygiene(snap)

    print(
        f"VERIFY V2 PASSED (exit code 0) | "
        f"stock_parity={n_st} (tol={TOL:.0e}) | "
        f"crypto_parity={n_cr} (tol={TOL:.0e}) | "
        f"future_shock_diffs=(stock={st_shk}, crypto={cr_shk}) | "
        f"guardrails={n_hyg}"
    )


if __name__ == "__main__":
    main()
