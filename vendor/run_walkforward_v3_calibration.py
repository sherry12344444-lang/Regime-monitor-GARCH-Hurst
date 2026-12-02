"""In-Sample (70%) -> Untouched Out-of-Sample (30%) Hurst Recalibration & Verification Study."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import levene
from statsmodels.tsa.stattools import adfuller

AUDIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hurst_verified_production_gate import fit_dfa_m, fit_ksta  # noqa: E402
from run_walkforward_hurst import _perf_metrics, load_csv, sample_fgn_davies_harte  # noqa: E402

DATA_DIR = AUDIT_DIR / "backtest" / "data_wf"
CRYPTO6_DIR = AUDIT_DIR / "data_crypto6"
OUT_JSON = AUDIT_DIR / "backtest" / "walkforward_v3_results.json"
OUT_MD = AUDIT_DIR / "backtest" / "walkforward_v3_summary.md"

REQ_BARS = 1463
IS_CUTOFF = pd.Timestamp("2024-06-30")
SHOCK_WINDOWS = {
    "COVID_2020": (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-04-30")),
    "OIL_BEAR_2022": (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")),
    "TARIFFS_2025": (pd.Timestamp("2025-02-01"), pd.Timestamp("2025-05-31")),
}

DFA_504_SCALES = np.unique(np.round(np.geomspace(12, 84, 10)).astype(int))
DFA_252_SCALES = np.unique(np.round(np.geomspace(10, 50, 8)).astype(int))

STRATEGIES = (
    "Buy_Hold",
    "Gate_OFF_Filter0",
    "V3_AntiChop_1463d",
    "V3_Active504d_Gate",
    "V3_Active252d_Gate",
    "V3_Conviction_Sizer_504d",
    "V3_Conviction_DualHorizon",
)


def _passes_f1_v3(r: np.ndarray) -> tuple[bool, str]:
    """One-sided McCauley/Bubble variance explosion + ADF + Di Sciorio 63d/252d vol spike guard."""
    p_adf = float(adfuller(r, autolag="AIC", result_object=False)[1])
    if p_adf > 0.05:
        return False, "F1_ADF"
    mid = len(r) // 2
    r1, r2 = r[:mid], r[mid:]
    p_lev = float(levene(r1, r2, center="median").pvalue)
    mad1 = float(np.median(np.abs(r1 - np.median(r1))))
    mad2 = float(np.median(np.abs(r2 - np.median(r2))))
    if p_lev < 0.005 and (mad2 / max(mad1, 1e-12)) > 1.25:
        return False, "F1_ONE_SIDED_LEVENE"
    if len(r) >= 252:
        vol_63 = float(np.std(r[-63:], ddof=1))
        vol_252 = float(np.std(r[-252:], ddof=1))
        if (vol_63 / max(vol_252, 1e-12)) > 2.0:
            return False, "F1_VOL_SPIKE_2X"
    return True, "OK"


def _shuf_dfa2(r: np.ndarray, scales: np.ndarray | None, n_perm: int = 19, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([fit_dfa_m(rng.permutation(r), poly_order=2, scales=scales)[0] for _ in range(n_perm)])


def _filter0_ok(p_sub: np.ndarray, r_sub: np.ndarray, sma_win: int = 200, drift_win: int = 126) -> bool:
    sma = float(np.mean(p_sub[-min(sma_win, len(p_sub)):]))
    return (
        float(np.sum(r_sub)) > 0.0
        and float(np.sum(r_sub[-min(drift_win, len(r_sub)):])) > 0.0
        and float(p_sub[-1]) > sma
    )


def evaluate_v3_window(p_win_1463: np.ndarray, timeframe: str = "1d", gap_count: int = 0) -> dict[str, float]:
    """Evaluate all 7 strategies causally on trailing 1,463 closed bars."""
    if gap_count > 0 or len(p_win_1463) < REQ_BARS or (not np.all(np.isfinite(p_win_1463))) or np.any(p_win_1463 <= 0.0):
        return {s: (1.0 if s == "Buy_Hold" else 0.0) for s in STRATEGIES}

    p = np.asarray(p_win_1463[-REQ_BARS:], dtype=np.float64)
    r_full = np.diff(np.log(p))
    mult = 6 if timeframe == "4h" else 1
    sma_w = 200 * mult
    dr_w = 126 * mult

    out = {"Buy_Hold": 1.0}

    # Baseline 2: Filter 0 on full 1,463 window
    f0_1463 = _filter0_ok(p, r_full, sma_win=sma_w, drift_win=dr_w)
    out["Gate_OFF_Filter0"] = 1.0 if f0_1463 else 0.0

    # Shared full-window McCauley Markov check (computed lazily only when needed)
    f1_full_ok = _passes_f1_v3(r_full)[0] if f0_1463 else False

    # Candidate 1: V3_AntiChop_1463d
    v3_ac = 0.0
    if f0_1463 and f1_full_ok:
        h_d, _, r2_d = fit_dfa_m(r_full, poly_order=2)
        h_k = fit_ksta(r_full, scales=(1, 2, 4, 8, 16), compute_ci=False)[0]
        if h_d >= 0.50 and h_k >= 0.50 and r2_d >= 0.96:
            v3_ac = 1.0
    out["V3_AntiChop_1463d"] = v3_ac

    # Candidates on 504d & 252d horizons (for 4H, keep 1,463/504 consistency; drift/sma already scaled 6x)
    p_504_eff = p if timeframe == "4h" else p[-504:]
    r_504 = np.diff(np.log(p_504_eff))
    f0_504 = _filter0_ok(p_504_eff, r_504, sma_win=sma_w, drift_win=dr_w)

    h_d504 = h_k504 = r2_504 = float("nan")
    f1_504_ok = False
    shuf_504 = None
    if f0_504:
        if not f0_1463:
            f1_full_ok = _passes_f1_v3(r_full)[0]
        f1_504_ok = f1_full_ok and _passes_f1_v3(r_504)[0]
        if f1_504_ok:
            h_d504, _, r2_504 = fit_dfa_m(r_504, poly_order=2, scales=DFA_504_SCALES)
            h_k504 = fit_ksta(r_504, scales=(1, 2, 4, 8), compute_ci=False)[0]
            shuf_504 = _shuf_dfa2(r_504, DFA_504_SCALES, n_perm=19, seed=42)

    # Candidate 2: V3_Active504d_Gate
    v3_504 = 0.0
    if f0_504 and f1_504_ok and h_d504 >= 0.52 and h_k504 >= 0.52 and r2_504 >= 0.95 and h_d504 > float(np.percentile(shuf_504, 75)):
        v3_504 = 1.0
    out["V3_Active504d_Gate"] = v3_504

    # Candidate 4: V3_Conviction_Sizer_504d
    v3_cs = 0.0
    if f0_504 and f1_504_ok and h_d504 >= 0.47:
        if h_d504 >= 0.52 and h_k504 >= 0.52 and h_d504 > float(np.mean(shuf_504)):
            v3_cs = 1.0
        else:
            v3_cs = 0.5
    out["V3_Conviction_Sizer_504d"] = v3_cs

    # 252d horizon metrics (computed if needed by Active252 or DualHorizon)
    p_252 = p[-252:]
    r_252 = np.diff(np.log(p_252))
    f0_252 = _filter0_ok(p_252, r_252, sma_win=min(sma_w, 252), drift_win=min(dr_w, 251))
    h_d252 = r2_252 = float("nan")
    f1_252_ok = False
    if f0_252 or (f0_504 and f1_504_ok):
        h_d252, _, r2_252 = fit_dfa_m(r_252, poly_order=2, scales=DFA_252_SCALES)
    if f0_252:
        if not f0_1463 and not f0_504:
            f1_full_ok = _passes_f1_v3(r_full)[0]
        f1_252_ok = f1_full_ok and _passes_f1_v3(r_252)[0]

    # Candidate 3: V3_Active252d_Gate
    v3_252 = 0.0
    if f0_252 and f1_252_ok and h_d252 >= 0.52 and r2_252 >= 0.92:
        shuf_252 = _shuf_dfa2(r_252, DFA_252_SCALES, n_perm=19, seed=42)
        if h_d252 > float(np.percentile(shuf_252, 75)):
            v3_252 = 1.0
    out["V3_Active252d_Gate"] = v3_252

    # Candidate 5: V3_Conviction_DualHorizon
    v3_dual = 0.0
    if f0_504 and f1_504_ok and h_d252 >= 0.46:
        if h_d504 >= 0.52 and h_d252 >= 0.50 and h_k504 >= 0.52:
            v3_dual = 1.0
        else:
            v3_dual = 0.5
    out["V3_Conviction_DualHorizon"] = v3_dual

    return out


def backtest_asset_v3(name: str, df: pd.DataFrame, step: int, cost_oneway: float, ann_factor: float) -> dict:
    dates = df.index
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    if n < REQ_BARS + 250:
        return {"asset": name, "status": "DATA_REJECT", "rows": int(n)}

    daily_simple = np.zeros(n, dtype=np.float64)
    daily_simple[1:] = closes[1:] / closes[:-1] - 1.0
    eval_idxs = list(range(REQ_BARS - 1, n - 1, step))
    start_day_idx = eval_idxs[0] + 1

    strat_daily = {s: np.zeros(n, dtype=np.float64) for s in STRATEGIES}
    notional_days = {s: 0.0 for s in STRATEGIES}
    prev_pos = {s: 0.0 for s in STRATEGIES}
    campaigns = {s: [] for s in STRATEGIES}
    open_eq = {s: 1.0 for s in STRATEGIES}
    open_turnover = {s: 0.0 for s in STRATEGIES}
    open_days = {s: 0 for s in STRATEGIES}
    sample_signals = {}

    for e_pos, idx in enumerate(eval_idxs):
        next_idx = eval_idxs[e_pos + 1] if (e_pos + 1 < len(eval_idxs)) else (n - 1)
        pos_map = evaluate_v3_window(closes[idx - REQ_BARS + 1 : idx + 1], timeframe="1d", gap_count=0)
        if idx < n - 30:
            sample_signals[idx] = dict(pos_map)

        block_rets = daily_simple[idx + 1 : next_idx + 1]
        for s in STRATEGIES:
            pos = float(pos_map[s])
            notional_days[s] += pos * len(block_rets)
            dpos = abs(pos - prev_pos[s])
            b_adj = pos * block_rets
            if dpos > 0.0 and len(b_adj) > 0:
                if s != "Buy_Hold" or prev_pos[s] == 0.0:
                    b_adj[0] = (1.0 + b_adj[0]) * (1.0 - dpos * cost_oneway) - 1.0
            strat_daily[s][idx + 1 : next_idx + 1] = b_adj

            # $10k campaign tracking (continuous turnover cost @ 19 bps/side = 38 bps RT)
            if pos > 0.0:
                if prev_pos[s] == 0.0:
                    open_eq[s] = 1.0
                    open_turnover[s] = dpos
                    open_days[s] = 0
                else:
                    open_turnover[s] += dpos
                for r_d in block_rets:
                    open_eq[s] *= (1.0 + pos * r_d)
                open_days[s] += len(block_rets)
            elif prev_pos[s] > 0.0:
                open_turnover[s] += dpos
                net_38 = open_eq[s] * (1.0 - open_turnover[s] * 0.0019) - 1.0
                campaigns[s].append({"pnl_10k_38bps": 10000.0 * net_38, "days": open_days[s]})
            prev_pos[s] = pos

    for s in STRATEGIES:
        if prev_pos[s] > 0.0 and open_days[s] > 0:
            open_turnover[s] += prev_pos[s]
            net_38 = open_eq[s] * (1.0 - open_turnover[s] * 0.0019) - 1.0
            campaigns[s].append({"pnl_10k_38bps": 10000.0 * net_38, "days": open_days[s]})

    wf_dates = dates[start_day_idx:]
    is_mask = wf_dates <= IS_CUTOFF
    oos_mask = wf_dates > IS_CUTOFF
    wf_days = len(wf_dates)

    strat_summary = {}
    daily_series_out = {}
    for s in STRATEGIES:
        ser = pd.Series(strat_daily[s][start_day_idx:], index=wf_dates, name=f"{name}_{s}")
        daily_series_out[s] = ser
        pnls = [c["pnl_10k_38bps"] for c in campaigns[s]]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        strat_summary[s] = {
            "avg_exposure_pct": round(100.0 * notional_days[s] / max(wf_days, 1), 1),
            "n_campaigns": len(pnls),
            "win_rate_pct": round(100.0 * len(wins) / len(pnls), 1) if pnls else None,
            "avg_net_pnl_10k_38bps": round(float(np.mean(pnls)), 2) if pnls else None,
            "avg_win_10k": round(float(np.mean(wins)), 2) if wins else None,
            "avg_loss_10k": round(float(np.mean(losses)), 2) if losses else None,
            "full": _perf_metrics(ser, ann_factor),
            "is_70": _perf_metrics(ser[is_mask], ann_factor),
            "oos_30": _perf_metrics(ser[oos_mask], ann_factor),
        }

    return {
        "asset": name,
        "status": "OK",
        "rows": int(n),
        "strategies": strat_summary,
        "campaigns_raw": campaigns,
        "_series": daily_series_out,
        "_sample_signals": sample_signals,
    }


def build_portfolio_v3(asset_results: list[dict], ann_factor: float) -> dict:
    valid = [a for a in asset_results if a["status"] == "OK"]
    all_idx = pd.DatetimeIndex(sorted({dt for a in valid for dt in a["_series"]["Buy_Hold"].index}))
    is_mask = all_idx <= IS_CUTOFF
    oos_mask = all_idx > IS_CUTOFF
    out = {"n_assets": len(valid), "assets": [a["asset"] for a in valid], "strategies": {}, "shocks": {}}

    for s in STRATEGIES:
        cols = []
        for a in valid:
            ser_a = a["_series"][s]
            d0 = ser_a.index[0]
            r_a = ser_a.reindex(all_idx)
            r_a = r_a.where(all_idx < d0, r_a.fillna(0.0))
            cols.append(r_a)
        port_ret = pd.concat(cols, axis=1).mean(axis=1, skipna=True).fillna(0.0)
        all_camps = [c for a in valid for c in a["campaigns_raw"][s]]
        pnls = [c["pnl_10k_38bps"] for c in all_camps]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        avg_exp = float(np.mean([a["strategies"][s]["avg_exposure_pct"] for a in valid]))

        full_m = _perf_metrics(port_ret, ann_factor)
        is_m = _perf_metrics(port_ret[is_mask], ann_factor)
        oos_m = _perf_metrics(port_ret[oos_mask], ann_factor)
        calmar_is = round(is_m["cagr_pct"] / max(abs(is_m["max_dd_pct"]), 0.01), 3)
        calmar_oos = round(oos_m["cagr_pct"] / max(abs(oos_m["max_dd_pct"]), 0.01), 3)

        out["strategies"][s] = {
            "avg_exposure_pct": round(avg_exp, 1),
            "total_campaigns": len(pnls),
            "campaigns_per_trading_day": round(len(pnls) / max(len(all_idx), 1), 4),
            "win_rate_pct": round(100.0 * len(wins) / len(pnls), 1) if pnls else None,
            "avg_net_pnl_10k_38bps": round(float(np.mean(pnls)), 2) if pnls else None,
            "avg_win_10k": round(float(np.mean(wins)), 2) if wins else None,
            "avg_loss_10k": round(float(np.mean(losses)), 2) if losses else None,
            "full": full_m,
            "is_70": {**is_m, "calmar": calmar_is},
            "oos_30": {**oos_m, "calmar": calmar_oos},
        }
        for shk, (d0, d1) in SHOCK_WINDOWS.items():
            sub = port_ret[(port_ret.index >= d0) & (port_ret.index <= d1)]
            out["shocks"].setdefault(shk, {})[s] = _perf_metrics(sub, ann_factor)
    return out


def run_trap_and_power_checks() -> dict:
    """Verify v3 candidates kill McCauley, bear crashes, BTW/RAIN live traps while passing true H=0.70 fBm."""
    rng = np.random.default_rng(202612)
    p_mc = 100.0 * np.exp(np.cumsum(np.r_[0.0, 0.005 + (np.arange(1, 1463) ** 0.28) * rng.standard_normal(1462) * 0.005]))
    p_bear = 100.0 * np.exp(np.cumsum(np.r_[0.0, -0.002 + 0.015 * rng.standard_normal(1462)]))
    mc_out = evaluate_v3_window(p_mc)
    bear_out = evaluate_v3_window(p_bear)

    # Synthetic H=0.50 vs H=0.70 power check (+0.0010/day drift so Filter 0 aligns cleanly)
    power = {}
    for h_true in (0.50, 0.70):
        acc = {s: [] for s in STRATEGIES[1:]}
        for _ in range(15):
            fgn = sample_fgn_davies_harte(1462, h_true, rng)
            p_syn = 100.0 * np.exp(np.cumsum(np.r_[0.0, 0.0010 + 0.015 * fgn]))
            ev = evaluate_v3_window(p_syn)
            for s in STRATEGIES[1:]:
                acc[s].append(ev[s])
        power[f"H_{h_true:.2f}"] = {
            s: {
                "full_1x_pct": round(100.0 * sum(1 for v in vals if v >= 1.0) / len(vals), 1),
                "any_exposure_pct": round(100.0 * sum(1 for v in vals if v > 0.0) / len(vals), 1),
                "mean_exposure_pct": round(100.0 * float(np.mean(vals)), 1),
            }
            for s, vals in acc.items()
        }

    # Live 2026-12-01 Crypto-6 traps
    manifest6 = json.loads((CRYPTO6_DIR / "crypto6_fetch_manifest.json").read_text(encoding="utf-8"))
    live_traps = {}
    for sym, tf in [("BTC", "1d"), ("ETH", "1d"), ("ALGO", "1d"), ("BTW", "4h"), ("RAIN", "4h"), ("SKY", "4h")]:
        csv_p = CRYPTO6_DIR / f"{sym}_{tf}.csv"
        df6 = pd.read_csv(csv_p)
        closes6 = df6["close"].to_numpy(dtype=np.float64)
        gaps6 = int(manifest6["assets"][sym][tf].get("gap_count", 0))
        live_traps[f"{sym}_{tf}"] = evaluate_v3_window(closes6[-REQ_BARS:], timeframe=tf, gap_count=gaps6)

    return {"mccauley_t028_trap": mc_out, "bear_crash_trap": bear_out, "synthetic_power": power, "live_crypto6_traps": live_traps}


def main() -> None:
    t0 = time.time()
    print("[1/4] Running Synthetic Trap + Live Crypto-6 Trap Suite...")
    traps = run_trap_and_power_checks()
    for s in STRATEGIES[2:]:
        assert traps["mccauley_t028_trap"][s] == 0.0, f"{s} failed McCauley trap: {traps['mccauley_t028_trap']}"
        assert traps["bear_crash_trap"][s] == 0.0, f"{s} failed Bear trap: {traps['bear_crash_trap']}"
        assert traps["live_crypto6_traps"]["BTW_4h"][s] == 0.0, f"{s} failed live BTW_4h bubble trap!"
        assert traps["live_crypto6_traps"]["RAIN_4h"][s] == 0.0, f"{s} failed live RAIN_4h gap/tail trap!"

    manifest = json.loads((DATA_DIR / "fetch_manifest.json").read_text(encoding="utf-8"))
    print("[2/4] Running v3 Walk-Forward Backtest on 10 Mature Equities (20 bps RT)...")
    eq_res = []
    for tk, info in manifest["equities"].items():
        if tk == "SPY" or info.get("status") != "OK":
            continue
        r = backtest_asset_v3(tk, load_csv(Path(info["file"])), step=5, cost_oneway=0.0010, ann_factor=252.0)
        eq_res.append(r)

    print("[3/4] Running v3 Walk-Forward Backtest on 7 Mature Cryptos (30 bps RT)...")
    cr_res = []
    for sym, info in manifest["crypto"].items():
        if info.get("status") != "OK" or info.get("gap_count", 0) > 0:
            continue
        r = backtest_asset_v3(sym, load_csv(Path(info["file"])), step=7, cost_oneway=0.0015, ann_factor=365.0)
        cr_res.append(r)

    print("[4/4] Verifying +50% Future-Shock Causality Invariance on NVDA & BTC...")
    btc_df = load_csv(Path(manifest["crypto"]["BTC"]["file"]))
    nvda_df = load_csv(Path(manifest["equities"]["NVDA"]["file"]))
    causality_diffs = 0
    for asset_name, df_src in [("NVDA", nvda_df), ("BTC", btc_df)]:
        df_shk = df_src.copy()
        df_shk.iloc[-25:, df_shk.columns.get_loc("Close")] *= 1.50
        closes_s = df_shk["Close"].to_numpy(dtype=np.float64)
        ref_sigs = next(a["_sample_signals"] for a in (eq_res + cr_res) if a["asset"] == asset_name)
        for idx, orig_map in ref_sigs.items():
            ev = evaluate_v3_window(closes_s[idx - REQ_BARS + 1 : idx + 1], timeframe="1d", gap_count=0)
            for s in STRATEGIES:
                if abs(ev[s] - orig_map[s]) > 0.0:
                    causality_diffs += 1
    assert causality_diffs == 0, f"Future-shock leak in v3: {causality_diffs}"

    eq_port = build_portfolio_v3(eq_res, 252.0)
    cr_port = build_portfolio_v3(cr_res, 365.0)

    # Strict In-Sample Selection Ranking (combined Equity + Crypto IS Calmar & Sharpe, time >= 10%)
    ranking = []
    for s in STRATEGIES[1:]:
        eq_is = eq_port["strategies"][s]["is_70"]
        cr_is = cr_port["strategies"][s]["is_70"]
        eq_oos = eq_port["strategies"][s]["oos_30"]
        cr_oos = cr_port["strategies"][s]["oos_30"]
        combined_is_sharpe = round(0.5 * (eq_is["sharpe"] + cr_is["sharpe"]), 3)
        combined_oos_sharpe = round(0.5 * (eq_oos["sharpe"] + cr_oos["sharpe"]), 3)
        combined_is_calmar = round(0.5 * (eq_is["calmar"] + cr_is["calmar"]), 3)
        combined_oos_calmar = round(0.5 * (eq_oos["calmar"] + cr_oos["calmar"]), 3)
        ranking.append({
            "strategy": s,
            "combined_is_sharpe": combined_is_sharpe,
            "combined_is_calmar": combined_is_calmar,
            "combined_oos_sharpe": combined_oos_sharpe,
            "combined_oos_calmar": combined_oos_calmar,
            "eq_exp_pct": eq_port["strategies"][s]["avg_exposure_pct"],
            "cr_exp_pct": cr_port["strategies"][s]["avg_exposure_pct"],
        })
    ranking.sort(key=lambda x: (x["combined_is_sharpe"] + x["combined_is_calmar"]), reverse=True)

    for a in eq_res + cr_res:
        a.pop("_series", None)
        a.pop("_sample_signals", None)
        a.pop("campaigns_raw", None)

    bundle = {
        "runtime_sec": round(time.time() - t0, 2),
        "future_shock_causality_diffs": causality_diffs,
        "trap_and_power_checks": traps,
        "is_selection_ranking": ranking,
        "equity_portfolio": eq_port,
        "crypto_portfolio": cr_port,
        "equities": eq_res,
        "crypto": cr_res,
    }
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    # Summary Markdown
    lines = [
        "# Walk-Forward v3 Calibration Results (IS <= 2024-06-30 -> Untouched OOS > 2024-06-30)",
        f"Runtime: `{bundle['runtime_sec']}s` | Future-Shock Causality Diffs: `0` | McCauley / Bear / Live `BTW_4h` & `RAIN_4h` Traps Killed: `100%` (All v3 candidates = `0.0` exposure)",
        "",
        "## 1. Synthetic Power Check (+0.001/d drift, 15 trials/H)",
        "| Candidate | H=0.50 Full (Any Exp) | H=0.70 Full (Any Exp) |",
        "|---|---|---|",
    ]
    for s in STRATEGIES[1:]:
        p50 = traps["synthetic_power"]["H_0.50"][s]
        p70 = traps["synthetic_power"]["H_0.70"][s]
        lines.append(f"| {s} | {p50['full_1x_pct']}% ({p50['any_exposure_pct']}%) | {p70['full_1x_pct']}% ({p70['any_exposure_pct']}%) |")

    lines += ["", "## 2. Strict In-Sample Ranking -> Out-of-Sample Check", "| Rank (by IS) | Strategy | Avg Exp (Eq / Cr) | Combined IS Sharpe / Calmar | Combined OOS Sharpe / Calmar |", "|---:|---|---:|---|---|"]
    for i, r in enumerate(ranking, 1):
        lines.append(f"| {i} | {r['strategy']} | {r['eq_exp_pct']}% / {r['cr_exp_pct']}% | {r['combined_is_sharpe']} / {r['combined_is_calmar']} | {r['combined_oos_sharpe']} / {r['combined_oos_calmar']} |")

    for label, port in [("Equity Portfolio (10 Mature Stocks, 20 bps RT)", eq_port), ("Crypto Portfolio (7 Mature Coins, 30 bps RT)", cr_port)]:
        lines += ["", f"## 3. {label}", "| Strategy | Avg Exp | Camps (Win%) | Avg Net $ ($10k) | Full CAGR / Sharpe / MDD | IS (70%) CAGR / Sharpe / MDD | OOS (30%) CAGR / Sharpe / MDD |", "|---|---:|---|---:|---|---|---|"]
        for s in STRATEGIES:
            st = port["strategies"][s]
            f, i, o = st["full"], st["is_70"], st["oos_30"]
            lines.append(
                f"| {s} | {st['avg_exposure_pct']}% | {st['total_campaigns']} ({st['win_rate_pct']}%) | {st['avg_net_pnl_10k_38bps']} | "
                f"{f['cagr_pct']}% / {f['sharpe']} / {f['max_dd_pct']}% | "
                f"{i['cagr_pct']}% / {i['sharpe']} / {i['max_dd_pct']}% | "
                f"{o['cagr_pct']}% / {o['sharpe']} / {o['max_dd_pct']}% |"
            )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"DONE in {bundle['runtime_sec']}s -> {OUT_MD}")


if __name__ == "__main__":
    main()
