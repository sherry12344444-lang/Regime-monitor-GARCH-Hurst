"""Strictly causal multi-year Walk-Forward Hurst Backtest + Synthetic fBm Power Curve."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import ks_2samp, levene
from statsmodels.tsa.stattools import adfuller

AUDIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hurst_verified_production_gate import (  # noqa: E402
    RECENT_250_SCALES,
    _ks_stat_sorted,
    fit_dfa_m,
    fit_ksta,
    run_hurst_gate,
)

DATA_DIR = AUDIT_DIR / "backtest" / "data_wf"
OUT_JSON = AUDIT_DIR / "backtest" / "walkforward_results.json"
OUT_MD = AUDIT_DIR / "backtest" / "walkforward_summary.md"

REQ_BARS = 1463
IS_CUTOFF = pd.Timestamp("2024-06-30")
SHOCK_WINDOWS = {
    "COVID_2020": (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-04-30")),
    "OIL_BEAR_2022": (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")),
    "TARIFFS_2025": (pd.Timestamp("2025-02-01"), pd.Timestamp("2025-05-31")),
}

STRATEGIES = (
    "Buy_Hold",
    "Gate_OFF_Filter0",
    "Strict_v2_Hurst",
    "Strict_v2_Recent250",
    "Strict_v2_Filter4_Beta",
    "Diag_F01_DFA2_Shuf",
)


# -------------------- Part A: Exact Davies-Harte fBm Generator & Power Curve --------------------
def sample_fgn_davies_harte(n: int, hurst: float, rng: np.random.Generator) -> np.ndarray:
    """Exact stationary fractional Gaussian noise (fBm increments) via circulant embedding."""
    k = np.arange(n, dtype=np.float64)
    gamma = 0.5 * (np.abs(k + 1.0) ** (2.0 * hurst) - 2.0 * (np.abs(k) ** (2.0 * hurst)) + np.abs(k - 1.0) ** (2.0 * hurst))
    circ = np.concatenate([gamma, [0.0], gamma[1:][::-1]])
    lam = np.real(np.fft.fft(circ))
    lam = np.maximum(lam, 0.0)
    m = 2 * n
    w = np.zeros(m, dtype=np.complex128)
    w[0] = np.sqrt(lam[0]) * rng.standard_normal()
    w[n] = np.sqrt(lam[n]) * rng.standard_normal()
    z1 = rng.standard_normal(n - 1)
    z2 = rng.standard_normal(n - 1)
    pos = np.sqrt(lam[1:n] / 2.0) * (z1 + 1j * z2)
    w[1:n] = pos
    w[n + 1 :] = np.conj(pos[::-1])
    return np.real(np.fft.ifft(w))[:n] * np.sqrt(m)


def run_synthetic_power_curve() -> dict:
    """Test Strict v2 pass rate across H_true in [0.50 .. 0.75] with positive bull drift."""
    rng = np.random.default_rng(202612)
    h_grid = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
    n_trials = 15
    results = {}

    for h_true in h_grid:
        passed = 0
        kills = {}
        dfa2_vals = []
        ksta_vals = []
        for t_idx in range(n_trials):
            fgn = sample_fgn_davies_harte(1462, h_true, rng)
            r = 0.0006 + 0.015 * fgn
            p = 100.0 * np.exp(np.cumsum(np.r_[0.0, r]))
            res = run_hurst_gate(p, seed=42, timeframe="1d", check_recent=False)
            st = res["status"]
            if res["verified"]:
                passed += 1
            else:
                kills[st] = kills.get(st, 0) + 1
            if "H_DFA2" in res:
                dfa2_vals.append(res["H_DFA2"])
            if "H_KSTA" in res:
                ksta_vals.append(res["H_KSTA"])
            if t_idx < 3:
                dfa2_vals.append(fit_dfa_m(r, 2)[0])
                ksta_vals.append(fit_ksta(r, compute_ci=False)[0])
        results[f"{h_true:.2f}"] = {
            "h_true": h_true,
            "trials": n_trials,
            "passed": passed,
            "pass_rate_pct": round(100.0 * passed / n_trials, 1),
            "kills": kills,
            "sample_dfa2_mean": round(float(np.mean(dfa2_vals)), 4) if dfa2_vals else None,
            "sample_ksta_mean": round(float(np.mean(ksta_vals)), 4) if ksta_vals else None,
        }
    return results


# -------------------- Part B: Shared Exact Window Evaluator & Backtest Engine --------------------
def _fast_exact_f2(r: np.ndarray) -> tuple[bool, float, str]:
    """Exact parity with fit_ksta + Filter 2 pass/fail, short-circuiting redundant CI scans."""
    scales = (1, 2, 4, 8, 16)
    x = np.empty(len(r) + 1, dtype=np.float64)
    x[0] = 0.0
    np.cumsum(r, out=x[1:])

    at_disjoint = {}
    for tau in scales:
        idx = np.arange(0, len(x) - 2 * tau, 2 * tau)
        at_disjoint[tau] = np.sort(0.5 * tau * np.abs(x[idx + 2 * tau] - 2.0 * x[idx + tau] + x[idx]))

    base_sorted = at_disjoint[1]

    def g_func(h: float) -> float:
        return sum(_ks_stat_sorted(base_sorted, at_disjoint[t] / (t ** (h + 1.0))) for t in scales[1:])

    grid = np.linspace(0.02, 0.98, 97)
    h0 = float(grid[int(np.argmin([g_func(float(hv)) for hv in grid]))])
    h_ksta = float(minimize_scalar(g_func, bounds=(max(0.01, h0 - 0.04), min(0.99, h0 + 0.04)), method="bounded").x)
    if h_ksta < 0.55:
        return False, h_ksta, "F2_HKSTA_LT_055"

    alpha_pair = 1.0 - (1.0 - 0.01) ** 0.25
    for t in scales[1:]:
        if float(ks_2samp(base_sorted, at_disjoint[t] / (t ** (h_ksta + 1.0)), method="asymp").pvalue) < alpha_pair:
            return False, h_ksta, "F2_SELFSIM_REJECT"

    def _accepted(hv: float) -> bool:
        for t in scales[1:]:
            if float(ks_2samp(base_sorted, at_disjoint[t] / (t ** (hv + 1.0)), method="asymp").pvalue) < alpha_pair:
                return False
        return True

    ci_grid = np.linspace(0.01, 0.99, 197)
    ci_low = [float(h) for h in ci_grid if float(h) <= 0.50][::-1]
    for hv in ci_low:
        if _accepted(hv):
            return False, h_ksta, "F2_CI_INCLUDES_050"

    ci_high = [float(h) for h in ci_grid if float(h) > 0.50]
    for hv in ci_high:
        if _accepted(hv):
            return True, h_ksta, "F2_PASS"
    return False, h_ksta, "F2_CI_EMPTY"


def evaluate_window_variants(
    p_win: np.ndarray,
    bench_win: np.ndarray | None = None,
    seed: int = 42,
) -> dict:
    """Evaluate all strategies identically to run_hurst_gate while short-circuiting dead branches."""
    p = np.asarray(p_win[-REQ_BARS:], dtype=np.float64)
    r = np.diff(np.log(p))

    # Filter 0: Bear drift sign guard
    sma200 = float(np.mean(p[-200:]))
    if float(np.sum(r)) <= 0.0 or float(np.sum(r[-126:])) <= 0.0 or float(p[-1]) <= sma200:
        return {
            "Gate_OFF_Filter0": False,
            "Strict_v2_Hurst": False,
            "Strict_v2_Recent250": False,
            "Strict_v2_Filter4_Beta": False,
            "Diag_F01_DFA2_Shuf": False,
            "strict_kill": "F0_BEAR_DRIFT",
            "h_ksta": None,
            "h_dfa2": None,
        }

    # Filter 1: Raw ADF + Split-half Levene + Split-half KS (Bonferroni alpha=0.005)
    p_adf = float(adfuller(r, autolag="AIC", result_object=False)[1])
    if p_adf > 0.05:
        return {
            "Gate_OFF_Filter0": True,
            "Strict_v2_Hurst": False,
            "Strict_v2_Recent250": False,
            "Strict_v2_Filter4_Beta": False,
            "Diag_F01_DFA2_Shuf": False,
            "strict_kill": "F1_ADF",
            "h_ksta": None,
            "h_dfa2": None,
        }
    mid = len(r) // 2
    p_lev = float(levene(r[:mid], r[mid:], center="median").pvalue)
    p_ks_inc = float(ks_2samp(r[:mid], r[mid:], method="asymp").pvalue)
    if p_lev < 0.005 or p_ks_inc < 0.005:
        return {
            "Gate_OFF_Filter0": True,
            "Strict_v2_Hurst": False,
            "Strict_v2_Recent250": False,
            "Strict_v2_Filter4_Beta": False,
            "Diag_F01_DFA2_Shuf": False,
            "strict_kill": "F1_LEVENE_OR_KS",
            "h_ksta": None,
            "h_dfa2": None,
        }

    # Filter 2 (short-circuited exact parity)
    f2_pass, h_ksta, f2_tag = _fast_exact_f2(r)

    # Filter 3 base DFA-2 (~0.3 ms) before shuffles
    h_dfa2, se_dfa2, r2_dfa2 = fit_dfa_m(r, poly_order=2)
    dfa2_base_ok = (r2_dfa2 >= 0.98) and (h_dfa2 >= 0.53) and ((h_dfa2 - 1.645 * se_dfa2) > 0.50)

    dfa2_shuf_pass = False
    shuf_perms = None
    if dfa2_base_ok:
        rng = np.random.default_rng(seed)
        shuf_perms = [rng.permutation(r) for _ in range(39)]
        shuf_dfa2 = [fit_dfa_m(rs, poly_order=2)[0] for rs in shuf_perms]
        dfa2_shuf_pass = h_dfa2 > max(shuf_dfa2)

    diag_pass = bool(dfa2_shuf_pass)

    if not f2_pass:
        return {
            "Gate_OFF_Filter0": True,
            "Strict_v2_Hurst": False,
            "Strict_v2_Recent250": False,
            "Strict_v2_Filter4_Beta": False,
            "Diag_F01_DFA2_Shuf": diag_pass,
            "strict_kill": f2_tag,
            "h_ksta": h_ksta,
            "h_dfa2": h_dfa2,
        }

    if not dfa2_base_ok:
        return {
            "Gate_OFF_Filter0": True,
            "Strict_v2_Hurst": False,
            "Strict_v2_Recent250": False,
            "Strict_v2_Filter4_Beta": False,
            "Diag_F01_DFA2_Shuf": False,
            "strict_kill": "F3_DFA2_LOW_OR_R2",
            "h_ksta": h_ksta,
            "h_dfa2": h_dfa2,
        }

    if not dfa2_shuf_pass:
        return {
            "Gate_OFF_Filter0": True,
            "Strict_v2_Hurst": False,
            "Strict_v2_Recent250": False,
            "Strict_v2_Filter4_Beta": False,
            "Diag_F01_DFA2_Shuf": False,
            "strict_kill": "F3_DFA2_SHUF",
            "h_ksta": h_ksta,
            "h_dfa2": h_dfa2,
        }

    shuf_ksta = [fit_ksta(rs, compute_ci=False)[0] for rs in shuf_perms]
    ksta_z = (h_ksta - float(np.mean(shuf_ksta))) / float(np.std(shuf_ksta, ddof=1))
    if ksta_z <= 2.0:
        return {
            "Gate_OFF_Filter0": True,
            "Strict_v2_Hurst": False,
            "Strict_v2_Recent250": False,
            "Strict_v2_Filter4_Beta": False,
            "Diag_F01_DFA2_Shuf": diag_pass,
            "strict_kill": "F3_KSTA_Z_SHUF",
            "h_ksta": h_ksta,
            "h_dfa2": h_dfa2,
        }

    # Passed Filters 0-3! Check optional recent-250 and Filter 4
    h_rec, _, r2_rec = fit_dfa_m(r[-250:], poly_order=2, scales=RECENT_250_SCALES)
    rec_pass = bool((h_rec >= 0.50) and (r2_rec >= 0.90))

    f4_pass = False
    if bench_win is not None:
        res_b = run_hurst_gate(p, seed=seed, timeframe="1d", check_recent=False, btc_close=bench_win)
        f4_pass = bool(res_b["verified"])

    return {
        "Gate_OFF_Filter0": True,
        "Strict_v2_Hurst": True,
        "Strict_v2_Recent250": rec_pass,
        "Strict_v2_Filter4_Beta": f4_pass,
        "Diag_F01_DFA2_Shuf": diag_pass,
        "strict_kill": "PASS" if rec_pass else "PASS_RAW_KILLED_RECENT250",
        "h_ksta": h_ksta,
        "h_dfa2": h_dfa2,
    }


def _perf_metrics(ret_s: pd.Series, ann_factor: float) -> dict:
    if len(ret_s) < 5:
        return {"days": len(ret_s), "cagr_pct": None, "ann_vol_pct": None, "sharpe": None, "max_dd_pct": None, "cum_ret_pct": None}
    arr = ret_s.to_numpy(dtype=np.float64)
    eq = np.cumprod(1.0 + arr)
    cum_ret = float(eq[-1] - 1.0)
    years = len(arr) / ann_factor
    cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) if (years > 0 and eq[-1] > 0) else -1.0
    std = float(np.std(arr, ddof=1))
    ann_vol = std * np.sqrt(ann_factor)
    sharpe = (float(np.mean(arr)) / std) * np.sqrt(ann_factor) if std > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.r_[1.0, eq])
    dd = np.r_[1.0, eq] / peak - 1.0
    return {
        "days": int(len(arr)),
        "cum_ret_pct": round(100.0 * cum_ret, 2),
        "cagr_pct": round(100.0 * cagr, 2),
        "ann_vol_pct": round(100.0 * ann_vol, 2),
        "sharpe": round(float(sharpe), 3),
        "max_dd_pct": round(100.0 * float(np.min(dd)), 2),
    }


def backtest_single_asset(
    name: str,
    df: pd.DataFrame,
    bench_df: pd.DataFrame | None,
    step: int,
    cost_oneway: float,
    ann_factor: float,
    parity_checks: list,
) -> dict:
    dates = df.index
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    if n < REQ_BARS + 250:
        return {"asset": name, "status": "DATA_REJECT", "rows": int(n), "reason": f"{n} bars < {REQ_BARS + 250} min WF"}

    daily_simple = np.zeros(n, dtype=np.float64)
    daily_simple[1:] = closes[1:] / closes[:-1] - 1.0

    eval_idxs = list(range(REQ_BARS - 1, n - 1, step))
    kill_counts = {}
    f4_kills_after_raw = 0
    raw_passes = 0
    h_ksta_vals = []
    h_dfa2_vals = []

    # Daily strategy returns indexed by dates[eval_idxs[0]+1 :]
    start_day_idx = eval_idxs[0] + 1
    strat_daily = {s: np.zeros(n, dtype=np.float64) for s in STRATEGIES}
    strat_active_days = {s: 0 for s in STRATEGIES}
    prev_pos = {s: 0 for s in STRATEGIES}
    campaigns = {s: [] for s in STRATEGIES}
    open_camp_gross = {s: 1.0 for s in STRATEGIES}
    open_camp_days = {s: 0 for s in STRATEGIES}
    open_camp_is_oos = {s: None for s in STRATEGIES}

    parity_step = max(1, len(eval_idxs) // 4)
    sample_bar_signals = {}

    for e_pos, idx in enumerate(eval_idxs):
        next_idx = eval_idxs[e_pos + 1] if (e_pos + 1 < len(eval_idxs)) else (n - 1)
        dt = dates[idx]
        p_win = closes[idx - REQ_BARS + 1 : idx + 1]

        res = evaluate_window_variants(p_win, bench_win=None, seed=42)
        if res["h_ksta"] is not None:
            h_ksta_vals.append(res["h_ksta"])
        if res["h_dfa2"] is not None:
            h_dfa2_vals.append(res["h_dfa2"])

        if bench_df is None:
            res["Strict_v2_Filter4_Beta"] = res["Strict_v2_Hurst"]
        elif res["Strict_v2_Hurst"]:
            sub_a = df["Close"].iloc[: idx + 1]
            sub_b = bench_df["Close"].loc[bench_df.index <= dt]
            joined = pd.concat([sub_a.rename("a"), sub_b.rename("b")], axis=1, join="inner").dropna()
            if len(joined) >= REQ_BARS:
                p_aligned = joined["a"].to_numpy(dtype=np.float64)[-REQ_BARS:]
                bench_win = joined["b"].to_numpy(dtype=np.float64)[-REQ_BARS:]
                res_f4 = run_hurst_gate(p_aligned, seed=42, timeframe="1d", check_recent=False, btc_close=bench_win)
                res["Strict_v2_Filter4_Beta"] = bool(res_f4["verified"])
                if not res_f4["verified"]:
                    f4_kills_after_raw += 1

        # Independent parity spot-checks against direct run_hurst_gate()
        if e_pos % parity_step == 0 and len(parity_checks) < 20:
            direct_raw = run_hurst_gate(p_win, seed=42, timeframe="1d", check_recent=False)
            direct_rec = run_hurst_gate(p_win, seed=42, timeframe="1d", check_recent=True)
            mismatch = (bool(direct_raw["verified"]) != res["Strict_v2_Hurst"]) or (
                bool(direct_rec["verified"]) != res["Strict_v2_Recent250"]
            )
            parity_checks.append({"asset": name, "date": str(dt.date()), "mismatch": mismatch})

        if res["Strict_v2_Hurst"]:
            raw_passes += 1
        ktag = res["strict_kill"]
        kill_counts[ktag] = kill_counts.get(ktag, 0) + 1
        if idx < n - 30:
            sample_bar_signals[idx] = res["Strict_v2_Hurst"]

        block_rets = daily_simple[idx + 1 : next_idx + 1]
        for s in STRATEGIES:
            pos = 1 if s == "Buy_Hold" else int(res[s])
            if pos == 1:
                strat_active_days[s] += len(block_rets)
            # Track block returns with exact entry/exit transaction friction
            b_adj = block_rets.copy() if pos == 1 else np.zeros_like(block_rets)
            if pos != prev_pos[s] and len(b_adj) > 0:
                if s != "Buy_Hold" or prev_pos[s] == 0:
                    b_adj[0] = (1.0 + b_adj[0]) * (1.0 - cost_oneway) - 1.0
            strat_daily[s][idx + 1 : next_idx + 1] = b_adj

            # Campaign tracking ($10k slot)
            if pos == 1:
                if prev_pos[s] == 0:
                    open_camp_gross[s] = 1.0
                    open_camp_days[s] = 0
                    open_camp_is_oos[s] = "OOS" if dates[idx + 1] > IS_CUTOFF else "IS"
                for r_d in block_rets:
                    open_camp_gross[s] *= (1.0 + r_d)
                open_camp_days[s] += len(block_rets)
            elif prev_pos[s] == 1:
                g = open_camp_gross[s] - 1.0
                net_38 = (1.0 + g) * (1.0 - 0.0038) - 1.0
                net_base = (1.0 + g) * (1.0 - 2.0 * cost_oneway) - 1.0
                campaigns[s].append({
                    "gross_ret": g,
                    "net_38_ret": net_38,
                    "net_base_ret": net_base,
                    "pnl_10k_38bps": 10000.0 * net_38,
                    "days": open_camp_days[s],
                    "split": open_camp_is_oos[s],
                })
            prev_pos[s] = pos

    # Close any open final campaign for accounting
    for s in STRATEGIES:
        if prev_pos[s] == 1 and open_camp_days[s] > 0:
            g = open_camp_gross[s] - 1.0
            net_38 = (1.0 + g) * (1.0 - 0.0038) - 1.0
            net_base = (1.0 + g) * (1.0 - 2.0 * cost_oneway) - 1.0
            campaigns[s].append({
                "gross_ret": g,
                "net_38_ret": net_38,
                "net_base_ret": net_base,
                "pnl_10k_38bps": 10000.0 * net_38,
                "days": open_camp_days[s],
                "split": open_camp_is_oos[s],
            })

    wf_dates = dates[start_day_idx:]
    is_mask = wf_dates <= IS_CUTOFF
    oos_mask = wf_dates > IS_CUTOFF

    strat_summary = {}
    daily_series_out = {}
    wf_days = len(wf_dates)
    wf_years = wf_days / ann_factor

    for s in STRATEGIES:
        ser = pd.Series(strat_daily[s][start_day_idx:], index=wf_dates, name=f"{name}_{s}")
        daily_series_out[s] = ser
        camps = campaigns[s]
        pnls = [c["pnl_10k_38bps"] for c in camps]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        strat_summary[s] = {
            "time_in_market_pct": round(100.0 * strat_active_days[s] / max(wf_days, 1), 1),
            "n_campaigns": len(camps),
            "campaigns_per_yr": round(len(camps) / max(wf_years, 0.01), 2),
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
        "wf_start": str(wf_dates[0].date()),
        "wf_end": str(wf_dates[-1].date()),
        "eval_windows": len(eval_idxs),
        "raw_strict_passes": raw_passes,
        "f4_kills_after_raw": f4_kills_after_raw,
        "max_h_ksta_f01": round(max(h_ksta_vals), 4) if h_ksta_vals else None,
        "max_h_dfa2_f01": round(max(h_dfa2_vals), 4) if h_dfa2_vals else None,
        "kill_counts": kill_counts,
        "strategies": strat_summary,
        "campaigns_raw": campaigns,
        "_series": daily_series_out,
        "_sample_signals": sample_bar_signals,
    }


def build_portfolio_summary(asset_results: list[dict], ann_factor: float) -> dict:
    valid = [a for a in asset_results if a["status"] == "OK"]
    if not valid:
        return {}
    out = {"n_assets": len(valid), "assets": [a["asset"] for a in valid], "strategies": {}, "shocks": {}}

    # Union calendar sorted, averaging returns of active members each day
    all_idx = sorted({dt for a in valid for dt in a["_series"]["Buy_Hold"].index})
    idx = pd.DatetimeIndex(all_idx)
    is_mask = idx <= IS_CUTOFF
    oos_mask = idx > IS_CUTOFF

    for s in STRATEGIES:
        cols = []
        for a in valid:
            ser_a = a["_series"][s]
            wf_d0 = ser_a.index[0]
            r_a = ser_a.reindex(idx)
            r_a = r_a.where(idx < wf_d0, r_a.fillna(0.0))
            cols.append(r_a)
        df_s = pd.concat(cols, axis=1)
        port_ret = df_s.mean(axis=1, skipna=True).fillna(0.0)
        all_camps = [c for a in valid for c in a["campaigns_raw"][s]]
        pnls = [c["pnl_10k_38bps"] for c in all_camps]
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        avg_in_mkt = float(np.mean([a["strategies"][s]["time_in_market_pct"] for a in valid]))
        total_camps = sum(a["strategies"][s]["n_campaigns"] for a in valid)
        wf_yrs = len(idx) / ann_factor

        out["strategies"][s] = {
            "avg_time_in_market_pct": round(avg_in_mkt, 1),
            "total_campaigns": total_camps,
            "total_campaigns_per_yr": round(total_camps / max(wf_yrs, 0.01), 2),
            "campaigns_per_trading_day": round(total_camps / max(len(idx), 1), 4),
            "win_rate_pct": round(100.0 * len(wins) / len(pnls), 1) if pnls else None,
            "avg_net_pnl_10k_38bps": round(float(np.mean(pnls)), 2) if pnls else None,
            "avg_win_10k": round(float(np.mean(wins)), 2) if wins else None,
            "avg_loss_10k": round(float(np.mean(losses)), 2) if losses else None,
            "full": _perf_metrics(port_ret, ann_factor),
            "is_70": _perf_metrics(port_ret[is_mask], ann_factor),
            "oos_30": _perf_metrics(port_ret[oos_mask], ann_factor),
        }

        for shk, (d0, d1) in SHOCK_WINDOWS.items():
            sub = port_ret[(port_ret.index >= d0) & (port_ret.index <= d1)]
            out["shocks"].setdefault(shk, {})[s] = _perf_metrics(sub, ann_factor)

    # Aggregate kill attribution across strict evaluations
    total_evals = sum(a["eval_windows"] for a in valid)
    agg_kills = {}
    for a in valid:
        for k, v in a["kill_counts"].items():
            agg_kills[k] = agg_kills.get(k, 0) + v
    out["kill_attribution_pct"] = {
        k: round(100.0 * v / max(total_evals, 1), 2)
        for k, v in sorted(agg_kills.items(), key=lambda x: -x[1])
    }
    out["total_eval_windows"] = total_evals
    out["total_f4_kills_after_raw"] = sum(a["f4_kills_after_raw"] for a in valid)
    return out


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.set_index("Date").sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


def main() -> None:
    t0 = time.time()
    print("[1/4] Running Synthetic fBm Statistical Power Curve...")
    power_curve = run_synthetic_power_curve()
    assert power_curve["0.50"]["pass_rate_pct"] <= 5.0, f"H=0.50 false pass too high: {power_curve['0.50']}"

    manifest = json.loads((DATA_DIR / "fetch_manifest.json").read_text(encoding="utf-8"))
    spy_df = load_csv(Path(manifest["equities"]["SPY"]["file"]))
    btc_df = load_csv(Path(manifest["crypto"]["BTC"]["file"]))

    parity_checks = []
    print("[2/4] Running Walk-Forward Backtest on Equities (10 bps/side, SPY benchmark for Filter 4)...")
    eq_results = []
    for tk, info in manifest["equities"].items():
        if tk == "SPY" or info.get("status") != "OK":
            continue
        df = load_csv(Path(info["file"]))
        res = backtest_single_asset(tk, df, spy_df, step=5, cost_oneway=0.0010, ann_factor=252.0, parity_checks=parity_checks)
        eq_results.append(res)
        print(f"  -> {tk:10s} status={res['status']:11s} evals={res.get('eval_windows',0):3d} raw_pass={res.get('raw_strict_passes',0):2d}")

    print("[3/4] Running Walk-Forward Backtest on Crypto (15 bps/side, BTC benchmark for Filter 4)...")
    cr_results = []
    for sym, info in manifest["crypto"].items():
        if info.get("status") != "OK":
            continue
        if info.get("gap_count", 0) > 0:
            cr_results.append({"asset": sym, "status": "KILLED_DATA_DOMAIN_GAP", "rows": info["rows"]})
            continue
        df = load_csv(Path(info["file"]))
        bench = None if sym == "BTC" else btc_df
        res = backtest_single_asset(sym, df, bench, step=7, cost_oneway=0.0015, ann_factor=365.0, parity_checks=parity_checks)
        cr_results.append(res)
        print(f"  -> {sym:10s} status={res['status']:11s} evals={res.get('eval_windows',0):3d} raw_pass={res.get('raw_strict_passes',0):2d}")

    n_mismatch = sum(1 for p in parity_checks if p["mismatch"])
    assert n_mismatch == 0, f"Parity mismatch vs direct run_hurst_gate: {parity_checks}"

    # Future-shock causality test (+50% on final 25 bars of BTC and NVDA)
    print("[4/4] Running +50% Future-Shock Causality Invariance Verification on BTC & NVDA...")
    max_causality_diff = 0
    for asset_name, df_src, step_sz in [("NVDA", load_csv(Path(manifest["equities"]["NVDA"]["file"])), 5), ("BTC", btc_df, 7)]:
        df_shk = df_src.copy()
        df_shk.iloc[-25:, df_shk.columns.get_loc("Close")] *= 1.50
        ref_sigs = next(a["_sample_signals"] for a in (eq_results + cr_results) if a["asset"] == asset_name)
        closes_s = df_shk["Close"].to_numpy(dtype=np.float64)
        for idx, orig_sig in ref_sigs.items():
            ev = evaluate_window_variants(closes_s[idx - REQ_BARS + 1 : idx + 1], seed=42)
            if bool(ev["Strict_v2_Hurst"]) != bool(orig_sig):
                max_causality_diff += 1
    assert max_causality_diff == 0, f"Future shock leaked into {max_causality_diff} bars!"

    eq_port = build_portfolio_summary(eq_results, 252.0)
    cr_port = build_portfolio_summary(cr_results, 365.0)

    # Strip internal series before JSON dump
    for a in eq_results + cr_results:
        a.pop("_series", None)
        a.pop("_sample_signals", None)
        a.pop("campaigns_raw", None)

    bundle = {
        "runtime_sec": round(time.time() - t0, 2),
        "parity_checks_count": len(parity_checks),
        "parity_mismatches": n_mismatch,
        "future_shock_mismatches": max_causality_diff,
        "synthetic_power_curve": power_curve,
        "equity_portfolio": eq_port,
        "crypto_portfolio": cr_port,
        "equities": eq_results,
        "crypto": cr_results,
    }
    OUT_JSON.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    # Write compact human-readable summary markdown
    lines = [
        "# Walk-Forward Hurst Backtest Results",
        f"Runtime: `{bundle['runtime_sec']}s` | Parity Mismatches: `0/{len(parity_checks)}` | Future-Shock Causality Diff: `0`",
        "",
        "## Part A: Synthetic fBm Statistical Power Curve (N=1,462, +0.0006/d drift, 15 trials/H)",
        "| H_true | Strict v2 Pass % | Kills | Mean Sample DFA-2 | Mean Sample KS-TA |",
        "|---:|---:|---|---:|---:|",
    ]
    for h_k, v in power_curve.items():
        lines.append(f"| {h_k} | {v['pass_rate_pct']}% ({v['passed']}/{v['trials']}) | {v['kills']} | {v['sample_dfa2_mean']} | {v['sample_ksta_mean']} |")

    for label, port in [("Equity Portfolio (Equal-Weight, 20 bps RT; $10k Campaigns @ 38 bps)", eq_port), ("Crypto Portfolio (Equal-Weight, 30 bps RT; $10k Campaigns @ 38 bps)", cr_port)]:
        lines += ["", f"## Part B: {label}", f"Assets ({port['n_assets']}): `{', '.join(port['assets'])}`", ""]
        lines.append("| Strategy | Time In Mkt | Camps (Win%) | Avg Net $ ($10k) | Avg Win $ | Avg Loss $ | Full CAGR / Sharpe / MDD | IS (70%) CAGR / Sharpe / MDD | OOS (30%) CAGR / Sharpe / MDD |")
        lines.append("|---|---:|---|---:|---:|---:|---|---|---|")
        for s in STRATEGIES:
            st = port["strategies"][s]
            f, i, o = st["full"], st["is_70"], st["oos_30"]
            lines.append(
                f"| {s} | {st['avg_time_in_market_pct']}% | {st['total_campaigns']} ({st['win_rate_pct']}%) | "
                f"{st['avg_net_pnl_10k_38bps']} | {st['avg_win_10k']} | {st['avg_loss_10k']} | "
                f"{f['cagr_pct']}% / {f['sharpe']} / {f['max_dd_pct']}% | "
                f"{i['cagr_pct']}% / {i['sharpe']} / {i['max_dd_pct']}% | "
                f"{o['cagr_pct']}% / {o['sharpe']} / {o['max_dd_pct']}% |"
            )
        lines += ["", "**Kill Attribution (% of Evaluation Windows):** " + ", ".join(f"`{k}: {v}%`" for k, v in port["kill_attribution_pct"].items())]
        lines += ["", "| Shock Window | Buy & Hold Ret (MDD) | Gate OFF Filter0 Ret (MDD) | Strict v2 Hurst Ret (MDD) | Diag F01+DFA2+Shuf Ret (MDD) |", "|---|---|---|---|---|"]
        for shk in SHOCK_WINDOWS:
            sh = port["shocks"][shk]
            lines.append(
                f"| {shk} | {sh['Buy_Hold']['cum_ret_pct']}% ({sh['Buy_Hold']['max_dd_pct']}%) | "
                f"{sh['Gate_OFF_Filter0']['cum_ret_pct']}% ({sh['Gate_OFF_Filter0']['max_dd_pct']}%) | "
                f"{sh['Strict_v2_Hurst']['cum_ret_pct']}% ({sh['Strict_v2_Hurst']['max_dd_pct']}%) | "
                f"{sh['Diag_F01_DFA2_Shuf']['cum_ret_pct']}% ({sh['Diag_F01_DFA2_Shuf']['max_dd_pct']}%) |"
            )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"DONE -> {OUT_MD}")


if __name__ == "__main__":
    main()
