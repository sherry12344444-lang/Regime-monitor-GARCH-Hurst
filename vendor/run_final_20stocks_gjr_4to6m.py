"""Locked Final Stock Engine Verification Across All 20 Stocks (10 Random S&P 500 + 10 User Trial Stocks).
Configuration Locked Per User Instruction:
  - Trend + Phase-1A One-Sided Hurst Trap Guard (SMA200 + 126d drift + ADF<=0.05 + One-Sided Levene/Vol2x)
  - Student-t GJR-GARCH(1,1) Conditional Volatility + Upside Semivariance Rocket Shield (trims/exits ONLY downside vol blowups)
  - Causal Student-t Sticky HMM + BOCPD Downside Crash Override
  - Holding Window Locked: 4-6 Months (both 84d [4m] and 126d [6m] verified explicitly)
  - Stop-Loss Locked: -12% Hard Stop from Entry + SMA200/Trend Break + Downside GJR-GARCH Crash Exit
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model

warnings.filterwarnings("ignore")

AUDIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_trial10_combined_regime_garch_hurst import (  # noqa: E402
    compute_causal_bocpd_on_z,
    compute_causal_hmm_probs,
)
from run_walkforward_hurst import _perf_metrics, load_csv  # noqa: E402
from run_walkforward_v3_calibration import _filter0_ok, _passes_f1_v3  # noqa: E402

BURN = 504
CAP = 1260
ANN_FACTOR = 252.0
COST_ONEWAY = 0.0010  # 10 bps/side = 20 bps RT
HARD_STOP = 0.12      # -12% hard stop from entry price
COOLDOWN = 5

OUT_JSON = AUDIT_DIR / "backtest" / "final_20stocks_gjr_4to6m.json"
OUT_MD = AUDIT_DIR / "backtest" / "final_20stocks_gjr_4to6m.md"

CONFIGS = (
    "0_Buy_Hold_504d",
    "1_NoGJR_6m_126d_Stop12",
    "2_Locked_GJR_4m_84d_Stop12",
    "3_Locked_GJR_6m_126d_Stop12",
)


def compute_quarterly_causal_gjr_garch(r_log: np.ndarray, burn: int = BURN, cap: int = CAP, refit_step: int = 63) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal quarterly-refit Student-t GJR-GARCH(1,1) 1-step-ahead recursion."""
    n = len(r_log)
    r_pct = r_log * 100.0
    sigma_next_pct = np.full(n, np.nan)
    z_innov = np.zeros(n, dtype=np.float64)

    init_sd = max(float(np.std(r_pct[1:30], ddof=1)), 0.5)
    running_var = init_sd ** 2
    for t in range(1, burn):
        sd_p = np.sqrt(running_var)
        z_innov[t] = np.clip(r_pct[t] / max(sd_p, 0.05), -8.0, 8.0)
        running_var = 0.94 * running_var + 0.06 * (r_pct[t] ** 2)
        sigma_next_pct[t] = np.sqrt(running_var)

    mu_p, omega_p, alpha_p, gamma_p, beta_p = 0.0, 0.02 * (init_sd ** 2), 0.05, 0.08, 0.85
    cur_var = running_var

    for t0 in range(burn, n, refit_step):
        t1 = min(t0 + refit_step, n)
        sub = r_pct[max(1, t0 - cap) : t0]
        try:
            am = arch_model(sub, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="StudentsT", rescale=False)
            res = am.fit(disp="off", show_warning=False)
            pm = res.params
            mu_c, om_c = float(pm["mu"]), float(pm["omega"])
            al_c, ga_c, be_c = float(pm["alpha[1]"]), float(pm["gamma[1]"]), float(pm["beta[1]"])
            if om_c > 0.0 and al_c >= 0.0 and be_c >= 0.0 and (al_c + 0.5 * ga_c + be_c) < 0.999:
                mu_p, omega_p, alpha_p, gamma_p, beta_p = mu_c, om_c, al_c, ga_c, be_c
                v_w = max(float(np.var(sub, ddof=1)), 1e-4)
                for r_h in sub:
                    e_h = r_h - mu_p
                    v_w = omega_p + (alpha_p + gamma_p * (1.0 if e_h < 0.0 else 0.0)) * (e_h ** 2) + beta_p * v_w
                cur_var = max(v_w, 1e-4)
        except Exception:
            pass

        for t in range(t0, t1):
            sd_prior = np.sqrt(max(cur_var, 1e-4))
            e_t = r_pct[t] - mu_p
            z_innov[t] = float(np.clip(e_t / sd_prior, -8.0, 8.0))
            cur_var = max(omega_p + (alpha_p + gamma_p * (1.0 if e_t < 0.0 else 0.0)) * (e_t ** 2) + beta_p * cur_var, 1e-4)
            sigma_next_pct[t] = np.sqrt(cur_var)

    return sigma_next_pct / 100.0, z_innov


def compute_stock_positions(df: pd.DataFrame) -> dict[str, np.ndarray]:
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    r_log = np.zeros(n, dtype=np.float64)
    r_log[1:] = np.diff(np.log(closes))

    gjr_sd, z_innov = compute_quarterly_causal_gjr_garch(r_log, burn=BURN, cap=CAP, refit_step=63)
    hmm_probs = compute_causal_hmm_probs(r_log, burn=BURN, cap=CAP, refit_step=63)
    bocpd_bp = compute_causal_bocpd_on_z(z_innov, hazard=1.0 / 75.0, r_max=150)

    s_r = pd.Series(r_log)
    ret_5d = s_r.rolling(5, min_periods=5).sum().to_numpy(dtype=np.float64)
    up_semi = np.sqrt((s_r.clip(lower=0.0) ** 2).rolling(21, min_periods=10).mean() * ANN_FACTOR).to_numpy(dtype=np.float64)
    dn_semi = np.sqrt((s_r.clip(upper=0.0) ** 2).rolling(21, min_periods=10).mean() * ANN_FACTOR).to_numpy(dtype=np.float64)
    log_gjr = pd.Series(np.log(np.maximum(gjr_sd * np.sqrt(ANN_FACTOR), 1e-6)))
    gjr_vol_z = ((log_gjr - log_gjr.rolling(252, min_periods=60).mean()) / log_gjr.rolling(252, min_periods=60).std(ddof=1).clip(lower=1e-8)).fillna(0.0).to_numpy(dtype=np.float64)

    # Precompute weekly Filter 0 + One-Sided Hurst signal
    base_sig = np.zeros(n, dtype=bool)
    cur_ok = False
    for t in range(BURN - 1, n - 1):
        if (t - (BURN - 1)) % 5 == 0:
            p_504 = closes[t - BURN + 1 : t + 1]
            r_504 = np.diff(np.log(p_504))
            cur_ok = _filter0_ok(p_504, r_504, sma_win=200, drift_win=126) and _passes_f1_v3(r_504)[0]
        base_sig[t] = cur_ok

    pos_out = {k: np.zeros(n, dtype=np.float64) for k in CONFIGS}
    pos_out["0_Buy_Hold_504d"][BURN - 1 : n - 1] = 1.0

    def _run_campaign_loop(max_hold: int, use_gjr: bool) -> np.ndarray:
        arr = np.zeros(n, dtype=np.float64)
        is_open = False
        days_open = 0
        cd = 0
        entry_px = 0.0

        for t in range(BURN - 1, n - 1):
            if cd > 0:
                cd -= 1

            sd_d = max(float(gjr_sd[t]) if np.isfinite(gjr_sd[t]) else 0.015, 0.004)
            vz = float(gjr_vol_z[t])
            bp = float(bocpd_bp[t])
            p_bear = float(hmm_probs[t, 0]) if np.isfinite(hmm_probs[t, 0]) else 0.33
            downside_dom = bool(dn_semi[t] > up_semi[t] * 1.05)

            # Downside-only GJR-GARCH + BOCPD/HMM Crash Override (Upside Rocket Shield protects rallies!)
            gjr_crash = use_gjr and (
                ((vz > 1.35) and downside_dom and (ret_5d[t] < -1.8 * np.sqrt(5.0) * sd_d))
                or ((vz > 1.15) and downside_dom and (bp > 0.28) and (p_bear > 0.55))
            )

            if not is_open:
                if (cd == 0) and base_sig[t] and (not gjr_crash):
                    is_open = True
                    days_open = 1
                    entry_px = closes[t]
            else:
                hit_cap = days_open >= max_hold
                hit_stop = (closes[t] / entry_px - 1.0) <= -HARD_STOP
                if (not base_sig[t]) or hit_cap or hit_stop or gjr_crash:
                    is_open = False
                    days_open = 0
                    if hit_cap or hit_stop or gjr_crash:
                        cd = COOLDOWN
                else:
                    days_open += 1

            if is_open:
                # GJR-GARCH downside risk-parity trim (0.70x) ONLY when downside vol is elevated; 1.0x on all upside rallies!
                if use_gjr and (vz > 1.10) and downside_dom:
                    arr[t] = 0.70
                else:
                    arr[t] = 1.0
        return arr

    pos_out["1_NoGJR_6m_126d_Stop12"] = _run_campaign_loop(max_hold=126, use_gjr=False)
    pos_out["2_Locked_GJR_4m_84d_Stop12"] = _run_campaign_loop(max_hold=84, use_gjr=True)
    pos_out["3_Locked_GJR_6m_126d_Stop12"] = _run_campaign_loop(max_hold=126, use_gjr=True)
    return pos_out


def eval_single_stock(tk: str, group: str, meta_lbl: str, df: pd.DataFrame, pos_map: dict[str, np.ndarray]) -> dict:
    dates = df.index
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    daily_simple = np.zeros(n, dtype=np.float64)
    daily_simple[1:] = closes[1:] / closes[:-1] - 1.0
    wf_dates = dates[BURN:]
    wf_days = len(wf_dates)

    strat_res = {}
    ser_map = {}

    for s in CONFIGS:
        pos = pos_map[s]
        ret_net = np.zeros(n, dtype=np.float64)
        prev_p = 0.0
        notional = 0.0
        trades = 0
        wins = 0
        open_eq = 1.0
        open_turn = 0.0
        in_tr = False

        for t in range(BURN - 1, n - 1):
            p = float(pos[t])
            dpos = abs(p - prev_p)
            notional += p
            r_adj = p * daily_simple[t + 1]
            if dpos > 0.0 and (s != "0_Buy_Hold_504d" or prev_p == 0.0):
                r_adj = (1.0 + r_adj) * (1.0 - dpos * COST_ONEWAY) - 1.0
            ret_net[t + 1] = r_adj

            if p > 0.0:
                if not in_tr:
                    in_tr = True
                    open_eq = 1.0
                    open_turn = dpos
                else:
                    open_turn += dpos
                open_eq *= (1.0 + p * daily_simple[t + 1])
            elif in_tr:
                open_turn += dpos
                trades += 1
                if (open_eq * (1.0 - open_turn * 0.0019) - 1.0) > 0.0:
                    wins += 1
                in_tr = False
            prev_p = p

        if in_tr:
            open_turn += prev_p
            trades += 1
            if (open_eq * (1.0 - open_turn * 0.0019) - 1.0) > 0.0:
                wins += 1

        ser = pd.Series(ret_net[BURN:], index=wf_dates)
        ser_map[s] = ser
        m_full = _perf_metrics(ser, ANN_FACTOR)
        sub_2026 = ser[ser.index >= pd.Timestamp("2026-01-01")]
        end_500_2026 = round(500.0 * float(np.prod(1.0 + sub_2026.to_numpy(dtype=np.float64))), 2)
        strat_res[s] = {
            "exposure_pct": round(100.0 * notional / max(wf_days, 1), 1),
            "trades": trades,
            "win_rate_pct": round(100.0 * wins / trades, 1) if trades else 0.0,
            "ytd_2026_500_end": end_500_2026,
            "ytd_2026_500_pnl": round(end_500_2026 - 500.0, 2),
            "full": m_full,
        }

    return {
        "ticker": tk,
        "group": group,
        "meta": meta_lbl,
        "first_date": str(dates[0].date()),
        "wf_start": str(wf_dates[0].date()),
        "wf_end": str(wf_dates[-1].date()),
        "wf_days": int(wf_days),
        "strategies": strat_res,
        "_series": ser_map,
    }


def summarize_group(label: str, items: list[dict]) -> dict:
    all_idx = sorted({dt for a in items for dt in a["_series"]["0_Buy_Hold_504d"].index})
    idx = pd.DatetimeIndex(all_idx)
    comm_mask = idx >= pd.Timestamp("2022-09-30")
    out = {"group": label, "n_stocks": len(items), "tickers": [a["ticker"] for a in items], "strategies": {}}

    for s in CONFIGS:
        cols = [a["_series"][s].reindex(idx) for a in items]
        port_ret = pd.concat(cols, axis=1).mean(axis=1, skipna=True).fillna(0.0)
        m_full = _perf_metrics(port_ret, ANN_FACTOR)
        m_4yr = _perf_metrics(port_ret[comm_mask], ANN_FACTOR)
        arr = port_ret.to_numpy(dtype=np.float64)
        ref_lw = float(np.sum(np.log1p(arr)))
        assert abs(m_full["cagr_pct"] - round(100.0 * (np.exp(ref_lw * (ANN_FACTOR / len(arr))) - 1.0), 2)) <= 0.01

        tot_500_pnl = round(sum(a["strategies"][s]["ytd_2026_500_pnl"] for a in items), 2)
        out["strategies"][s] = {
            "avg_exposure_pct": round(float(np.mean([a["strategies"][s]["exposure_pct"] for a in items])), 1),
            "total_trades": int(sum(a["strategies"][s]["trades"] for a in items)),
            "full": m_full,
            "last_4yr_2022_2026": m_4yr,
            "end_10k_4yr": round(10000.0 * (1.0 + m_4yr["cum_ret_pct"] / 100.0), 0),
            "ytd_2026_500_each_pnl": tot_500_pnl,
        }
    return out


def main() -> None:
    t0 = time.time()
    m_trial = json.loads((AUDIT_DIR / "backtest" / "data_trial10" / "fetch_manifest.json").read_text(encoding="utf-8"))
    m_sp500 = json.loads((AUDIT_DIR / "backtest" / "data_sp500_rand10" / "fetch_manifest.json").read_text(encoding="utf-8"))

    all_items: list[dict] = []
    causality_diffs = 0

    for grp_name, mf, lbl_key in [
        ("User_10_Trial_Stocks", m_trial, "label"),
        ("Random_10_SP500_Stocks", m_sp500, "sector"),
    ]:
        for idx_i, tk in enumerate(mf["selected_tickers"]):
            info = mf["equities"][tk]
            df = load_csv(Path(info["file"]))
            pos = compute_stock_positions(df)
            if grp_name == "User_10_Trial_Stocks" and idx_i == 0:
                shock_df = df.copy()
                for c in ["Open", "High", "Low", "Close"]:
                    shock_df.iloc[-25:, shock_df.columns.get_loc(c)] *= 1.50
                s_pos = compute_stock_positions(shock_df)
                cut = len(df) - 30
                for k in CONFIGS:
                    causality_diffs += int(np.sum(np.abs(s_pos[k][BURN - 1 : cut] - pos[k][BURN - 1 : cut]) > 1e-12))
                assert causality_diffs == 0, f"Causality leak: {causality_diffs}"

            res = eval_single_stock(tk, grp_name, info[lbl_key], df, pos)
            all_items.append(res)
            st = res["strategies"]
            print(
                f"[{len(all_items):2d}/20 {tk:6s} | {grp_name[:7]}] "
                f"BH={st['0_Buy_Hold_504d']['full']['cagr_pct']:+6.2f}% | "
                f"GJR_4m={st['2_Locked_GJR_4m_84d_Stop12']['full']['cagr_pct']:+6.2f}% (DD {st['2_Locked_GJR_4m_84d_Stop12']['full']['max_dd_pct']:5.1f}%, 2026 $500: {st['2_Locked_GJR_4m_84d_Stop12']['ytd_2026_500_pnl']:+6.1f}) | "
                f"GJR_6m={st['3_Locked_GJR_6m_126d_Stop12']['full']['cagr_pct']:+6.2f}% (DD {st['3_Locked_GJR_6m_126d_Stop12']['full']['max_dd_pct']:5.1f}%, 2026 $500: {st['3_Locked_GJR_6m_126d_Stop12']['ytd_2026_500_pnl']:+6.1f})",
                flush=True,
            )

    trial_grp = summarize_group("User_10_Trial_Stocks", [x for x in all_items if x["group"] == "User_10_Trial_Stocks"])
    sp500_grp = summarize_group("Random_10_SP500_Stocks", [x for x in all_items if x["group"] == "Random_10_SP500_Stocks"])
    all20_grp = summarize_group("Combined_All_20_Stocks", all_items)
    elapsed = time.time() - t0

    clean_stocks = [{k: v for k, v in x.items() if not k.startswith("_")} for x in all_items]
    payload = {
        "causality_diffs": causality_diffs,
        "runtime_sec": round(elapsed, 2),
        "user_10": trial_grp,
        "sp500_10": sp500_grp,
        "all_20": all20_grp,
        "stocks": clean_stocks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Final Locked Stock Strategy Verification Across All 20 Stocks (`4-6m Hold + GJR-GARCH + One-Sided Hurst + -12% Stop`)",
        "",
        f"- **Causality Check:** `{causality_diffs}` future-shock diffs | **Runtime:** `{elapsed:.1f}s`",
        "",
        "## Cohort Summary (`User 10` vs `Random 10 S&P 500` vs `All 20 Combined`)",
        "",
        "| Cohort | Strategy | Avg Exp | Full CAGR (Sharpe / MDD) | Last 4 Yrs CAGR (Sharpe / MDD) | `$10k` -> (4 Yrs) | 2026 `$500`/Stock Net PnL |",
        "|---|---|---:|---|---|---:|---:|",
    ]
    for grp in (trial_grp, sp500_grp, all20_grp):
        for s in CONFIGS:
            d = grp["strategies"][s]
            f = d["full"]
            m4 = d["last_4yr_2022_2026"]
            md.append(
                f"| **{grp['group']}** | `{s}` | {d['avg_exposure_pct']:.1f}% | "
                f"**{f['cagr_pct']:+.2f}%** ({f['sharpe']:.3f} / {f['max_dd_pct']:.2f}%) | "
                f"**{m4['cagr_pct']:+.2f}%** ({m4['sharpe']:.3f} / {m4['max_dd_pct']:.2f}%) | "
                f"${d['end_10k_4yr']:,.0f} | ${d['ytd_2026_500_each_pnl']:+,.2f} |"
            )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"COMPLETE in {elapsed:.1f}s | Causality={causality_diffs} -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
