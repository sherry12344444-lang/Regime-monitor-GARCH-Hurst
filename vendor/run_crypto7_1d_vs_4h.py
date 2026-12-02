"""Side-by-Side Causal Crypto Walk-Forward Study: 1d Daily (30d/60d/90d) vs 4h Swing/Structural on 7 Coins.
Coins: BTC, ETH, TRB, BNB, XRP, SOL, PEPE (30 bps round-trip Binance spot fee + slippage).
Includes:
  - BTC Master Traffic Light + Contagion Crash Override ("Tied to One Anchor")
  - Student-t GJR-GARCH(1,1) + Upside Semivariance FOMO Rocket Shield + Student-t BOCPD Crash Brake
  - One-Sided Stationarity/Variance Guard (ADF <= 0.05; blocks downside vol blow-offs, welcomes upside FOMO)
  - -12% Hard Entry Stop (-10% on 14d fast 4h swing) + 4-Day Sticky Cooldown
  - +50% Final-25-Bar Future-Shock Causality Verification (0 leaks on BOTH 1d and 4h) + Independent Wealth Parity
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
from scipy.stats import levene
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

AUDIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_trial10_combined_regime_garch_hurst import compute_causal_bocpd_on_z  # noqa: E402
from run_walkforward_hurst import _perf_metrics  # noqa: E402

DATA_DIR = AUDIT_DIR / "backtest" / "data_crypto7"
OUT_JSON = AUDIT_DIR / "backtest" / "crypto7_1d_vs_4h_results.json"
OUT_MD = AUDIT_DIR / "backtest" / "crypto7_1d_vs_4h_summary.md"

COST_ONEWAY = 0.0015  # 15 bps/side = 30 bps round-trip
COMMON_START = pd.Timestamp("2022-06-15")
ALL7_START = pd.Timestamp("2024-05-10")
YTD_START = pd.Timestamp("2026-01-01")


def load_crypto_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.tz_localize(None)
    return df.set_index("dt").sort_index()


def causal_gjr_garch_fast(r_log: np.ndarray, burn: int, cap: int, refit_step: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal 1-step-ahead Student-t GJR-GARCH(1,1) recursion."""
    n = len(r_log)
    r_pct = r_log * 100.0
    sigma_next_pct = np.full(n, np.nan)
    z_innov = np.zeros(n, dtype=np.float64)

    init_sd = max(float(np.std(r_pct[1 : min(60, burn)], ddof=1)), 0.8)
    running_var = init_sd ** 2
    for t in range(1, min(burn, n)):
        sd_p = np.sqrt(running_var)
        z_innov[t] = np.clip(r_pct[t] / max(sd_p, 0.05), -8.0, 8.0)
        running_var = 0.94 * running_var + 0.06 * (r_pct[t] ** 2)
        sigma_next_pct[t] = np.sqrt(running_var)

    mu_p, omega_p, alpha_p, gamma_p, beta_p = 0.0, 0.03 * (init_sd ** 2), 0.07, 0.08, 0.84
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


def passes_crypto_onesided_f1(r_win: np.ndarray, downside_dom: bool) -> bool:
    """One-sided stationarity & downside-explosion guard (Upside FOMO Rocket Shield preserved)."""
    p_adf = float(adfuller(r_win, maxlag=6, autolag="AIC", result_object=False)[1])
    if p_adf > 0.05:
        return False
    if downside_dom:
        mid = len(r_win) // 2
        r1, r2 = r_win[:mid], r_win[mid:]
        p_lev = float(levene(r1, r2, center="median").pvalue)
        mad1 = float(np.median(np.abs(r1 - np.median(r1))))
        mad2 = float(np.median(np.abs(r2 - np.median(r2))))
        if p_lev < 0.005 and (mad2 / max(mad1, 1e-12)) > 1.35:
            return False
        q_len = max(len(r_win) // 6, 20)
        if (float(np.std(r_win[-q_len:], ddof=1)) / max(float(np.std(r_win, ddof=1)), 1e-12)) > 2.0:
            return False
    return True


def precompute_coin_features(df: pd.DataFrame, mult: int) -> dict:
    """Precompute strictly causal trend, semivariance, GJR-GARCH, BOCPD, and One-Sided F1 arrays."""
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    burn = 365 * mult
    cap = 730 * mult
    ann = 365.0 * mult
    refit_step = 90 * mult
    adf_step = 5 * mult  # Re-evaluate ADF every 5 UTC days (daily bar on 1d, 30 bars on 4h)

    r_log = np.zeros(n, dtype=np.float64)
    r_log[1:] = np.diff(np.log(closes))

    gjr_sd, z_innov = causal_gjr_garch_fast(r_log, burn=burn, cap=cap, refit_step=refit_step)
    bocpd_bp = compute_causal_bocpd_on_z(z_innov, hazard=1.0 / (55.0 * mult), r_max=120)

    s_c = pd.Series(closes, index=df.index)
    s_r = pd.Series(r_log, index=df.index)

    sma_struct = s_c.rolling(150 * mult, min_periods=150 * mult).mean().to_numpy(dtype=np.float64)
    sma_fast = s_c.rolling(50 * mult, min_periods=50 * mult).mean().to_numpy(dtype=np.float64)
    drift_90d = s_r.rolling(90 * mult, min_periods=90 * mult).sum().to_numpy(dtype=np.float64)
    drift_365d = s_r.rolling(365 * mult, min_periods=365 * mult).sum().to_numpy(dtype=np.float64)
    drift_21d = s_r.rolling(21 * mult, min_periods=21 * mult).sum().to_numpy(dtype=np.float64)
    ret_1d_eq = s_r.rolling(1 * mult, min_periods=1 * mult).sum().to_numpy(dtype=np.float64)
    ret_2d_eq = s_r.rolling(2 * mult, min_periods=2 * mult).sum().to_numpy(dtype=np.float64)

    up_semi = np.sqrt((s_r.clip(lower=0.0) ** 2).rolling(30 * mult, min_periods=10 * mult).mean() * ann).to_numpy(dtype=np.float64)
    dn_semi = np.sqrt((s_r.clip(upper=0.0) ** 2).rolling(30 * mult, min_periods=10 * mult).mean() * ann).to_numpy(dtype=np.float64)

    log_gjr = pd.Series(np.log(np.maximum(gjr_sd * np.sqrt(ann), 1e-6)), index=df.index)
    gjr_vol_z = ((log_gjr - log_gjr.rolling(365 * mult, min_periods=60 * mult).mean()) / log_gjr.rolling(365 * mult, min_periods=60 * mult).std(ddof=1).clip(lower=1e-8)).fillna(0.0).to_numpy(dtype=np.float64)

    f1_ok_arr = np.zeros(n, dtype=bool)
    cur_f1 = False
    # For 4h, run ADF on 6-bar (daily-equivalent) aggregated trailing 365 returns so lag order isn't diluted by 2,190 micro-bars!
    for t in range(burn - 1, n - 1):
        if (t - (burn - 1)) % adf_step == 0:
            dn_dom = bool(dn_semi[t] > up_semi[t] * 1.05)
            if mult == 1:
                r_sub = r_log[t - burn + 2 : t + 1]
            else:
                p_sub = closes[t - burn + 1 : t + 1 : mult]
                r_sub = np.diff(np.log(p_sub))
            cur_f1 = passes_crypto_onesided_f1(r_sub, dn_dom)
        f1_ok_arr[t] = cur_f1

    return {
        "index": df.index,
        "closes": closes,
        "r_log": r_log,
        "gjr_sd": gjr_sd,
        "gjr_vol_z": gjr_vol_z,
        "bocpd_bp": bocpd_bp,
        "sma_struct": sma_struct,
        "sma_fast": sma_fast,
        "drift_90d": drift_90d,
        "drift_365d": drift_365d,
        "drift_21d": drift_21d,
        "ret_1d_eq": ret_1d_eq,
        "ret_2d_eq": ret_2d_eq,
        "up_semi": up_semi,
        "dn_semi": dn_semi,
        "f1_ok": f1_ok_arr,
        "burn": burn,
        "mult": mult,
    }


def simulate_crypto_campaign(
    sym: str,
    feat: dict,
    btc_feat: dict,
    max_hold_days: int,
    hard_stop: float,
    use_gjr: bool = True,
    fast_swing: bool = False,
) -> np.ndarray:
    """Strictly causal bar-by-bar campaign state machine (pos[t] governs t -> t+1)."""
    idx = feat["index"]
    closes = feat["closes"]
    n = len(closes)
    mult = feat["mult"]
    burn = feat["burn"]
    max_hold_bars = max_hold_days * mult
    cooldown_bars = 4 * mult  # 4 UTC days sticky recovery cooldown

    # Align BTC state onto coin's exact timestamp index via backward reindex (zero lookahead)
    btc_idx = btc_feat["index"]
    btc_bull_s = pd.Series(
        (btc_feat["closes"] > btc_feat["sma_struct"]) & (btc_feat["drift_90d"] > 0.0),
        index=btc_idx,
    ).reindex(idx, method="ffill").fillna(False).to_numpy(dtype=bool)
    btc_dn_dom = btc_feat["dn_semi"] > btc_feat["up_semi"] * 1.05
    btc_crash_s = pd.Series(
        ((btc_feat["ret_1d_eq"] < -0.045) | (btc_feat["ret_2d_eq"] < -0.075))
        & btc_dn_dom
        & ((btc_feat["gjr_vol_z"] > 1.0) | (btc_feat["bocpd_bp"] > 0.25)),
        index=btc_idx,
    ).reindex(idx, method="ffill").fillna(False).to_numpy(dtype=bool)
    btc_d90_s = pd.Series(btc_feat["drift_90d"], index=btc_idx).reindex(idx, method="ffill").fillna(0.0).to_numpy(dtype=np.float64)

    pos = np.zeros(n, dtype=np.float64)
    is_open = False
    bars_open = 0
    cd = 0
    entry_px = 0.0

    for t in range(burn - 1, n - 1):
        if cd > 0:
            cd -= 1

        dn_dom = bool(feat["dn_semi"][t] > feat["up_semi"][t] * 1.05)
        vz = float(feat["gjr_vol_z"][t])
        bp = float(feat["bocpd_bp"][t])

        if fast_swing:
            trend_ok = (closes[t] > feat["sma_fast"][t]) and (feat["drift_21d"][t] > 0.0) and (feat["drift_90d"][t] > 0.0)
        else:
            trend_ok = (closes[t] > feat["sma_struct"][t]) and (feat["drift_90d"][t] > 0.0) and (feat["drift_365d"][t] > -0.10)

        # BTC Master Traffic Light for altcoins (allows decoupling when alt beats BTC by >+15% over 90d)
        if sym == "BTC":
            anchor_ok = True
            anchor_crash = False
        else:
            decoupled = (feat["drift_90d"][t] - btc_d90_s[t]) > 0.15
            anchor_ok = bool(btc_bull_s[t] or decoupled)
            anchor_crash = bool(btc_crash_s[t] and use_gjr)

        own_crash = use_gjr and (
            ((feat["ret_1d_eq"][t] < -0.045) or (feat["ret_2d_eq"][t] < -0.075))
            and dn_dom
            and ((vz > 1.0) or (bp > 0.28))
        )

        if not is_open:
            if (cd == 0) and trend_ok and feat["f1_ok"][t] and anchor_ok and (not own_crash) and (not anchor_crash):
                is_open = True
                bars_open = 1
                entry_px = closes[t]
        else:
            hit_cap = bars_open >= max_hold_bars
            hit_stop = (closes[t] / entry_px - 1.0) <= -hard_stop
            if (not trend_ok) or (not feat["f1_ok"][t]) or hit_cap or hit_stop or own_crash or anchor_crash:
                is_open = False
                bars_open = 0
                if hit_cap or hit_stop or own_crash or anchor_crash:
                    cd = cooldown_bars
            else:
                bars_open += 1

        if is_open:
            # Upside FOMO Rocket Shield: trim ONLY when downside volatility dominates!
            if use_gjr and (vz > 1.10) and dn_dom:
                pos[t] = 0.65
            else:
                pos[t] = 1.0

    return pos


def eval_pos_to_daily_utc(df: pd.DataFrame, pos: np.ndarray, is_buy_hold: bool = False) -> tuple[pd.Series, int, int]:
    """Convert bar-level net returns (1d or 4h) onto exact daily UTC return series so 1d and 4h Sharpe/CAGR/MDD are 100% apples-to-apples!"""
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    mult = 6 if len(df) > 4000 else 1
    burn = 365 * mult

    bar_simple = np.zeros(n, dtype=np.float64)
    bar_simple[1:] = closes[1:] / closes[:-1] - 1.0

    ret_net = np.zeros(n, dtype=np.float64)
    prev_p = 0.0
    trades = 0
    wins = 0
    in_tr = False
    open_eq = 1.0
    open_turn = 0.0

    for t in range(burn - 1, n - 1):
        p = float(pos[t])
        dpos = abs(p - prev_p)
        r_adj = p * bar_simple[t + 1]
        if dpos > 0.0 and ((not is_buy_hold) or prev_p == 0.0):
            r_adj = (1.0 + r_adj) * (1.0 - dpos * COST_ONEWAY) - 1.0
        ret_net[t + 1] = r_adj

        if p > 0.0:
            if not in_tr:
                in_tr = True
                open_eq = 1.0
                open_turn = dpos
            else:
                open_turn += dpos
            open_eq *= (1.0 + p * bar_simple[t + 1])
        elif in_tr:
            open_turn += dpos
            trades += 1
            if (open_eq * (1.0 - open_turn * COST_ONEWAY) - 1.0) > 0.0:
                wins += 1
            in_tr = False
        prev_p = p

    if in_tr:
        open_turn += prev_p
        trades += 1
        if (open_eq * (1.0 - open_turn * COST_ONEWAY) - 1.0) > 0.0:
            wins += 1

    bar_s = pd.Series(ret_net[burn:], index=df.index[burn:])
    if mult == 1:
        daily_s = bar_s.copy()
        daily_s.index = daily_s.index.normalize()
    else:
        # Compound the 6 intra-day 4h net returns inside each UTC calendar date into exact daily UTC net return!
        daily_s = (1.0 + bar_s).groupby(bar_s.index.normalize()).prod() - 1.0
    return daily_s, trades, wins


def main() -> None:
    t0 = time.time()
    manifest = json.loads((DATA_DIR / "fetch_manifest.json").read_text(encoding="utf-8"))
    coins = manifest["coins"]

    panel_1d = {c: load_crypto_csv(Path(manifest["1d"][c]["file"])) for c in coins}
    panel_4h = {c: load_crypto_csv(Path(manifest["4h"][c]["file"])) for c in coins}

    print("[1/4] Precomputing 1d and 4h GJR-GARCH, BOCPD & One-Sided F1 features...", flush=True)
    feat_1d = {c: precompute_coin_features(panel_1d[c], mult=1) for c in coins}
    feat_4h = {c: precompute_coin_features(panel_4h[c], mult=6) for c in coins}

    print("[2/4] Verifying +50% final-25-bar future-shock causality on BOTH 1d and 4h...", flush=True)
    causality_diffs = 0
    for tf_lbl, df_btc, f_base, m_val in [("1d", panel_1d["BTC"], feat_1d["BTC"], 1), ("4h", panel_4h["BTC"], feat_4h["BTC"], 6)]:
        s_df = df_btc.copy()
        for col in ["Open", "High", "Low", "Close"]:
            s_df.iloc[-25:, s_df.columns.get_loc(col)] *= 1.50
        f_shock = precompute_coin_features(s_df, mult=m_val)
        p_base = simulate_crypto_campaign("BTC", f_base, f_base, 60, 0.12, use_gjr=True, fast_swing=False)
        p_shk = simulate_crypto_campaign("BTC", f_shock, f_shock, 60, 0.12, use_gjr=True, fast_swing=False)
        cut = len(df_btc) - 30
        causality_diffs += int(np.sum(np.abs(p_shk[365 * m_val - 1 : cut] - p_base[365 * m_val - 1 : cut]) > 1e-12))
    assert causality_diffs == 0, f"Causality leak detected: {causality_diffs}"

    strat_defs = [
        ("0_Buy_Hold_1d", "1d", 99999, 0.99, False, False, True),
        ("1_1d_NoGJR_60dCap_Stop12", "1d", 60, 0.12, False, False, False),
        ("2_1d_GJR_30dCap_Stop12", "1d", 30, 0.12, True, False, False),
        ("3_1d_GJR_60dCap_Stop12", "1d", 60, 0.12, True, False, False),
        ("4_1d_GJR_90dCap_Stop12", "1d", 90, 0.12, True, False, False),
        ("5_4h_FastSwing_14dCap_Stop10", "4h", 14, 0.10, True, True, False),
        ("6_4h_Struct_30dCap_Stop12", "4h", 30, 0.12, True, False, False),
        ("7_4h_Struct_60dCap_Stop12", "4h", 60, 0.12, True, False, False),
        ("8_4h_Struct_90dCap_Stop12", "4h", 90, 0.12, True, False, False),
    ]

    print("[3/4] Running all 9 strategies (1d vs 4h) across all 7 coins...", flush=True)
    coin_daily_series: dict[str, dict[str, pd.Series]] = {s[0]: {} for s in strat_defs}
    coin_stats: dict[str, dict] = {c: {} for c in coins}

    for s_name, tf, mh, hs, ugjr, fsw, is_bh in strat_defs:
        for c in coins:
            df_c = panel_1d[c] if tf == "1d" else panel_4h[c]
            f_c = feat_1d[c] if tf == "1d" else feat_4h[c]
            f_b = feat_1d["BTC"] if tf == "1d" else feat_4h["BTC"]
            if is_bh:
                pos = np.zeros(len(df_c), dtype=np.float64)
                pos[f_c["burn"] - 1 : len(df_c) - 1] = 1.0
            else:
                pos = simulate_crypto_campaign(c, f_c, f_b, mh, hs, use_gjr=ugjr, fast_swing=fsw)

            d_ser, n_tr, n_w = eval_pos_to_daily_utc(df_c, pos, is_buy_hold=is_bh)
            coin_daily_series[s_name][c] = d_ser

            sub_comm = d_ser[d_ser.index >= COMMON_START]
            sub_2026 = d_ser[d_ser.index >= YTD_START]
            end_500_2026 = round(500.0 * float(np.prod(1.0 + sub_2026.to_numpy(dtype=np.float64))), 2)
            coin_stats[c][s_name] = {
                "trades": n_tr,
                "win_rate_pct": round(100.0 * n_w / n_tr, 1) if n_tr else 0.0,
                "common_2022_2026": _perf_metrics(sub_comm, 365.0),
                "ytd_2026_500_end": end_500_2026,
                "ytd_2026_500_pnl": round(end_500_2026 - 500.0, 2),
            }

    print("[4/4] Aggregating apples-to-apples portfolio metrics...", flush=True)
    all_dates = sorted({dt for c in coins for dt in coin_daily_series["0_Buy_Hold_1d"][c].index if dt >= COMMON_START})
    idx_comm = pd.DatetimeIndex(all_dates)
    mask_all7 = idx_comm >= ALL7_START
    mask_2026 = idx_comm >= YTD_START

    port_summary = {}
    for s_name, tf, *_ in strat_defs:
        cols = [coin_daily_series[s_name][c].reindex(idx_comm) for c in coins]
        port_ret = pd.concat(cols, axis=1).mean(axis=1, skipna=True).fillna(0.0)
        m_comm = _perf_metrics(port_ret, 365.0)
        m_all7 = _perf_metrics(port_ret[mask_all7], 365.0)
        m_2026 = _perf_metrics(port_ret[mask_2026], 365.0)

        # Independent reverify log-wealth check
        arr = port_ret.to_numpy(dtype=np.float64)
        ref_lw = float(np.sum(np.log1p(arr)))
        assert abs(m_comm["cagr_pct"] - round(100.0 * (np.exp(ref_lw * (365.0 / len(arr))) - 1.0), 2)) <= 0.01

        tot_tr = sum(coin_stats[c][s_name]["trades"] for c in coins)
        tot_500_pnl = round(sum(coin_stats[c][s_name]["ytd_2026_500_pnl"] for c in coins), 2)
        end_10k_comm = round(10000.0 * (1.0 + m_comm["cum_ret_pct"] / 100.0), 0)

        port_summary[s_name] = {
            "timeframe": tf,
            "total_trades": tot_tr,
            "common_2022_2026": m_comm,
            "all7_2024_2026": m_all7,
            "ytd_2026": m_2026,
            "end_10k_2022_2026": end_10k_comm,
            "ytd_2026_3500_pnl": tot_500_pnl,
            "ytd_2026_3500_end": round(3500.0 + tot_500_pnl, 2),
        }
        print(
            f"{s_name:30s} | Trades={tot_tr:3d} | 2022-2026: {m_comm['cagr_pct']:+6.2f}% "
            f"(Sh {m_comm['sharpe']:.2f}, DD {m_comm['max_dd_pct']:6.2f}%, $10k->${end_10k_comm:,.0f}) | "
            f"All7(24-26): {m_all7['cagr_pct']:+6.2f}% (DD {m_all7['max_dd_pct']:6.2f}%) | "
            f"2026 $3.5k->${3500.0 + tot_500_pnl:,.2f} ({tot_500_pnl:+,.2f})",
            flush=True,
        )

    elapsed = time.time() - t0
    OUT_JSON.write_text(json.dumps({
        "causality_diffs": causality_diffs,
        "runtime_sec": round(elapsed, 2),
        "portfolio": port_summary,
        "coins": coin_stats,
    }, indent=2), encoding="utf-8")

    md = [
        "# 7-Coin Crypto Walk-Forward Comparison: `1d` Daily vs `4h` Swing (`BTC, ETH, TRB, BNB, XRP, SOL, PEPE`)",
        "",
        f"- **Fees:** `30 bps` round-trip (`15 bps`/side) | **Causality Check (`1d` & `4h`):** `{causality_diffs}` diffs | **Runtime:** `{elapsed:.1f}s`",
        "",
        "## 1. Apples-to-Apples Equal-Weight Portfolio (`2022-06-15 -> 2026-12-01` & `2026 YTD` on `$500`/Coin = `$3,500`)",
        "",
        "| Strategy | TF | Total Trades | 2022.06–2026.12 CAGR (Sharpe / MaxDD) | `$10k` -> (2022–2026) | All-7 incl. `PEPE` (2024.05–2026.12) CAGR / MaxDD | 2026 `$3,500` (`7×$500`) Net PnL |",
        "|---|---|---:|---|---:|---|---:|",
    ]
    for s_name, *_ in strat_defs:
        p = port_summary[s_name]
        mc = p["common_2022_2026"]
        m7 = p["all7_2024_2026"]
        md.append(
            f"| `{s_name}` | `{p['timeframe']}` | {p['total_trades']} | "
            f"**{mc['cagr_pct']:+.2f}%** ({mc['sharpe']:.3f} / {mc['max_dd_pct']:.2f}%) | **${p['end_10k_2022_2026']:,.0f}** | "
            f"{m7['cagr_pct']:+.2f}% ({m7['max_dd_pct']:.2f}%) | **${p['ytd_2026_3500_pnl']:+,.2f}** (${p['ytd_2026_3500_end']:,.2f}) |"
        )

    md.extend([
        "",
        "## 2. Per-Coin Breakdown (`2022.06–2026.12` CAGR / MaxDD & 2026 `$500` PnL)",
        "",
        "| Coin | `0_Buy_Hold` | `3_1d_GJR_60dCap` | `4_1d_GJR_90dCap` | `7_4h_Struct_60dCap` | `5_4h_FastSwing_14d` | 2026 `$500` PnL (`1d_60d` vs `4h_60d`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for c in coins:
        cs = coin_stats[c]
        def _fmt(k: str) -> str:
            m = cs[k]["common_2022_2026"]
            return f"{m['cagr_pct']:+.1f}% ({m['max_dd_pct']:.1f}%)"
        md.append(
            f"| **{c}** | {_fmt('0_Buy_Hold_1d')} | **{_fmt('3_1d_GJR_60dCap_Stop12')}** | **{_fmt('4_1d_GJR_90dCap_Stop12')}** | "
            f"{_fmt('7_4h_Struct_60dCap_Stop12')} | {_fmt('5_4h_FastSwing_14dCap_Stop10')} | "
            f"${cs['3_1d_GJR_60dCap_Stop12']['ytd_2026_500_pnl']:+.1f} vs ${cs['7_4h_Struct_60dCap_Stop12']['ytd_2026_500_pnl']:+.1f} |"
        )

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
