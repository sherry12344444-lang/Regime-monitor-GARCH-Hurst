"""Side-by-Side Causal Walk-Forward Trial: Standalone Hurst vs Sticky HMM + BOCPD + GJR-GARCH vs Combined Stack."""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.special import gammaln

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

AUDIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hurst_verified_production_gate import fit_dfa_m, fit_ksta, run_hurst_gate  # noqa: E402
from run_walkforward_hurst import _perf_metrics, load_csv  # noqa: E402
from run_walkforward_v3_calibration import (  # noqa: E402
    DFA_504_SCALES,
    _filter0_ok,
    _passes_f1_v3,
    _shuf_dfa2,
)

DATA_DIR = AUDIT_DIR / "backtest" / "data_trial10"
OUT_JSON = AUDIT_DIR / "backtest" / "trial10_combined_results.json"
OUT_MD = AUDIT_DIR / "backtest" / "trial10_combined_summary.md"

BURN = 504
CAP = 1260
ANN_FACTOR = 252.0
COST_ONEWAY = 0.0010  # 10 bps/side = 20 bps RT

STRATS = (
    "0_Buy_Hold_504d",
    "1_Hurst_Only_OneSided",
    "2_Hurst_Only_V3_Sizer",
    "3_Regime_HMM_BOCPD_GARCH",
    "4_Combined_Regime_GARCH_HurstMod",
    "5_Combined_Hard_Strict_Hurst_AND",
)


# -------------------- Exact Causal Building Blocks Reused from regime-10-assets --------------------
def student_t_logpdf(x: np.ndarray, mu: np.ndarray, scale: np.ndarray, nu: np.ndarray) -> np.ndarray:
    z = (x - mu) / np.maximum(scale, 1e-8)
    c = gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * nu) - np.log(np.maximum(scale, 1e-8))
    return c - 0.5 * (nu + 1.0) * np.log1p((z ** 2) / nu)


def fit_student_t_sticky_hmm_sharpe_anchored(r_train: np.ndarray, n_states: int = 3, sticky_kappa: float = 14.0, n_iter: int = 12) -> dict:
    """Exact Student-t Sticky HMM EM from cells_part2.py, deterministically anchored by mu/scale ascending (0=Bear, 1=Chop, 2=Bull)."""
    x = r_train[:, None]
    T = len(r_train)
    q30, q70 = np.quantile(r_train, [0.30, 0.70])
    mu = np.array([[float(np.mean(r_train[r_train <= q30])), float(np.mean(r_train)), float(np.mean(r_train[r_train >= q70]))]])
    sd_all = max(float(np.std(r_train, ddof=1)), 1e-5)
    scale = np.array([[1.7 * sd_all, 1.0 * sd_all, 0.75 * sd_all]])
    nu = np.array([[4.5, 7.0, 10.0]])
    A = np.full((n_states, n_states), 0.03 / (n_states - 1))
    np.fill_diagonal(A, 0.97)
    pi0 = np.full(n_states, 1.0 / n_states)

    for _ in range(n_iter):
        log_B = student_t_logpdf(x, mu, scale, nu)
        B = np.exp(log_B - log_B.max(axis=1, keepdims=True)) + 1e-15
        alpha = np.zeros((T, n_states))
        scales = np.zeros(T)
        a_cur = pi0 * B[0]
        scales[0] = a_cur.sum()
        alpha[0] = a_cur / scales[0]
        for t in range(1, T):
            a_cur = (alpha[t - 1] @ A) * B[t]
            scales[t] = a_cur.sum()
            alpha[t] = a_cur / scales[t]

        beta = np.ones((T, n_states))
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / scales[t + 1]

        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-15)

        z2 = ((x - mu) / np.maximum(scale, 1e-8)) ** 2
        u = (nu + 1.0) / (nu + z2)
        wu = gamma * u
        mu = (wu * x).sum(axis=0, keepdims=True) / np.maximum(wu.sum(axis=0, keepdims=True), 1e-8)
        var_k = (wu * ((x - mu) ** 2)).sum(axis=0, keepdims=True) / np.maximum(gamma.sum(axis=0, keepdims=True), 1e-8)
        scale = np.sqrt(np.maximum(var_k, (0.15 * sd_all) ** 2))

        xi = alpha[:-1, :, None] * A[None, :, :] * (B[1:, None, :] * beta[1:, None, :])
        xi /= np.maximum(xi.sum(axis=(1, 2), keepdims=True), 1e-15)
        A = xi.sum(axis=0) + (sticky_kappa * np.eye(n_states) + 0.2)
        A /= A.sum(axis=1, keepdims=True)
        pi0 = np.maximum(gamma[0], 1e-6)
        pi0 /= pi0.sum()

    # Anchor states strictly by risk-adjusted drift mu/scale: 0 = Bear/Crash, 1 = Neutral/Chop, 2 = Bull
    score = mu[0] / np.maximum(scale[0], 1e-8)
    order = np.argsort(score)
    return {
        "mu": mu[:, order],
        "scale": scale[:, order],
        "nu": nu[:, order],
        "A": A[np.ix_(order, order)],
        "pi0": pi0[order],
    }


def compute_causal_gjr_garch(r_log: np.ndarray, burn: int = BURN, cap: int = CAP, refit_step: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Student-t GJR-GARCH(1,1): fits on [:t0], then recurses 1-step-ahead bar-by-bar."""
    n = len(r_log)
    r_pct = r_log * 100.0
    # Prior to burn, seed with trailing expanding/rolling std so burn-in z_t is well-defined for BOCPD/Hurst warmup
    sigma_prior_pct = np.full(n, np.nan)
    sigma_next_pct = np.full(n, np.nan)
    z_innov = np.zeros(n, dtype=np.float64)

    init_sd = max(float(np.std(r_pct[1:30], ddof=1)), 0.5)
    running_var = init_sd ** 2
    for t in range(1, burn):
        sigma_prior_pct[t] = np.sqrt(running_var)
        z_innov[t] = np.clip(r_pct[t] / max(sigma_prior_pct[t], 0.05), -8.0, 8.0)
        running_var = 0.94 * running_var + 0.06 * (r_pct[t] ** 2)
        sigma_next_pct[t] = np.sqrt(running_var)

    mu_p, omega_p, alpha_p, gamma_p, beta_p = 0.0, 0.02 * (init_sd ** 2), 0.05, 0.08, 0.85
    cur_var = running_var

    for t0 in range(burn, n, refit_step):
        t1 = min(t0 + refit_step, n)
        tr_start = max(1, t0 - cap)
        sub = r_pct[tr_start:t0]
        try:
            am = arch_model(sub, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="StudentsT", rescale=False)
            res = am.fit(disp="off", show_warning=False)
            pm = res.params
            mu_c = float(pm["mu"])
            om_c = float(pm["omega"])
            al_c = float(pm["alpha[1]"])
            ga_c = float(pm["gamma[1]"])
            be_c = float(pm["beta[1]"])
            if om_c > 0.0 and al_c >= 0.0 and be_c >= 0.0 and (al_c + 0.5 * ga_c + be_c) < 0.999:
                mu_p, omega_p, alpha_p, gamma_p, beta_p = mu_c, om_c, al_c, ga_c, be_c
                # Warm conditional variance strictly over [tr_start : t0) using locked params
                v_w = max(float(np.var(sub, ddof=1)), 1e-4)
                for r_hist in sub:
                    e_h = r_hist - mu_p
                    neg_h = 1.0 if e_h < 0.0 else 0.0
                    v_w = omega_p + (alpha_p + gamma_p * neg_h) * (e_h ** 2) + beta_p * v_w
                cur_var = max(v_w, 1e-4)
        except Exception:
            pass

        for t in range(t0, t1):
            # cur_var is Var(r_t | F_{t-1})
            sd_prior = np.sqrt(max(cur_var, 1e-4))
            sigma_prior_pct[t] = sd_prior
            e_t = r_pct[t] - mu_p
            z_innov[t] = float(np.clip(e_t / sd_prior, -8.0, 8.0))
            neg_t = 1.0 if e_t < 0.0 else 0.0
            # Update to Var(r_{t+1} | F_t), known after close t!
            cur_var = max(omega_p + (alpha_p + gamma_p * neg_t) * (e_t ** 2) + beta_p * cur_var, 1e-4)
            sigma_next_pct[t] = np.sqrt(cur_var)

    gjr_daily_sd = sigma_next_pct / 100.0  # decimal daily 1-step-ahead volatility known at close t
    return gjr_daily_sd, z_innov


def compute_causal_hmm_probs(r_log: np.ndarray, burn: int = BURN, cap: int = CAP, refit_step: int = 40) -> np.ndarray:
    """Strictly forward-filtered 3-state Student-t Sticky HMM probabilities [Bear, Chop, Bull] at bar t."""
    n = len(r_log)
    probs = np.full((n, 3), np.nan)
    params = None
    alpha_prev = np.full(3, 1.0 / 3.0)

    for t in range(burn, n):
        if (params is None) or ((t - burn) % refit_step == 0):
            tr_start = max(1, t - cap)
            params = fit_student_t_sticky_hmm_sharpe_anchored(r_log[tr_start:t], n_states=3, sticky_kappa=14.0, n_iter=12)
            log_B_h = student_t_logpdf(r_log[tr_start:t, None], params["mu"], params["scale"], params["nu"])
            B_h = np.exp(log_B_h - log_B_h.max(axis=1, keepdims=True)) + 1e-15
            A_m = params["A"]
            a_c = params["pi0"] * B_h[0]
            a_c /= a_c.sum()
            for k in range(1, len(B_h)):
                a_c = (a_c @ A_m) * B_h[k]
                a_c /= a_c.sum()
            alpha_prev = a_c

        log_b = student_t_logpdf(np.array([[r_log[t]]]), params["mu"], params["scale"], params["nu"])[0]
        b_t = np.exp(log_b - log_b.max()) + 1e-15
        a_c = (alpha_prev @ params["A"]) * b_t
        alpha_prev = a_c / a_c.sum()
        probs[t] = alpha_prev
    return probs


def compute_causal_bocpd_on_z(z_innov: np.ndarray, hazard: float = 1.0 / 75.0, r_max: int = 150) -> np.ndarray:
    """Exact conjugate Student-t BOCPD (cells_part2.py) on GJR-GARCH standardized innovations z_t."""
    n = len(z_innov)
    mu0, kappa0, alpha0, beta0 = 0.0, 1.0, 2.0, 1.5
    R_curr = np.zeros(r_max + 1, dtype=np.float64)
    R_curr[0] = 1.0
    mu_arr = np.array([mu0])
    kappa_arr = np.array([kappa0])
    alpha_arr = np.array([alpha0])
    beta_arr = np.array([beta0])
    p_break5 = np.zeros(n, dtype=np.float64)

    for t in range(1, n):
        xt = float(z_innov[t])
        df_t = 2.0 * alpha_arr
        pred_sd = np.sqrt(np.maximum(beta_arr * (kappa_arr + 1.0) / (alpha_arr * kappa_arr), 1e-8))
        log_pi = student_t_logpdf(np.array([[xt]]), mu_arr[None, :], pred_sd[None, :], df_t[None, :])[0]
        pi_pred = np.exp(np.clip(log_pi - log_pi.max(), -40.0, 0.0))

        L_c = len(mu_arr)
        growth = R_curr[:L_c] * pi_pred * (1.0 - hazard)
        cp = float(np.sum(R_curr[:L_c] * pi_pred * hazard))
        keep = min(L_c, r_max)
        R_next = np.zeros(min(L_c + 1, r_max + 1), dtype=np.float64)
        R_next[0] = cp
        R_next[1 : keep + 1] = growth[:keep]
        R_next /= max(float(R_next.sum()), 1e-16)

        R_curr = np.zeros(r_max + 1, dtype=np.float64)
        R_curr[: len(R_next)] = R_next
        p_break5[t] = float(R_curr[:6].sum())

        kappa_new = kappa_arr[:keep] + 1.0
        mu_new = (kappa_arr[:keep] * mu_arr[:keep] + xt) / kappa_new
        alpha_new = alpha_arr[:keep] + 0.5
        beta_new = beta_arr[:keep] + 0.5 * kappa_arr[:keep] * ((xt - mu_arr[:keep]) ** 2) / kappa_new
        mu_arr = np.concatenate([[mu0], mu_new])
        kappa_arr = np.concatenate([[kappa0], kappa_new])
        alpha_arr = np.concatenate([[alpha0], alpha_new])
        beta_arr = np.concatenate([[beta0], beta_new])

    return p_break5


def compute_all_signals_causal(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute all 6 strategy position series (pos[t] governs return t -> t+1) strictly causally."""
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    r_log = np.zeros(n, dtype=np.float64)
    r_log[1:] = np.diff(np.log(closes))

    gjr_sd, z_innov = compute_causal_gjr_garch(r_log, burn=BURN, cap=CAP, refit_step=20)
    hmm_probs = compute_causal_hmm_probs(r_log, burn=BURN, cap=CAP, refit_step=40)
    bocpd_bp = compute_causal_bocpd_on_z(z_innov, hazard=1.0 / 75.0, r_max=150)

    # Causal rolling semivariance (21d), GJR vol z-score (252d), and SMAs
    s_close = pd.Series(closes)
    s_r = pd.Series(r_log)
    sma20 = s_close.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    sma50 = s_close.rolling(50, min_periods=50).mean().to_numpy(dtype=np.float64)
    sma200 = s_close.rolling(200, min_periods=200).mean().to_numpy(dtype=np.float64)
    ret_4d = s_r.rolling(4, min_periods=4).sum().to_numpy(dtype=np.float64)
    ret_5d = s_r.rolling(5, min_periods=5).sum().to_numpy(dtype=np.float64)
    ret_21d = s_r.rolling(21, min_periods=21).sum().to_numpy(dtype=np.float64)
    ret_63d = s_r.rolling(63, min_periods=63).sum().to_numpy(dtype=np.float64)

    up_semi = np.sqrt((s_r.clip(lower=0.0) ** 2).rolling(21, min_periods=10).mean() * ANN_FACTOR).to_numpy(dtype=np.float64)
    dn_semi = np.sqrt((s_r.clip(upper=0.0) ** 2).rolling(21, min_periods=10).mean() * ANN_FACTOR).to_numpy(dtype=np.float64)

    log_gjr = pd.Series(np.log(np.maximum(gjr_sd * np.sqrt(ANN_FACTOR), 1e-6)))
    gjr_vol_z = ((log_gjr - log_gjr.rolling(252, min_periods=60).mean()) / log_gjr.rolling(252, min_periods=60).std(ddof=1).clip(lower=1e-8)).fillna(0.0).to_numpy(dtype=np.float64)

    pos_out = {s: np.zeros(n, dtype=np.float64) for s in STRATS}
    pos_out["0_Buy_Hold_504d"][BURN - 1 : n - 1] = 1.0

    # Cached weekly (5-day) Hurst evaluations on [t - 503 : t + 1] (and 1463d where available for Strict control)
    cur_f0_f1_os = 0.0
    cur_v3_sizer = 0.0
    cur_strict_1463 = 0.0
    cur_h_dfa_z = 0.50
    cur_h_ksta_z = 0.50

    reg_pos_curr = 0.0
    days_held_reg = 99
    comb_pos_curr = 0.0
    days_held_comb = 99

    for t in range(BURN - 1, n - 1):
        # Update Hurst state every 5 trading days
        if (t - (BURN - 1)) % 5 == 0:
            p_504 = closes[t - BURN + 1 : t + 1]
            r_504 = np.diff(np.log(p_504))
            z_504 = z_innov[t - BURN + 2 : t + 1]

            f0_504 = _filter0_ok(p_504, r_504, sma_win=200, drift_win=126)
            f1_504_ok = _passes_f1_v3(r_504)[0]
            cur_f0_f1_os = 1.0 if (f0_504 and f1_504_ok) else 0.0

            # Standalone V3 Sizer (504d; if >=1463 bars available, includes 1463d f1_v3 check identically)
            f1_long_ok = _passes_f1_v3(np.diff(np.log(closes[t - 1463 + 1 : t + 1])))[0] if (t >= 1462) else f1_504_ok
            cur_v3_sizer = 0.0
            if f0_504 and f1_504_ok and f1_long_ok:
                hd_raw, _, _ = fit_dfa_m(r_504, poly_order=2, scales=DFA_504_SCALES)
                if hd_raw >= 0.47:
                    hk_raw = fit_ksta(r_504, scales=(1, 2, 4, 8), compute_ci=False)[0]
                    sh_raw = _shuf_dfa2(r_504, DFA_504_SCALES, n_perm=19, seed=42)
                    cur_v3_sizer = 1.0 if (hd_raw >= 0.52 and hk_raw >= 0.52 and hd_raw > float(np.mean(sh_raw))) else 0.5

            # GJR-GARCH Standardized Hurst (pure Joseph persistence after stripping volatility clustering!)
            cur_h_dfa_z, _, _ = fit_dfa_m(z_504, poly_order=2, scales=DFA_504_SCALES)
            cur_h_ksta_z = fit_ksta(z_504, scales=(1, 2, 4, 8), compute_ci=False)[0]

            # Control: Locked 1,463d Strict Gate (0.0 when <1,463 history or killed)
            if t >= 1462:
                cur_strict_1463 = 1.0 if run_hurst_gate(closes[t - 1463 + 1 : t + 1], seed=42, timeframe="1d")["verified"] else 0.0
            else:
                cur_strict_1463 = 0.0

        pos_out["1_Hurst_Only_OneSided"][t] = cur_f0_f1_os
        pos_out["2_Hurst_Only_V3_Sizer"][t] = cur_v3_sizer

        # --- Engine 3: Sticky HMM + BOCPD + GJR-GARCH (with 3-4 Day Breakout Ignition + FOMO Semivariance Shield) ---
        sd_d = max(float(gjr_sd[t]) if np.isfinite(gjr_sd[t]) else 0.015, 0.004)
        p_bear = float(hmm_probs[t, 0]) if np.isfinite(hmm_probs[t, 0]) else 0.33
        bp = float(bocpd_bp[t])
        vz = float(gjr_vol_z[t])
        downside_dom = bool(dn_semi[t] > up_semi[t] * 1.05)

        # Fast 3-4 day momentum ignition (answers user's 3-4 day question!)
        ignition_4d = (
            (ret_4d[t] > 1.75 * (2.0 * sd_d))
            and (closes[t] > sma20[t])
            and (not downside_dom)
            and (p_bear < 0.45)
        )
        # Core Bull regime
        core_bull = (
            (closes[t] > sma50[t])
            and ((ret_63d[t] > 0.0) or (closes[t] > sma200[t]))
            and (p_bear < 0.45)
        )
        # Fast Downside Crash / Breakdown Override
        crash_override = (
            ((ret_5d[t] < -2.0 * (np.sqrt(5.0) * sd_d)) and downside_dom and ((bp > 0.22) or (vz > 1.0)))
            or ((p_bear > 0.55) and (closes[t] < sma50[t]))
            or ((closes[t] < sma50[t]) and (ret_21d[t] < -0.08))
        )

        if crash_override:
            target_reg = 0.0
        elif ignition_4d:
            target_reg = 1.0
        elif core_bull:
            # Trim size only when volatility spike is DOWNSIDE-dominated (FOMO upside breakouts keep 1.0!)
            target_reg = 0.65 if (vz > 1.0 and downside_dom) else 1.0
        else:
            target_reg = 0.0

        # 5-day minimum hold hysteresis unless crash_override or 4d ignition fires
        if crash_override or (ignition_4d and reg_pos_curr == 0.0):
            reg_pos_curr = target_reg
            days_held_reg = 1
        elif abs(target_reg - reg_pos_curr) > 1e-6:
            if days_held_reg >= 5:
                reg_pos_curr = target_reg
                days_held_reg = 1
            else:
                days_held_reg += 1
        else:
            days_held_reg += 1

        pos_out["3_Regime_HMM_BOCPD_GARCH"][t] = reg_pos_curr

        # --- Engine 4: Combined HMM + BOCPD + GJR-GARCH + GJR-Standardized Hurst Conviction Modulator ---
        h_z_blend = 0.5 * cur_h_dfa_z + 0.5 * cur_h_ksta_z
        if target_reg == 0.0 or crash_override:
            target_comb = 0.0
        elif ignition_4d and bp > 0.12:
            # Fast 3-4 day BOCPD regime break overrides slow 504d Hurst lag!
            target_comb = 1.0
        elif cur_h_dfa_z < 0.46 and cur_h_ksta_z < 0.46:
            # Anti-persistent chop veto on GARCH-standardized innovations
            target_comb = 0.0
        elif h_z_blend < 0.49:
            target_comb = round(0.5 * target_reg, 4)
        elif h_z_blend >= 0.53 and (not downside_dom):
            target_comb = 1.0
        else:
            target_comb = target_reg

        if crash_override or (ignition_4d and bp > 0.12 and comb_pos_curr == 0.0):
            comb_pos_curr = target_comb
            days_held_comb = 1
        elif abs(target_comb - comb_pos_curr) > 1e-6:
            if days_held_comb >= 5:
                comb_pos_curr = target_comb
                days_held_comb = 1
            else:
                days_held_comb += 1
        else:
            days_held_comb += 1

        pos_out["4_Combined_Regime_GARCH_HurstMod"][t] = comb_pos_curr
        pos_out["5_Combined_Hard_Strict_Hurst_AND"][t] = reg_pos_curr if (cur_strict_1463 > 0.5) else 0.0

    return pos_out


def evaluate_positions(name: str, label: str, df: pd.DataFrame, pos_map: dict[str, np.ndarray]) -> dict:
    dates = df.index
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    daily_simple = np.zeros(n, dtype=np.float64)
    daily_simple[1:] = closes[1:] / closes[:-1] - 1.0

    wf_dates = dates[BURN:]
    wf_days = len(wf_dates)

    strat_summary = {}
    series_out = {}
    campaigns_all = {}

    for s in STRATS:
        pos_arr = pos_map[s]
        ret_net = np.zeros(n, dtype=np.float64)
        prev_p = 0.0
        notional_days = 0.0
        camps = []
        open_eq = 1.0
        open_turn = 0.0
        open_d = 0

        for t in range(BURN - 1, n - 1):
            p = float(pos_arr[t])
            r_next = daily_simple[t + 1]
            dpos = abs(p - prev_p)
            notional_days += p
            r_adj = p * r_next
            if dpos > 0.0 and (s != "0_Buy_Hold_504d" or prev_p == 0.0):
                r_adj = (1.0 + r_adj) * (1.0 - dpos * COST_ONEWAY) - 1.0
            ret_net[t + 1] = r_adj

            if p > 0.0:
                if prev_p == 0.0:
                    open_eq = 1.0
                    open_turn = dpos
                    open_d = 0
                else:
                    open_turn += dpos
                open_eq *= (1.0 + p * r_next)
                open_d += 1
            elif prev_p > 0.0:
                open_turn += dpos
                net_38 = open_eq * (1.0 - open_turn * 0.0019) - 1.0
                camps.append({"ret_pct": 100.0 * net_38, "pnl_10k_38bps": 10000.0 * net_38, "days": open_d})
            prev_p = p

        if prev_p > 0.0 and open_d > 0:
            open_turn += prev_p
            net_38 = open_eq * (1.0 - open_turn * 0.0019) - 1.0
            camps.append({"ret_pct": 100.0 * net_38, "pnl_10k_38bps": 10000.0 * net_38, "days": open_d})

        ser = pd.Series(ret_net[BURN:], index=wf_dates, name=f"{name}_{s}")
        series_out[s] = ser
        campaigns_all[s] = camps

        pnls = [c["pnl_10k_38bps"] for c in camps]
        rets = [c["ret_pct"] for c in camps]
        wins = [x for x in pnls if x > 0]
        strat_summary[s] = {
            "avg_exposure_pct": round(100.0 * notional_days / max(wf_days, 1), 1),
            "n_campaigns": len(camps),
            "legs_ge_15pct": int(sum(1 for x in rets if x >= 15.0)),
            "max_campaign_pct": round(float(max(rets)), 2) if rets else 0.0,
            "win_rate_pct": round(100.0 * len(wins) / len(pnls), 1) if pnls else None,
            "avg_net_pnl_10k_38bps": round(float(np.mean(pnls)), 2) if pnls else None,
            "full": _perf_metrics(ser, ANN_FACTOR),
        }

    return {
        "asset": name,
        "label": label,
        "wf_start": str(wf_dates[0].date()),
        "wf_end": str(wf_dates[-1].date()),
        "wf_days": int(wf_days),
        "strategies": strat_summary,
        "campaigns_raw": campaigns_all,
        "_series": series_out,
    }


def verify_full_stack_causality(df: pd.DataFrame, base_pos: dict[str, np.ndarray]) -> int:
    """Shock final 25 bars by +50% and verify ZERO change across all earlier bars [BURN-1 : n-30] for all 6 engines."""
    shock_df = df.copy()
    for col in ["Open", "High", "Low", "Close"]:
        shock_df.iloc[-25:, shock_df.columns.get_loc(col)] *= 1.50
    shock_pos = compute_all_signals_causal(shock_df)
    cutoff = len(df) - 30
    diffs = 0
    for s in STRATS:
        diffs += int(np.sum(np.abs(shock_pos[s][BURN - 1 : cutoff] - base_pos[s][BURN - 1 : cutoff]) > 1e-12))
    return diffs


def build_portfolio_views(stocks: list[dict]) -> dict:
    all_idx = sorted({dt for a in stocks for dt in a["_series"]["0_Buy_Hold_504d"].index})
    idx = pd.DatetimeIndex(all_idx)
    # Common window where ALL 10 stocks (including PLTR post-504d burn-in) are simultaneously active
    common_start = max(a["_series"]["0_Buy_Hold_504d"].index[0] for a in stocks)
    common_mask = idx >= common_start
    post2024_mask = idx > pd.Timestamp("2024-06-30")

    out = {
        "full_wf_start": str(idx[0].date()),
        "common_all10_start": str(common_start.date()),
        "wf_end": str(idx[-1].date()),
        "strategies": {},
    }

    for s in STRATS:
        cols = [a["_series"][s].reindex(idx) for a in stocks]
        port_ret = pd.concat(cols, axis=1).mean(axis=1, skipna=True).fillna(0.0)
        m_full = _perf_metrics(port_ret, ANN_FACTOR)
        m_comm = _perf_metrics(port_ret[common_mask], ANN_FACTOR)
        m_oos = _perf_metrics(port_ret[post2024_mask], ANN_FACTOR)

        # Independent reverify log-wealth check
        arr = port_ret.to_numpy(dtype=np.float64)
        ref_lw = float(np.sum(np.log1p(arr)))
        assert abs(m_full["cagr_pct"] - round(100.0 * (np.exp(ref_lw * (ANN_FACTOR / len(arr))) - 1.0), 2)) <= 0.01

        all_camps = [c for a in stocks for c in a["campaigns_raw"][s]]
        pnls = [c["pnl_10k_38bps"] for c in all_camps]
        rets = [c["ret_pct"] for c in all_camps]
        wins = [x for x in pnls if x > 0]
        cagrs = [a["strategies"][s]["full"]["cagr_pct"] for a in stocks]
        f1_cagrs = [a["strategies"]["1_Hurst_Only_OneSided"]["full"]["cagr_pct"] for a in stocks]

        out["strategies"][s] = {
            "avg_exposure_pct": round(float(np.mean([a["strategies"][s]["avg_exposure_pct"] for a in stocks])), 1),
            "total_campaigns": len(camps := all_camps),
            "legs_ge_15pct": int(sum(1 for x in rets if x >= 15.0)),
            "win_rate_pct": round(100.0 * len(wins) / len(pnls), 1) if pnls else None,
            "avg_net_pnl_10k_38bps": round(float(np.mean(pnls)), 2) if pnls else None,
            "stocks_positive": int(sum(1 for c in cagrs if c > 0.0)),
            "stocks_beating_hurst_only": int(sum(1 for c, h in zip(cagrs, f1_cagrs) if c > h)),
            "full_active_port": m_full,
            "common_all10_port": m_comm,
            "post_2024_06_port": m_oos,
        }
    return out


def format_md(port: dict, stocks: list[dict], c_diffs: int, elapsed: float) -> str:
    lines = [
        "# Part 2: Side-by-Side Trial — Standalone Hurst vs `Sticky HMM + BOCPD + GJR-GARCH` vs Combined Stack",
        "",
        f"- **10 Trial Stocks:** `RR.L, BE, TSLA, INTC, ORCL, JPM, SHEL, GOOGL, PLTR, AMD` (`504`-day causal burn-in).",
        f"- **Full Active Span:** `{port['full_wf_start']}` -> `{port['wf_end']}` | **All-10 Simultaneous Span (incl. `PLTR`):** `{port['common_all10_start']}` -> `{port['wf_end']}`.",
        f"- **Verification:** `+50%` final-25-bar future-shock causality diffs across HMM + BOCPD + GJR-GARCH + Hurst = `{c_diffs}` | Runtime = `{elapsed:.1f}s`.",
        "",
        "## 1. Equal-Weight Portfolio Comparison",
        "",
        "| Engine | Avg Exposure | Full CAGR (2015-2026) | Full Sharpe | Full MaxDD | All-10 Common CAGR (2022.10-2026.11) | Common Sharpe | Common MaxDD | +15% Swings Captured | Campaigns (Win% / Avg $10k PnL) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in STRATS:
        d = port["strategies"][s]
        f = d["full_active_port"]
        cm = d["common_all10_port"]
        c_str = f"{d['total_campaigns']} ({d['win_rate_pct']}% / ${d['avg_net_pnl_10k_38bps']:+.0f})" if d["total_campaigns"] else "0 (N/A)"
        lines.append(
            f"| `{s}` | {d['avg_exposure_pct']:.1f}% | **{f['cagr_pct']:+.2f}%** | **{f['sharpe']:.3f}** | "
            f"{f['max_dd_pct']:.2f}% | **{cm['cagr_pct']:+.2f}%** | **{cm['sharpe']:.3f}** | "
            f"{cm['max_dd_pct']:.2f}% | **{d['legs_ge_15pct']}** | {c_str} |"
        )

    lines.extend([
        "",
        "## 2. Per-Stock Side-by-Side CAGR, MaxDD & `+15%` Swings Captured (`504d` Burn-In)",
        "",
        "| Ticker | WF Start | `0_Buy_Hold` | `1_Hurst_OneSided` | `2_Hurst_V3_Sizer` | `3_HMM_BOCPD_GARCH` | `4_Combined_Full_Stack` | `+15%` Legs (`Hurst` vs `Combined`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for a in stocks:
        st = a["strategies"]
        def _cell(k: str) -> str:
            m = st[k]["full"]
            return f"{m['cagr_pct']:+.2f}% ({m['max_dd_pct']:.1f}%)"
        l_h = st["1_Hurst_Only_OneSided"]["legs_ge_15pct"]
        l_c = st["4_Combined_Regime_GARCH_HurstMod"]["legs_ge_15pct"]
        lines.append(
            f"| **{a['asset']}** | {a['wf_start']} | {_cell('0_Buy_Hold_504d')} | {_cell('1_Hurst_Only_OneSided')} | "
            f"{_cell('2_Hurst_Only_V3_Sizer')} | {_cell('3_Regime_HMM_BOCPD_GARCH')} | "
            f"**{_cell('4_Combined_Regime_GARCH_HurstMod')}** | `{l_h}` vs **`{l_c}`** |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    manifest = json.loads((DATA_DIR / "fetch_manifest.json").read_text(encoding="utf-8"))
    stocks: list[dict] = []
    c_diffs = 0

    for i, tk in enumerate(manifest["selected_tickers"]):
        info = manifest["equities"][tk]
        df = load_csv(Path(info["file"]))
        pos_map = compute_all_signals_causal(df)
        if i == 0:
            c_diffs = verify_full_stack_causality(df, pos_map)
            assert c_diffs == 0, f"Full-stack causality leak on {tk}: {c_diffs}"
        res = evaluate_positions(tk, info["label"], df, pos_map)
        stocks.append(res)
        st = res["strategies"]
        print(
            f"[{i+1:2d}/10 {tk:6s}] wf={res['wf_days']:4d}d | "
            f"BH={st['0_Buy_Hold_504d']['full']['cagr_pct']:+6.2f}% | "
            f"HurstOS={st['1_Hurst_Only_OneSided']['full']['cagr_pct']:+6.2f}% | "
            f"HurstV3={st['2_Hurst_Only_V3_Sizer']['full']['cagr_pct']:+6.2f}% | "
            f"RegimeGARCH={st['3_Regime_HMM_BOCPD_GARCH']['full']['cagr_pct']:+6.2f}% | "
            f"COMBINED={st['4_Combined_Regime_GARCH_HurstMod']['full']['cagr_pct']:+6.2f}% "
            f"(+15% legs: {st['4_Combined_Regime_GARCH_HurstMod']['legs_ge_15pct']})",
            flush=True,
        )

    port = build_portfolio_views(stocks)
    elapsed = time.time() - t0
    clean = [{k: v for k, v in a.items() if not k.startswith("_") and k != "campaigns_raw"} for a in stocks]
    OUT_JSON.write_text(json.dumps({"portfolio": port, "stocks": clean, "causality_diffs": c_diffs}, indent=2), encoding="utf-8")
    OUT_MD.write_text(format_md(port, clean, c_diffs, elapsed), encoding="utf-8")
    print(f"DONE Part 2 in {elapsed:.1f}s | Causality diffs: {c_diffs} -> {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
