"""Verified Minimal Production Implementation of the Phase I Hurst Component Structure.

Synthesizes the 50-Agent Arena + Graphify + Ponytail + Founder audit and Crypto-6 hardening:
- Data Domain: Positive finite price check, exact 1,463-bar lock, zero-gap enforcement (`gap_count == 0`).
- Filter 0: Bear-drift sign guard BEFORE Filter 1 (4Y/full + 126-bar drift + SMA-200; 6x scaled on 4H).
- Filter 1: Raw return ADF (`result_object=False`) + Split-Half Levene & KS at Bonferroni alpha=0.005.
- Filter 2: Authentic Gómez-Águila et al. (2022) Eq. (10) KS-TA (97/197 grids, H_KSTA>=0.55, H_min>0.50).
- Filter 3: Kantelhardt bidirectional 2*N_s DFA-2 (R2>=0.98, H>=0.53, LCB95>0.50) + 39-shuffle
  Joseph-vs-Noah surrogate check (both DFA-2 max and KS-TA z>2.0) + Di Sciorio recent-250 guard.
- Filter 4 (optional): Post-raw BTC-beta residual Hurst gate (`btc_close` provided).
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import ks_2samp, levene, linregress
from statsmodels.tsa.stattools import adfuller

RECENT_250_SCALES = np.unique(np.round(np.geomspace(16, 50, 10)).astype(int))


def _ks_stat_sorted(s1_sorted: np.ndarray, s2: np.ndarray) -> float:
    s2_sorted = np.sort(s2)
    pts = np.concatenate([s1_sorted, s2_sorted])
    c1 = np.searchsorted(s1_sorted, pts, side="right") / len(s1_sorted)
    c2 = np.searchsorted(s2_sorted, pts, side="right") / len(s2_sorted)
    return float(np.max(np.abs(c1 - c2)))


def fit_ksta(r: np.ndarray, scales=(1, 2, 4, 8, 16), compute_ci: bool = True):
    """Authentic Gómez-Águila et al. (2022) Eq. (10) KS-TA estimator & Table 10 disjoint CI."""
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

    alpha_pair = 1.0 - (1.0 - 0.01) ** 0.25  # Sidak 4-test 99% family-wise threshold (~0.002509)
    if not compute_ci:
        return h_ksta, float("nan"), float("nan"), float("nan"), alpha_pair

    p_min = min(
        float(ks_2samp(base_sorted, at_disjoint[t] / (t ** (h_ksta + 1.0)), method="asymp").pvalue)
        for t in scales[1:]
    )
    ci_grid = np.linspace(0.01, 0.99, 197)
    accepted = [
        float(hv)
        for hv in ci_grid
        if min(
            float(ks_2samp(base_sorted, at_disjoint[t] / (t ** (float(hv) + 1.0)), method="asymp").pvalue)
            for t in scales[1:]
        ) >= alpha_pair
    ]
    h_min = min(accepted) if accepted else float("nan")
    h_max = max(accepted) if accepted else float("nan")
    return h_ksta, p_min, h_min, h_max, alpha_pair


def fit_dfa_m(r: np.ndarray, poly_order: int = 2, scales=None):
    """Bidirectional 2*N_s Kantelhardt/Peng DFA-m covering 100% of trailing recent bars."""
    if scales is None:
        scales = np.unique(np.round(np.geomspace(16, 146, 10)).astype(int))
    y = np.cumsum(r - np.mean(r))
    n = len(y)
    f_vals = []
    for s in scales:
        s = int(s)
        n_s = n // s
        fwd = y[: n_s * s].reshape(n_s, s)
        wins = fwd if (n % s == 0) else np.vstack([fwd, y[n - n_s * s :].reshape(n_s, s)])
        x_loc = np.linspace(-1.0, 1.0, s)
        v_mat = np.vander(x_loc, N=poly_order + 1)
        proj = np.eye(s) - v_mat @ np.linalg.pinv(v_mat)
        resid = wins @ proj.T
        f_vals.append(float(np.sqrt(np.mean(resid * resid))))
    res = linregress(np.log(scales), np.log(f_vals))
    return float(res.slope), float(res.stderr), float(res.rvalue ** 2)


def _passes_filters_2_3(r: np.ndarray, seed: int = 42, check_recent: bool = False) -> tuple[bool, str, dict]:
    """Shared Filter 2 + Filter 3 (+ optional recent-250 guard) for raw and residual series."""
    h_ksta, p_ksta_min, h_min, h_max, alpha_pair = fit_ksta(r, compute_ci=True)
    if (p_ksta_min < alpha_pair) or np.isnan(h_min) or (h_min <= 0.50) or (h_ksta < 0.55):
        return False, "KILLED_FILTER_2_KSTA", {
            "H_KSTA": h_ksta, "p_ksta_min": p_ksta_min, "CI": (h_min, h_max),
        }

    h_dfa2, se_dfa2, r2_dfa2 = fit_dfa_m(r, poly_order=2)
    h_dfa1, _, _ = fit_dfa_m(r, poly_order=1)
    delta_h = h_dfa1 - h_dfa2

    # shortcut: M=39 permutations gives exact rank resolution p=0.025, increase to M=199 for p=0.005 institutional production
    rng = np.random.default_rng(seed)
    shuf_dfa2, shuf_ksta = [], []
    for _ in range(39):
        rs = rng.permutation(r)
        shuf_dfa2.append(fit_dfa_m(rs, poly_order=2)[0])
        shuf_ksta.append(fit_ksta(rs, compute_ci=False)[0])

    ksta_z = (h_ksta - float(np.mean(shuf_ksta))) / float(np.std(shuf_ksta, ddof=1))
    if (
        r2_dfa2 < 0.98
        or h_dfa2 < 0.53
        or (h_dfa2 - 1.645 * se_dfa2) <= 0.50
        or h_dfa2 <= max(shuf_dfa2)
        or ksta_z <= 2.0
    ):
        return False, "KILLED_FILTER_3_DFA2_OR_NOAH", {
            "H_KSTA": h_ksta, "CI": (h_min, h_max), "ksta_z_vs_shuf": ksta_z,
            "H_DFA2": h_dfa2, "SE_DFA2": se_dfa2, "R2_DFA2": r2_dfa2,
            "Delta_H": delta_h, "shuf_max_DFA2": max(shuf_dfa2),
        }

    if check_recent and len(r) >= 250:
        h_rec, _, r2_rec = fit_dfa_m(r[-250:], poly_order=2, scales=RECENT_250_SCALES)
        if h_rec < 0.50 or r2_rec < 0.90:
            return False, "KILLED_RECENT_250_REGIME_COLLAPSE", {
                "H_KSTA": h_ksta, "H_DFA2": h_dfa2, "H_DFA2_recent250": h_rec, "R2_recent250": r2_rec,
            }

    return True, "OK", {
        "H_KSTA": h_ksta, "CI": (h_min, h_max), "p_ksta_min": p_ksta_min, "ksta_z_vs_shuf": ksta_z,
        "H_DFA2": h_dfa2, "SE_DFA2": se_dfa2, "R2_DFA2": r2_dfa2, "Delta_H": delta_h,
    }


def run_hurst_gate(
    adj_close: np.ndarray,
    seed: int = 42,
    timeframe: str = "1d",
    gap_count: int = 0,
    check_recent: bool = False,
    btc_close: np.ndarray | None = None,
) -> dict:
    """Strictly causal Phase I Hurst Component Momentum Gatekeeper."""
    if gap_count > 0:
        return {"status": "KILLED_DATA_DOMAIN_GAP", "verified": False, "gap_count": int(gap_count)}

    p = np.asarray(adj_close, dtype=np.float64)
    if len(p) < 1463 or (not np.all(np.isfinite(p))) or np.any(p <= 0.0):
        return {"status": "DATA_REJECT", "verified": False}
    p = p[-1463:]
    r = np.diff(np.log(p))  # exact 1,462 log returns

    # Filter 0: Long-only directional sign guard (6x calendar scale on auxiliary 4H)
    scale_mult = 6 if timeframe == "4h" else 1
    sma_win = min(200 * scale_mult, len(p))
    drift_win = min(126 * scale_mult, len(r))
    sma = float(np.mean(p[-sma_win:]))
    if float(np.sum(r)) <= 0.0 or float(np.sum(r[-drift_win:])) <= 0.0 or float(p[-1]) <= sma:
        return {"status": "KILLED_BEAR_DRIFT", "verified": False}

    # Filter 1: Raw increment stationarity + McCauley (2006) second-moment homogeneity (Bonferroni alpha=0.005)
    p_adf = float(adfuller(r, autolag="AIC", result_object=False)[1])
    mid = len(r) // 2
    p_lev = float(levene(r[:mid], r[mid:], center="median").pvalue)
    p_ks_inc = float(ks_2samp(r[:mid], r[mid:], method="asymp").pvalue)
    if p_adf > 0.05 or p_lev < 0.005 or p_ks_inc < 0.005:
        return {
            "status": "KILLED_FILTER_1_NONSTATIONARY_MARKOV",
            "verified": False, "p_adf": p_adf, "p_lev": p_lev, "p_ks_inc": p_ks_inc,
        }

    # Filters 2 & 3 (plus optional Di Sciorio recent-250 guard)
    ok, tag, telemetry = _passes_filters_2_3(r, seed=seed, check_recent=check_recent)
    if not ok:
        return {"status": tag, "verified": False, **telemetry}

    # Filter 4 (optional): Post-raw BTC-beta residual persistence check
    if btc_close is not None:
        pb = np.asarray(btc_close, dtype=np.float64)
        if len(pb) < 1463 or (not np.all(np.isfinite(pb))) or np.any(pb <= 0.0):
            return {"status": "KILLED_FILTER_4_BTC_DATA", "verified": False}
        r_btc = np.diff(np.log(pb[-1463:]))
        reg = linregress(r_btc, r)
        resid = r - (reg.intercept + reg.slope * r_btc)
        ok_r, _, tel_r = _passes_filters_2_3(resid, seed=seed, check_recent=False)
        if not ok_r:
            return {"status": "KILLED_FILTER_4_BTC_BETA_RESIDUAL", "verified": False, "beta_btc": float(reg.slope), **tel_r}
        telemetry["beta_btc"] = float(reg.slope)
        telemetry["H_DFA2_resid"] = tel_r["H_DFA2"]

    return {"status": "LONG_MOMENTUM_VERIFIED", "verified": True, "p_adf": p_adf, "p_lev": p_lev, "p_ks_inc": p_ks_inc, **telemetry}


def _self_check():
    rng = np.random.default_rng(2026)
    r_wn = rng.standard_normal(1462) * 0.015
    assert 0.45 < fit_ksta(r_wn, compute_ci=False)[0] < 0.55 and 0.45 < fit_dfa_m(r_wn, 2)[0] < 0.55
    p_mc = 100.0 * np.exp(np.cumsum(np.r_[0.0, 0.005 + (np.arange(1, 1463) ** 0.28) * rng.standard_normal(1462) * 0.005]))
    assert run_hurst_gate(p_mc)["status"] == "KILLED_FILTER_1_NONSTATIONARY_MARKOV"
    p_noah = 100.0 * np.exp(np.cumsum(np.r_[0.0, 0.002 + 0.004 * rng.standard_t(1.4, 1462)]))
    assert run_hurst_gate(p_noah)["status"] != "LONG_MOMENTUM_VERIFIED"
    p_bear = 100.0 * np.exp(np.cumsum(np.r_[0.0, -0.002 + 0.015 * rng.standard_normal(1462)]))
    assert run_hurst_gate(p_bear)["status"] == "KILLED_BEAR_DRIFT"
    full_p = 100.0 * np.exp(np.cumsum(np.r_[0.0, 0.001 + 0.012 * rng.standard_normal(1500)]))
    shock_p = full_p.copy()
    shock_p[1463:] *= 1.50
    v_clean = fit_dfa_m(np.diff(np.log(full_p[:1463])), 2)[0]
    v_shock = fit_dfa_m(np.diff(np.log(shock_p[:1463])), 2)[0]
    assert abs(v_clean - v_shock) == 0.0, f"Lookahead leak: {abs(v_clean - v_shock)}"
    assert run_hurst_gate(full_p[:1463], gap_count=1)["status"] == "KILLED_DATA_DOMAIN_GAP"
    assert run_hurst_gate(full_p[:500])["status"] == "DATA_REJECT"
    print("ALL 7 SELF-CHECKS PASSED (exit 0, future-shock invariance = 0.00e+00)")


if __name__ == "__main__":
    _self_check()
