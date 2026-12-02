"""Exact A/B test on the 7 Crypto coins (1d, 90d cap): Without Sticky HMM vs With Sticky HMM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_crypto7_1d_vs_4h import (  # noqa: E402
    ALL7_START,
    COMMON_START,
    DATA_DIR,
    YTD_START,
    eval_pos_to_daily_utc,
    load_crypto_csv,
    precompute_coin_features,
    simulate_crypto_campaign,
)
from run_trial10_combined_regime_garch_hurst import compute_causal_hmm_probs  # noqa: E402
from run_walkforward_hurst import _perf_metrics  # noqa: E402


def simulate_with_sticky_hmm(sym: str, feat: dict, btc_feat: dict, hmm_p: np.ndarray, btc_hmm_p: np.ndarray, max_hold_days: int = 90) -> np.ndarray:
    idx = feat["index"]
    closes = feat["closes"]
    n = len(closes)
    burn = feat["burn"]
    cooldown_bars = 4

    btc_idx = btc_feat["index"]
    btc_p_bear_s = pd.Series(btc_hmm_p[:, 0], index=btc_idx).reindex(idx, method="ffill").fillna(0.33).to_numpy(dtype=np.float64)
    btc_bull_s = pd.Series(
        (btc_feat["closes"] > btc_feat["sma_struct"]) & (btc_feat["drift_90d"] > 0.0) & (btc_hmm_p[:, 0] < 0.50),
        index=btc_idx,
    ).reindex(idx, method="ffill").fillna(False).to_numpy(dtype=bool)
    btc_dn_dom = btc_feat["dn_semi"] > btc_feat["up_semi"] * 1.05
    btc_crash_s = pd.Series(
        (((btc_feat["ret_1d_eq"] < -0.045) | (btc_feat["ret_2d_eq"] < -0.075)) & btc_dn_dom & ((btc_feat["gjr_vol_z"] > 1.0) | (btc_feat["bocpd_bp"] > 0.25)))
        | ((btc_hmm_p[:, 0] > 0.60) & btc_dn_dom & (btc_feat["gjr_vol_z"] > 0.8)),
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
        p_bear = float(hmm_p[t, 0]) if np.isfinite(hmm_p[t, 0]) else 0.33

        trend_ok = (closes[t] > feat["sma_struct"][t]) and (feat["drift_90d"][t] > 0.0) and (feat["drift_365d"][t] > -0.10) and (p_bear < 0.50)

        if sym == "BTC":
            anchor_ok = True
            anchor_crash = False
        else:
            decoupled = (feat["drift_90d"][t] - btc_d90_s[t]) > 0.15 and (btc_p_bear_s[t] < 0.65)
            anchor_ok = bool(btc_bull_s[t] or decoupled)
            anchor_crash = bool(btc_crash_s[t])

        own_crash = (
            (((feat["ret_1d_eq"][t] < -0.045) or (feat["ret_2d_eq"][t] < -0.075)) and dn_dom and ((vz > 1.0) or (bp > 0.28)))
            or ((p_bear > 0.60) and dn_dom and (vz > 0.85))
        )

        if not is_open:
            if (cd == 0) and trend_ok and feat["f1_ok"][t] and anchor_ok and (not own_crash) and (not anchor_crash):
                is_open = True
                bars_open = 1
                entry_px = closes[t]
        else:
            hit_cap = bars_open >= max_hold_days
            hit_stop = (closes[t] / entry_px - 1.0) <= -0.12
            if (not trend_ok) or (not feat["f1_ok"][t]) or hit_cap or hit_stop or own_crash or anchor_crash:
                is_open = False
                bars_open = 0
                if hit_cap or hit_stop or own_crash or anchor_crash:
                    cd = cooldown_bars
            else:
                bars_open += 1

        if is_open:
            pos[t] = 0.65 if ((vz > 1.10 or p_bear > 0.40) and dn_dom) else 1.0

    return pos


def main() -> None:
    manifest = json.loads((DATA_DIR / "fetch_manifest.json").read_text(encoding="utf-8"))
    coins = manifest["coins"]
    panel = {c: load_crypto_csv(Path(manifest["1d"][c]["file"])) for c in coins}
    feats = {c: precompute_coin_features(panel[c], mult=1) for c in coins}
    hmms = {c: compute_causal_hmm_probs(feats[c]["r_log"], burn=365, cap=730, refit_step=60) for c in coins}

    for label, with_hmm in [("Without_Sticky_HMM (90d)", False), ("With_Sticky_HMM    (90d)", True)]:
        sers = []
        tot_tr = 0
        ytd_pnl = 0.0
        per_c = []
        for c in coins:
            if with_hmm:
                pos = simulate_with_sticky_hmm(c, feats[c], feats["BTC"], hmms[c], hmms["BTC"], 90)
            else:
                pos = simulate_crypto_campaign(c, feats[c], feats["BTC"], 90, 0.12, use_gjr=True, fast_swing=False)
            d_s, n_tr, _ = eval_pos_to_daily_utc(panel[c], pos)
            sers.append(d_s)
            tot_tr += n_tr
            sub_26 = d_s[d_s.index >= YTD_START]
            pnl_26 = round(500.0 * float(np.prod(1.0 + sub_26.to_numpy(dtype=np.float64))) - 500.0, 2)
            ytd_pnl += pnl_26
            mc = _perf_metrics(d_s[d_s.index >= COMMON_START], 365.0)
            per_c.append(f"{c}:{mc['cagr_pct']:+.1f}%({mc['max_dd_pct']:.0f}%)")

        idx = pd.DatetimeIndex(sorted({dt for s in sers for dt in s.index if dt >= COMMON_START}))
        port = pd.concat([s.reindex(idx) for s in sers], axis=1).mean(axis=1, skipna=True).fillna(0.0)
        m_comm = _perf_metrics(port, 365.0)
        m_all7 = _perf_metrics(port[idx >= ALL7_START], 365.0)
        end_10k = round(10000.0 * (1.0 + m_comm["cum_ret_pct"] / 100.0), 0)
        print(
            f"{label} | Trades={tot_tr:3d} | 2022-26: {m_comm['cagr_pct']:+6.2f}% (Sh {m_comm['sharpe']:.3f}, DD {m_comm['max_dd_pct']:6.2f}%, $10k->${end_10k:,.0f}) "
            f"| All7(24-26): {m_all7['cagr_pct']:+6.2f}% (DD {m_all7['max_dd_pct']:6.2f}%) | 2026 $3.5k PnL: {ytd_pnl:+,.2f}"
        )
        print("   Coins:", " | ".join(per_c))


if __name__ == "__main__":
    main()
