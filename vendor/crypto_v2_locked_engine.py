"""Locked Production Crypto V2 Engine (1d UTC, 90d Max Hold, Student-t GJR-GARCH + Rocket Shield + Sticky HMM + BOCPD + BTC Traffic Light).
Generates deterministic reference ledger `crypto7_v2_locked_ledger.json` for <= 1e-9 app parity verification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_crypto_sticky_hmm_ab import simulate_with_sticky_hmm  # noqa: E402
from run_crypto7_1d_vs_4h import (  # noqa: E402
    ALL7_START,
    COMMON_START,
    COST_ONEWAY,
    DATA_DIR,
    YTD_START,
    eval_pos_to_daily_utc,
    load_crypto_csv,
    precompute_coin_features,
)
from run_trial10_combined_regime_garch_hurst import compute_causal_hmm_probs  # noqa: E402
from run_walkforward_hurst import _perf_metrics  # noqa: E402

OUT_LEDGER = AUDIT_DIR / "backtest" / "crypto7_v2_locked_ledger.json"
MAX_HOLD_DAYS = 90
HARD_STOP = 0.12
COOLDOWN_DAYS = 4


def run_crypto_v2_panel(panel: dict[str, pd.DataFrame], max_hold_days: int = MAX_HOLD_DAYS) -> dict[str, dict]:
    """Compute locked Crypto V2 positions & live telemetry for every coin in panel (requires 'BTC' in panel)."""
    if "BTC" not in panel:
        raise KeyError("BTC must be present in Crypto panel for BTC Master Traffic Light.")

    feats = {c: precompute_coin_features(df, mult=1) for c, df in panel.items()}
    hmms = {c: compute_causal_hmm_probs(feats[c]["r_log"], burn=365, cap=730, refit_step=60) for c in panel}

    out = {}
    for c, df in panel.items():
        pos = simulate_with_sticky_hmm(c, feats[c], feats["BTC"], hmms[c], hmms["BTC"], max_hold_days=max_hold_days)
        out[c] = {
            "pos": pos,
            "feat": feats[c],
            "hmm_probs": hmms[c],
        }
    return out


def main() -> None:
    manifest = json.loads((DATA_DIR / "fetch_manifest.json").read_text(encoding="utf-8"))
    coins = manifest["coins"]
    panel = {c: load_crypto_csv(Path(manifest["1d"][c]["file"])) for c in coins}

    res_map = run_crypto_v2_panel(panel, max_hold_days=MAX_HOLD_DAYS)

    # Verify +50% final-25-bar future-shock causality across all 7 coins (incl. BTC Traffic Light!)
    shock_panel = {}
    for c, df in panel.items():
        s_df = df.copy()
        for col in ["Open", "High", "Low", "Close"]:
            s_df.iloc[-25:, s_df.columns.get_loc(col)] *= 1.50
        shock_panel[c] = s_df
    shock_map = run_crypto_v2_panel(shock_panel, max_hold_days=MAX_HOLD_DAYS)
    causality_diffs = 0
    for c, df in panel.items():
        cut = len(df) - 30
        causality_diffs += int(np.sum(np.abs(shock_map[c]["pos"][364:cut] - res_map[c]["pos"][364:cut]) > 1e-12))
    assert causality_diffs == 0, f"Crypto V2 causality leak: {causality_diffs}"

    sers = []
    coins_ledger = {}
    tot_ytd_pnl = 0.0
    for c in coins:
        pos = res_map[c]["pos"]
        d_s, n_tr, n_w = eval_pos_to_daily_utc(panel[c], pos)
        sers.append(d_s)
        sub_26 = d_s[d_s.index >= YTD_START]
        end_500 = round(500.0 * float(np.prod(1.0 + sub_26.to_numpy(dtype=np.float64))), 2)
        pnl_500 = round(end_500 - 500.0, 2)
        tot_ytd_pnl += pnl_500
        coins_ledger[c] = {
            "rows": len(panel[c]),
            "last_closed_date": str(panel[c].index[-1].date()),
            "last_close_usd": float(panel[c]["Close"].iloc[-1]),
            "latest_signal_pos": float(pos[-2]),
            "trades": n_tr,
            "win_rate_pct": round(100.0 * n_w / n_tr, 1) if n_tr else 0.0,
            "common_2022_2026": _perf_metrics(d_s[d_s.index >= COMMON_START], 365.0),
            "ytd_2026_500_end": end_500,
            "ytd_2026_500_pnl": pnl_500,
        }

    idx = pd.DatetimeIndex(sorted({dt for s in sers for dt in s.index if dt >= COMMON_START}))
    port = pd.concat([s.reindex(idx) for s in sers], axis=1).mean(axis=1, skipna=True).fillna(0.0)
    m_comm = _perf_metrics(port, 365.0)
    m_all7 = _perf_metrics(port[idx >= ALL7_START], 365.0)

    # Independent reverify log-wealth assertion
    arr = port.to_numpy(dtype=np.float64)
    ref_lw = float(np.sum(np.log1p(arr)))
    assert abs(m_comm["cagr_pct"] - round(100.0 * (np.exp(ref_lw * (365.0 / len(arr))) - 1.0), 2)) <= 0.01

    ledger = {
        "version": "V2_Crypto_Locked_1d_90d_GJR_StickyHMM_BTCAnchor",
        "coins": coins,
        "fee_oneway": COST_ONEWAY,
        "max_hold_days": MAX_HOLD_DAYS,
        "hard_stop": HARD_STOP,
        "cooldown_days": COOLDOWN_DAYS,
        "causality_diffs": causality_diffs,
        "portfolio_2022_2026": m_comm,
        "portfolio_all7_2024_2026": m_all7,
        "ytd_2026_3500_pnl": round(tot_ytd_pnl, 2),
        "per_coin": coins_ledger,
    }
    OUT_LEDGER.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"LOCKED CRYPTO V2 LEDGER SAVED -> {OUT_LEDGER} | Causality={causality_diffs} | 2022-26 Sharpe={m_comm['sharpe']} | All7 DD={m_all7['max_dd_pct']}%")


if __name__ == "__main__":
    main()
