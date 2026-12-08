"""Unified V2 Dual-Track Engine: Exchange-Traded Stocks (252D) + 24/7 Crypto (365D UTC).

Directly imports locked reference engines without duplicating math:
  - Stocks: run_final_20stocks_gjr_4to6m.py (<= 1e-9 parity with final_20stocks_gjr_4to6m.json)
  - Crypto: crypto_v2_locked_engine.py (<= 1e-9 parity with crypto7_v2_locked_ledger.json)
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import copy
import io
import json
import math
import os
import sys
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.stats import levene
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

APP_DIR = Path(__file__).resolve().parent
CACHE_DIR = APP_DIR / "cache"
LIVE_STOCK_DIR = APP_DIR / "data_live_cache" / "stocks"
LIVE_CRYPTO_DIR = APP_DIR / "data_live_cache" / "crypto_1d"
WATCHLIST_PATH = APP_DIR / "watchlist_state.json"
FX_CACHE_PATH = CACHE_DIR / "fx_rates.json"
REF_SNAPSHOT_PATH = CACHE_DIR / "v2_ref_snapshot.json"
LIVE_SNAPSHOT_PATH = CACHE_DIR / "v2_live_snapshot.json"

VENDOR_DIR = APP_DIR / "vendor"
REF_DATA_DIR = APP_DIR / "data_ref"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from crypto_v2_locked_engine import (  # noqa: E402
    COOLDOWN_DAYS as CRYPTO_COOLDOWN,
    HARD_STOP as CRYPTO_HARD_STOP,
    MAX_HOLD_DAYS as CRYPTO_MAX_HOLD,
    run_crypto_v2_panel,
)
from hurst_verified_production_gate import fit_dfa_m, fit_ksta  # noqa: E402
from run_crypto7_1d_vs_4h import (  # noqa: E402
    ALL7_START,
    COMMON_START,
    COST_ONEWAY as CRYPTO_COST_ONEWAY,
    YTD_START,
    eval_pos_to_daily_utc,
    load_crypto_csv,
    passes_crypto_onesided_f1,
)
from run_final_20stocks_gjr_4to6m import (  # noqa: E402
    ANN_FACTOR as STOCK_ANN,
    BURN as STOCK_BURN,
    CAP as STOCK_CAP,
    CONFIGS as STOCK_CONFIGS,
    COOLDOWN as STOCK_COOLDOWN,
    COST_ONEWAY as STOCK_COST_ONEWAY,
    HARD_STOP as STOCK_HARD_STOP,
    compute_quarterly_causal_gjr_garch,
    eval_single_stock,
)
from run_trial10_combined_regime_garch_hurst import (  # noqa: E402
    compute_causal_bocpd_on_z,
    compute_causal_hmm_probs,
)
from run_walkforward_hurst import _perf_metrics, load_csv  # noqa: E402
from run_walkforward_v3_calibration import (  # noqa: E402
    DFA_504_SCALES,
    _filter0_ok,
    _passes_f1_v3,
)

BTC_REF_CSV = REF_DATA_DIR / "crypto_1d" / "BTC.csv"
BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
CHART_BARS = 756
CRYPTO_BURN = 365

DEFAULT_WATCHLIST: dict[str, Any] = {
    "version": "V2_Unified_Dual_Track",
    "stocks": [
        {"ticker": "RR.L", "name": "Rolls-Royce (LSE)", "currency": "GBp", "ref_csv": "data_ref/stocks/RR_L.csv"},
        {"ticker": "BE", "name": "Bloom Energy", "currency": "USD", "ref_csv": "data_ref/stocks/BE.csv"},
        {"ticker": "TSLA", "name": "Tesla", "currency": "USD", "ref_csv": "data_ref/stocks/TSLA.csv"},
        {"ticker": "INTC", "name": "Intel", "currency": "USD", "ref_csv": "data_ref/stocks/INTC.csv"},
        {"ticker": "ORCL", "name": "Oracle", "currency": "USD", "ref_csv": "data_ref/stocks/ORCL.csv"},
        {"ticker": "JPM", "name": "JPMorgan Chase", "currency": "USD", "ref_csv": "data_ref/stocks/JPM.csv"},
        {"ticker": "SHEL", "name": "Shell plc", "currency": "USD", "ref_csv": "data_ref/stocks/SHEL.csv"},
        {"ticker": "GOOGL", "name": "Alphabet (Google)", "currency": "USD", "ref_csv": "data_ref/stocks/GOOGL.csv"},
        {"ticker": "PLTR", "name": "Palantir Technologies", "currency": "USD", "ref_csv": "data_ref/stocks/PLTR.csv"},
        {"ticker": "AMD", "name": "Advanced Micro Devices", "currency": "USD", "ref_csv": "data_ref/stocks/AMD.csv"},
        {"ticker": "IBM", "name": "IBM", "currency": "USD", "ref_csv": "data_ref/stocks/IBM.csv"},
    ],
    "crypto": [
        {"symbol": "BTC", "name": "Bitcoin (BTC/USDT)", "ref_csv": "data_ref/crypto_1d/BTC.csv"},
        {"symbol": "ETH", "name": "Ethereum (ETH/USDT)", "ref_csv": "data_ref/crypto_1d/ETH.csv"},
        {"symbol": "TRB", "name": "Tellor (TRB/USDT)", "ref_csv": "data_ref/crypto_1d/TRB.csv"},
        {"symbol": "BNB", "name": "BNB (BNB/USDT)", "ref_csv": "data_ref/crypto_1d/BNB.csv"},
        {"symbol": "XRP", "name": "XRP (XRP/USDT)", "ref_csv": "data_ref/crypto_1d/XRP.csv"},
        {"symbol": "SOL", "name": "Solana (SOL/USDT)", "ref_csv": "data_ref/crypto_1d/SOL.csv"},
        {"symbol": "PEPE", "name": "Pepe (PEPE/USDT)", "ref_csv": "data_ref/crypto_1d/PEPE.csv"},
    ],
}


def req_key(mapping: dict[str, Any], key: str) -> Any:
    """Strict key lookup raising KeyError on missing or None financial fields."""
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"Missing required key: {key!r}")
    return mapping[key]


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else f


def fmt_price(val: float | None, prefix: str = "$", suffix: str = "") -> str:
    """Smart sub-cent formatter so PEPE (~$0.00000346) never rounds to $0.00."""
    if val is None or not math.isfinite(val):
        return "--"
    av = abs(val)
    sign = "-" if val < 0 else ""
    if av >= 1.0:
        body = f"{av:,.2f}"
    elif av >= 0.01:
        body = f"{av:.4f}"
    elif av > 0.0:
        body = f"{av:.8f}"
    else:
        body = "0.00"
    return f"{sign}{prefix}{body}{suffix}"


def fmt_qty(qty: float | None, unit: str = "sh") -> str:
    if qty is None or not math.isfinite(qty) or qty <= 0.0:
        return f"0 {unit}"
    if qty >= 1000.0:
        return f"{qty:,.0f} {unit}"
    if qty >= 1.0:
        return f"{qty:,.2f} {unit}"
    return f"{qty:.4f} {unit}"


# -------------------- Exchange-Aware Closed-Bar Hygiene --------------------
def latest_closed_exchange_date(ticker: str, now_utc: datetime | None = None) -> date:
    """Return latest trading date strictly closed on the stock's home exchange."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    tk = ticker.upper()
    if tk.endswith(".L"):
        tz = ZoneInfo("Europe/London")
        close_hm = (16, 35)
    elif tk.endswith((".AS", ".MC", ".DE", ".PA", ".MI", ".ST", ".SW", ".CO", ".HE")):
        tz = ZoneInfo("Europe/Paris")
        close_hm = (17, 40)
    else:
        tz = ZoneInfo("America/New_York")
        close_hm = (16, 5)

    local_now = now.astimezone(tz)
    d = local_now.date()
    if local_now.weekday() >= 5:
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return d
    if (local_now.hour, local_now.minute) < close_hm:
        d -= timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
    return d


def drop_unclosed_stock_bar(df: pd.DataFrame, ticker: str, now_utc: datetime | None = None) -> pd.DataFrame:
    """Filter stock OHLCV strictly to bars on or before the latest exchange-closed date."""
    if df.empty:
        return df
    cutoff = latest_closed_exchange_date(ticker, now_utc=now_utc)
    out = df.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    out = out[out["Close"] > 0.0]
    return out.loc[out.index.date <= cutoff]


def filter_closed_crypto_df(df: pd.DataFrame, now_utc_ms: int | None = None) -> pd.DataFrame:
    """Keep strictly closed 00:00 UTC 1d candles where ts_ms + 86_400_000 <= now_utc_ms."""
    if df.empty:
        return df
    now_ms = now_utc_ms if now_utc_ms is not None else int(datetime.now(timezone.utc).timestamp() * 1000)
    out = df.copy()
    if "ts_ms" not in out.columns:
        out["ts_ms"] = (pd.to_datetime(out.index).astype("int64") // 10**6).astype("int64")
    out = out[out["ts_ms"].astype("int64") + 86_400_000 <= now_ms]
    out = out.drop_duplicates(subset=["ts_ms"], keep="last").sort_values("ts_ms")
    out["dt"] = pd.to_datetime(out["ts_ms"], unit="ms", utc=True).dt.tz_localize(None)
    out = out.set_index("dt").sort_index()
    return out[["ts_ms", "Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


# -------------------- Watchlist Persistence --------------------
def load_watchlist() -> dict[str, Any]:
    if not WATCHLIST_PATH.exists():
        save_watchlist(copy.deepcopy(DEFAULT_WATCHLIST))
    return json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))


def save_watchlist(wl: dict[str, Any]) -> None:
    WATCHLIST_PATH.write_text(json.dumps(wl, indent=2), encoding="utf-8")


def reset_default_watchlist() -> dict[str, Any]:
    wl = copy.deepcopy(DEFAULT_WATCHLIST)
    save_watchlist(wl)
    return wl


# -------------------- FX Rate Handling (No Silent 1.0 Fallback) --------------------
def fetch_fx_rates(currencies: list[str] | None = None) -> dict[str, Any]:
    """Fetch live closed FX rates to USD via yfinance; flag failures explicitly instead of defaulting to 1.0."""
    reqs = sorted(set(currencies or ["GBP"]) - {"USD"})
    rates: dict[str, dict[str, Any]] = {
        "USD": {"usd_per_unit": 1.0, "pair": "USD", "as_of_date": "FIXED", "fx_ok": True}
    }
    needed_major = {"GBP" if c in ("GBp", "GBX") else c for c in reqs}
    now_utc = datetime.now(timezone.utc)

    for ccy in sorted(needed_major):
        pair = f"{ccy}USD=X"
        rate = None
        last_dt = None
        used_pair = pair
        try:
            df = yf.Ticker(pair).history(period="1mo", interval="1d", auto_adjust=True, actions=False)
            if df is not None and not df.empty:
                df = df.dropna(subset=["Close"])
                if not df.empty:
                    rate = float(df["Close"].iloc[-1])
                    last_dt = str(pd.to_datetime(df.index[-1]).tz_localize(None).date())
        except Exception:
            rate = None
        if rate is None:
            inv_pair = f"USD{ccy}=X"
            try:
                df_inv = yf.Ticker(inv_pair).history(period="1mo", interval="1d", auto_adjust=True, actions=False)
                if df_inv is not None and not df_inv.empty:
                    df_inv = df_inv.dropna(subset=["Close"])
                    if not df_inv.empty:
                        rate = 1.0 / float(df_inv["Close"].iloc[-1])
                        last_dt = str(pd.to_datetime(df_inv.index[-1]).tz_localize(None).date())
                        used_pair = f"1/{inv_pair}"
            except Exception:
                rate = None

        if rate is not None and math.isfinite(rate) and rate > 0.0:
            rates[ccy] = {
                "usd_per_unit": round(rate, 6),
                "pair": used_pair,
                "as_of_date": last_dt,
                "fx_ok": True,
            }
        else:
            rates[ccy] = {
                "usd_per_unit": None,
                "pair": pair,
                "as_of_date": None,
                "fx_ok": False,
                "error": f"Failed to fetch live FX rate for {ccy}",
            }

    if "GBP" in rates:
        gbp_entry = rates["GBP"]
        if gbp_entry["fx_ok"]:
            gbp_u = float(req_key(gbp_entry, "usd_per_unit"))
            rates["GBp"] = {
                "usd_per_unit": gbp_u / 100.0,
                "pair": gbp_entry["pair"],
                "as_of_date": gbp_entry["as_of_date"],
                "fx_ok": True,
            }
        else:
            rates["GBp"] = dict(gbp_entry)
        rates["GBX"] = dict(rates["GBp"])

    payload = {"fetched_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "rates": rates}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FX_CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_fx_rates(currencies: list[str] | None = None, allow_network: bool = False) -> dict[str, Any]:
    if FX_CACHE_PATH.exists():
        fx = json.loads(FX_CACHE_PATH.read_text(encoding="utf-8"))
        rates = req_key(fx, "rates")
        for ccy, entry in rates.items():
            if "fx_ok" not in entry:
                u = entry.get("usd_per_unit")
                entry["fx_ok"] = bool(u is not None and math.isfinite(float(u)) and float(u) > 0.0)
        if set(currencies or []).issubset(set(rates.keys())):
            return fx
    if not allow_network:
        raise FileNotFoundError(f"FX cache missing for {currencies} at {FX_CACHE_PATH}.")
    return fetch_fx_rates(currencies)


# -------------------- Anti-Rate-Limit Live Refresh (Stocks + Binance Crypto) --------------------
def _extract_yf_ticker_df(raw: pd.DataFrame, ticker: str, single: bool) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))
        if ticker in lvl0:
            sub = raw[ticker].copy()
        elif ticker in lvl1:
            sub = raw.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    elif single:
        sub = raw.copy()
    else:
        return pd.DataFrame()
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in sub.columns]
    if len(cols) < 5:
        return pd.DataFrame()
    return sub[cols].dropna(subset=["Close"])


def _fetch_stooq_fallback(ticker: str) -> pd.DataFrame:
    tk = ticker.strip().lower()
    if tk.endswith(".l"):
        stooq_sym = f"{tk[:-2]}.uk"
    elif tk.endswith(".as"):
        stooq_sym = f"{tk[:-3]}.nl"
    elif tk.endswith(".mc"):
        stooq_sym = f"{tk[:-3]}.es"
    else:
        stooq_sym = f"{tk}.us"
    url = f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    txt = resp.text.strip()
    if not txt or "No data" in txt or len(txt.splitlines()) < 3:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(txt))
    if "Date" not in df.columns or "Close" not in df.columns:
        return pd.DataFrame()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.set_index("Date").sort_index()
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c not in df.columns:
            df[c] = 0.0
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


def refresh_stocks_live_cache(stock_items: list[dict[str, Any]]) -> dict[str, str]:
    """Batched anti-429 stock refresh with 1-bar split/dividend overlap detection and Stooq fallback."""
    LIVE_STOCK_DIR.mkdir(parents=True, exist_ok=True)
    status_log: dict[str, str] = {}
    to_fetch: dict[str, tuple[pd.DataFrame, date]] = {}

    for item in stock_items:
        tk = req_key(item, "ticker")
        live_csv = LIVE_STOCK_DIR / f"{tk.replace('.', '_')}.csv"
        if live_csv.exists():
            base_df = drop_unclosed_stock_bar(load_csv(live_csv), tk)
        elif item.get("ref_csv") and (APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"]).exists():
            base_df = drop_unclosed_stock_bar(load_csv((APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"])), tk)
            base_df.to_csv(live_csv, index_label="Date")
        else:
            base_df = pd.DataFrame()

        expected_dt = latest_closed_exchange_date(tk)
        if not base_df.empty and base_df.index[-1].date() >= expected_dt:
            status_log[tk] = f"UP_TO_DATE ({expected_dt})"
        else:
            start_dt = (base_df.index[-1].date() - timedelta(days=5)) if not base_df.empty else date(2016, 1, 1)
            to_fetch[tk] = (base_df, start_dt)

    if not to_fetch:
        return status_log

    tickers_list = list(to_fetch.keys())
    min_start = min(v[1] for v in to_fetch.values()).isoformat()
    raw = pd.DataFrame()
    try:
        raw = yf.download(
            tickers_list,
            start=min_start,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=False,
        )
    except Exception:
        raw = pd.DataFrame()

    for tk, (base_df, _) in to_fetch.items():
        live_csv = LIVE_STOCK_DIR / f"{tk.replace('.', '_')}.csv"
        inc = drop_unclosed_stock_bar(_extract_yf_ticker_df(raw, tk, single=(len(tickers_list) == 1)), tk)

        used_source = "yfinance_batch"
        if inc.empty:
            try:
                stooq_df = drop_unclosed_stock_bar(_fetch_stooq_fallback(tk), tk)
                if not stooq_df.empty:
                    inc = stooq_df
                    used_source = "stooq_fallback"
            except Exception:
                inc = pd.DataFrame()

        if inc.empty:
            status_log[tk] = "KEPT_CACHE (fetch empty/429)"
            continue

        if base_df.empty:
            inc.to_csv(live_csv, index_label="Date")
            status_log[tk] = f"FULL_INIT ({used_source}, {len(inc)} bars)"
            continue

        # Overlap check to detect splits/dividends (> $0.01 diff -> full re-fetch)
        overlap_dates = base_df.index.intersection(inc.index)
        need_full = False
        if len(overlap_dates) > 0:
            last_ov = overlap_dates[-1]
            diff = abs(float(base_df.loc[last_ov, "Close"]) - float(inc.loc[last_ov, "Close"]))
            if diff > 0.01:
                need_full = True

        if need_full and used_source == "yfinance_batch":
            full_raw = yf.Ticker(tk).history(start="2013-01-01", interval="1d", auto_adjust=True, actions=False)
            full_df = drop_unclosed_stock_bar(full_raw, tk)
            if not full_df.empty:
                full_df.to_csv(live_csv, index_label="Date")
                status_log[tk] = f"FULL_RESYNC_SPLIT ({len(full_df)} bars)"
                continue

        merged = pd.concat([base_df, inc])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged.to_csv(live_csv, index_label="Date")
        status_log[tk] = f"UPDATED ({used_source}, last={merged.index[-1].date()})"

    return status_log


def fetch_binance_1d_klines(symbol: str, start_ms: int | None = None) -> pd.DataFrame:
    """Fetch closed 1d UTC candles from Binance Vision API ({SYM}USDT)."""
    pair = f"{symbol.strip().upper()}USDT"
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    cur_start = start_ms if start_ms is not None else int(datetime(2017, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    rows: list[dict[str, Any]] = []

    while cur_start + 86_400_000 <= now_ms:
        params = {"symbol": pair, "interval": "1d", "startTime": cur_start, "limit": 1000}
        resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=15)
        if resp.status_code == 400:
            raise ValueError(f"Invalid Binance USDT pair: {pair}")
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        for k in batch:
            ts = int(k[0])
            if ts + 86_400_000 <= now_ms:
                rows.append(
                    {
                        "ts_ms": ts,
                        "Open": float(k[1]),
                        "High": float(k[2]),
                        "Low": float(k[3]),
                        "Close": float(k[4]),
                        "Volume": float(k[5]),
                    }
                )
        last_ts = int(batch[-1][0])
        if last_ts < cur_start or len(batch) < 1000:
            break
        cur_start = last_ts + 86_400_000

    if not rows:
        return pd.DataFrame(columns=["ts_ms", "Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows)
    return filter_closed_crypto_df(df, now_utc_ms=now_ms)


def refresh_crypto_live_cache(crypto_items: list[dict[str, Any]]) -> dict[str, str]:
    """Refresh closed 00:00 UTC 1d candles into data_live_cache/crypto_1d/ (always including BTC)."""
    LIVE_CRYPTO_DIR.mkdir(parents=True, exist_ok=True)
    status_log: dict[str, str] = {}
    syms = {req_key(x, "symbol").upper(): x for x in crypto_items}
    if "BTC" not in syms:
        syms["BTC"] = {"symbol": "BTC", "name": "Bitcoin (BTC/USDT)", "ref_csv": str(BTC_REF_CSV)}

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    for sym, item in syms.items():
        live_csv = LIVE_CRYPTO_DIR / f"{sym}.csv"
        if live_csv.exists():
            base_df = filter_closed_crypto_df(load_crypto_csv(live_csv), now_utc_ms=now_ms)
        elif item.get("ref_csv") and (APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"]).exists():
            base_df = filter_closed_crypto_df(load_crypto_csv((APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"])), now_utc_ms=now_ms)
            base_df.to_csv(live_csv, index=False)
        else:
            base_df = pd.DataFrame()

        if not base_df.empty:
            last_ts = int(base_df["ts_ms"].iloc[-1])
            if last_ts + 2 * 86_400_000 > now_ms:
                status_log[sym] = f"UP_TO_DATE ({base_df.index[-1].date()})"
                continue
            inc = fetch_binance_1d_klines(sym, start_ms=last_ts + 86_400_000)
            if inc.empty:
                status_log[sym] = f"UP_TO_DATE ({base_df.index[-1].date()})"
                continue
            merged = pd.concat([base_df, inc])
            merged = filter_closed_crypto_df(merged, now_utc_ms=now_ms)
            merged.to_csv(live_csv, index=False)
            status_log[sym] = f"UPDATED (+{len(inc)}d, last={merged.index[-1].date()})"
        else:
            full_df = fetch_binance_1d_klines(sym)
            if full_df.empty:
                raise ValueError(f"No closed Binance 1d bars returned for {sym}USDT.")
            full_df.to_csv(live_csv, index=False)
            status_log[sym] = f"FULL_INIT ({len(full_df)} bars)"
    return status_log


# -------------------- Shared Read-Only Hurst Smoothness Gauge --------------------
def _hurst_diagnostic(z_tail: np.ndarray) -> dict[str, Any]:
    """Read-only DFA-2 & KS-TA trend-smoothness diagnostic on GJR-standardized innovations z_t."""
    z_clean = np.asarray(z_tail, dtype=np.float64)
    z_clean = z_clean[np.isfinite(z_clean)]
    if len(z_clean) < 120:
        return {"h_dfa2": None, "r2_dfa2": None, "h_ksta": None, "label": "N/A"}
    scales = DFA_504_SCALES if len(z_clean) >= 500 else np.unique(np.round(np.geomspace(10, max(32, len(z_clean) // 6), 8)).astype(int))
    h_dfa2, _, r2_dfa2 = fit_dfa_m(z_clean, poly_order=2, scales=scales)
    h_ksta = float(fit_ksta(z_clean, scales=(1, 2, 4, 8, 16), compute_ci=False)[0])
    if h_dfa2 >= 0.55 and h_ksta >= 0.53:
        label = "Smooth Trend"
    elif h_dfa2 >= 0.47:
        label = "Neutral / Mixed"
    else:
        label = "Choppy / Mean-Rev"
    return {
        "h_dfa2": round(float(h_dfa2), 3),
        "r2_dfa2": round(float(r2_dfa2), 4),
        "h_ksta": round(float(h_ksta), 3),
        "label": label,
    }


# -------------------- Track A: Stocks Engine (252D) --------------------
def _diagnose_stock_weekly_gate(p_504: np.ndarray, r_504: np.ndarray) -> tuple[bool, str, dict[str, Any]]:
    sma200 = float(np.mean(p_504[-200:]))
    close_now = float(p_504[-1])
    d504 = float(np.sum(r_504))
    d126 = float(np.sum(r_504[-126:]))
    f0_ok = _filter0_ok(p_504, r_504, sma_win=200, drift_win=126)

    p_adf = float(adfuller(r_504, autolag="AIC", result_object=False)[1])
    mid = len(r_504) // 2
    r1, r2 = r_504[:mid], r_504[mid:]
    p_lev = float(levene(r1, r2, center="median").pvalue)
    mad1 = float(np.median(np.abs(r1 - np.median(r1))))
    mad2 = float(np.median(np.abs(r2 - np.median(r2))))
    mad_ratio = mad2 / max(mad1, 1e-12)
    vol63 = float(np.std(r_504[-63:], ddof=1))
    vol252 = float(np.std(r_504[-252:], ddof=1))
    vol_ratio = vol63 / max(vol252, 1e-12)
    f1_ok, f1_tag = _passes_f1_v3(r_504)

    diag = {
        "sma_struct": round(sma200, 4),
        "pct_vs_sma": round(100.0 * (close_now / sma200 - 1.0), 2),
        "drift_short_pct": round(100.0 * (math.exp(d126) - 1.0), 2),
        "drift_long_pct": round(100.0 * (math.exp(d504) - 1.0), 2),
        "adf_p": round(p_adf, 5),
        "levene_p": round(p_lev, 5),
        "mad_ratio": round(mad_ratio, 3),
        "vol_ratio": round(vol_ratio, 3),
        "filter0_ok": bool(f0_ok),
        "filter1_ok": bool(f1_ok),
    }

    if close_now <= sma200:
        reason = "Below SMA200"
    elif d126 <= 0.0:
        reason = "126d Drift <= 0"
    elif d504 <= 0.0:
        reason = "504d Drift <= 0"
    elif not f1_ok:
        if f1_tag == "F1_ADF":
            reason = f"ADF Non-Stationary (p={p_adf:.3f})"
        elif f1_tag == "F1_ONE_SIDED_LEVENE":
            reason = f"One-Sided Levene Spike (MAD {mad_ratio:.2f}x)"
        else:
            reason = f"Vol 63d/252d > 2.0x ({vol_ratio:.2f}x)"
    else:
        reason = "Passed Filter 0 + One-Sided Filter 1"
    return bool(f0_ok and f1_ok), reason, diag


def analyze_stock_v2(
    ticker: str,
    name: str,
    currency: str,
    df: pd.DataFrame,
    fx_rates: dict[str, Any],
) -> dict[str, Any]:
    """Analyze a 252D stock with exact parity against run_final_20stocks_gjr_4to6m.py."""
    fx_entry = req_key(fx_rates, currency)
    fx_ok = bool(fx_entry["fx_ok"])
    usd_per_local = float(fx_entry["usd_per_unit"]) if fx_ok else None

    dates = df.index
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)
    last_close = float(closes[-1])
    last_date = str(dates[-1].date())

    if n < STOCK_BURN:
        sma200_arr = pd.Series(closes).rolling(200, min_periods=200).mean().to_numpy()
        insuff = {
            "status": f"INSUFFICIENT HISTORY (< {STOCK_BURN} BARS)",
            "signal_mult": 0.0,
            "reason": f"Only {n}/{STOCK_BURN} closed daily bars available",
            "days_held": 0,
            "max_hold": 126,
            "cooldown_left": 0,
            "entry_date": None,
            "entry_price_local": None,
            "hard_stop_local": round(last_close * (1.0 - STOCK_HARD_STOP), 4),
            "hard_stop_is_live_entry": False,
            "distance_to_stop_pct": round(STOCK_HARD_STOP * 100.0, 2),
            "trades_history": [],
        }
        insuff_84 = dict(insuff, max_hold=84)
        return {
            "asset_type": "STOCK",
            "symbol": ticker,
            "name": name,
            "currency": currency,
            "fx_ok": fx_ok,
            "usd_per_local": usd_per_local,
            "rows": int(n),
            "first_date": str(dates[0].date()),
            "last_date": last_date,
            "last_close_local": round(last_close, 4),
            "last_close_usd": round(last_close * usd_per_local, 4) if usd_per_local is not None else None,
            "insufficient_history": True,
            "wf_end": last_date,
            "strategies": None,
            "live": {"84": insuff_84, "126": insuff},
            "diagnostics": {"sma_struct": _safe_float(sma200_arr[-1]), "hurst_diag": None},
            "chart": {
                "dates": [str(d.date()) for d in dates[-CHART_BARS:]],
                "closes": [round(float(x), 4) for x in closes[-CHART_BARS:]],
                "sma_struct": [_safe_float(round(float(x), 4)) if np.isfinite(x) else None for x in sma200_arr[-CHART_BARS:]],
                "up_semi_pct": [],
                "dn_semi_pct": [],
                "gjr_vol_z": [],
                "pos_84": [0.0] * min(n, CHART_BARS),
                "pos_126": [0.0] * min(n, CHART_BARS),
            },
        }

    r_log = np.zeros(n, dtype=np.float64)
    r_log[1:] = np.diff(np.log(closes))
    daily_simple = np.zeros(n, dtype=np.float64)
    daily_simple[1:] = closes[1:] / closes[:-1] - 1.0

    gjr_sd, z_innov = compute_quarterly_causal_gjr_garch(r_log, burn=STOCK_BURN, cap=STOCK_CAP, refit_step=63)
    hmm_probs = compute_causal_hmm_probs(r_log, burn=STOCK_BURN, cap=STOCK_CAP, refit_step=63)
    bocpd_bp = compute_causal_bocpd_on_z(z_innov, hazard=1.0 / 75.0, r_max=150)

    s_r = pd.Series(r_log)
    ret_5d = s_r.rolling(5, min_periods=5).sum().to_numpy(dtype=np.float64)
    up_semi = np.sqrt((s_r.clip(lower=0.0) ** 2).rolling(21, min_periods=10).mean() * STOCK_ANN).to_numpy(dtype=np.float64)
    dn_semi = np.sqrt((s_r.clip(upper=0.0) ** 2).rolling(21, min_periods=10).mean() * STOCK_ANN).to_numpy(dtype=np.float64)
    log_gjr = pd.Series(np.log(np.maximum(gjr_sd * np.sqrt(STOCK_ANN), 1e-6)))
    gjr_vol_z = (
        (log_gjr - log_gjr.rolling(252, min_periods=60).mean())
        / log_gjr.rolling(252, min_periods=60).std(ddof=1).clip(lower=1e-8)
    ).fillna(0.0).to_numpy(dtype=np.float64)

    base_sig = np.zeros(n, dtype=bool)
    gate_reasons = [""] * n
    cur_ok = False
    cur_reason = ""
    last_gate_date = last_date
    for t in range(STOCK_BURN - 1, n):
        if (t - (STOCK_BURN - 1)) % 5 == 0:
            p_504 = closes[t - STOCK_BURN + 1 : t + 1]
            r_504 = np.diff(np.log(p_504))
            cur_ok, cur_reason, _ = _diagnose_stock_weekly_gate(p_504, r_504)
            last_gate_date = str(dates[t].date())
        base_sig[t] = cur_ok
        gate_reasons[t] = cur_reason

    def _run_stock_loop(max_hold: int, use_gjr: bool) -> tuple[np.ndarray, dict[str, Any]]:
        arr = np.zeros(n, dtype=np.float64)
        is_open = False
        days_open = 0
        cd = 0
        entry_px = 0.0
        last_cd_trigger = ""
        trades_list: list[dict[str, Any]] = []
        active_trade: dict[str, Any] | None = None
        prev_p = 0.0

        for t in range(STOCK_BURN - 1, n):
            if cd > 0:
                cd -= 1
            sd_d = max(float(gjr_sd[t]) if np.isfinite(gjr_sd[t]) else 0.015, 0.004)
            vz = float(gjr_vol_z[t])
            bp = float(bocpd_bp[t])
            p_bear = float(hmm_probs[t, 0]) if np.isfinite(hmm_probs[t, 0]) else 0.33
            downside_dom = bool(dn_semi[t] > up_semi[t] * 1.05)

            gjr_crash = use_gjr and (
                ((vz > 1.35) and downside_dom and (ret_5d[t] < -1.8 * math.sqrt(5.0) * sd_d))
                or ((vz > 1.15) and downside_dom and (bp > 0.28) and (p_bear > 0.55))
            )

            exit_reason = ""
            if not is_open:
                if (cd == 0) and base_sig[t] and (not gjr_crash):
                    is_open = True
                    days_open = 1
                    entry_px = closes[t]
            else:
                hit_cap = days_open >= max_hold
                hit_stop = (closes[t] / entry_px - 1.0) <= -STOCK_HARD_STOP
                if (not base_sig[t]) or hit_cap or hit_stop or gjr_crash:
                    if hit_stop:
                        exit_reason = "Hit -12% Hard Stop"
                    elif gjr_crash:
                        exit_reason = "Downside GJR Crash"
                    elif hit_cap:
                        exit_reason = f"Hit {max_hold}d Cap"
                    else:
                        exit_reason = gate_reasons[t]
                    is_open = False
                    days_open = 0
                    if hit_cap or hit_stop or gjr_crash:
                        cd = STOCK_COOLDOWN
                        last_cd_trigger = exit_reason
                else:
                    days_open += 1

            if is_open:
                arr[t] = 0.70 if (use_gjr and (vz > 1.10) and downside_dom) else 1.0

            if t < n - 1:
                p = float(arr[t])
                dpos = abs(p - prev_p)
                r_adj = p * daily_simple[t + 1]
                if dpos > 0.0:
                    r_adj = (1.0 + r_adj) * (1.0 - dpos * STOCK_COST_ONEWAY) - 1.0
                if p > 0.0:
                    if active_trade is None:
                        active_trade = {"entry_date": str(dates[t].date()), "entry_px": float(closes[t]), "eq": 1.0, "bars": 0}
                    active_trade["eq"] *= 1.0 + r_adj
                    active_trade["bars"] += 1
                elif active_trade is not None:
                    active_trade["eq"] *= 1.0 + r_adj
                    net_ret = float(active_trade["eq"] - 1.0)
                    trades_list.append(
                        {
                            "entry_date": active_trade["entry_date"],
                            "exit_date": str(dates[t].date()),
                            "days_held": int(active_trade["bars"]),
                            "entry_px_local": round(active_trade["entry_px"], 4),
                            "exit_px_local": round(float(closes[t]), 4),
                            "exit_reason": exit_reason or "Gate Exit",
                            "net_ret_pct": round(net_ret * 100.0, 2),
                            "pnl_500_usd": round(500.0 * net_ret, 2),
                            "is_open": False,
                        }
                    )
                    active_trade = None
                prev_p = p

        if arr[n - 1] > 0.0:
            if active_trade is not None:
                net_ret = float(active_trade["eq"] - 1.0)
                ent_dt, ent_px = active_trade["entry_date"], active_trade["entry_px"]
            else:
                net_ret, ent_dt, ent_px = 0.0, last_date, float(entry_px)
            trades_list.append(
                {
                    "entry_date": ent_dt,
                    "exit_date": "OPEN",
                    "days_held": int(days_open),
                    "entry_px_local": round(ent_px, 4),
                    "exit_px_local": round(last_close, 4),
                    "exit_reason": "Active Campaign",
                    "net_ret_pct": round(net_ret * 100.0, 2),
                    "pnl_500_usd": round(500.0 * net_ret, 2),
                    "is_open": True,
                }
            )

        t_last = n - 1
        pos_now = float(arr[t_last])
        vz_now = float(gjr_vol_z[t_last])
        dn_dom_now = bool(dn_semi[t_last] > up_semi[t_last] * 1.05)
        if pos_now == 1.0:
            status = "BUY / HOLD FULL (1.0x)"
            reason_now = (
                f"Upside Rocket Shield (1.0x): GJR Z={vz_now:+.2f}"
                if (use_gjr and vz_now > 1.10 and not dn_dom_now)
                else f"Trend + Calm Vol (Day {days_open}/{max_hold})"
            )
        elif pos_now == 0.70:
            status = "HOLD TRIMMED (0.70x)"
            reason_now = f"Downside Vol Trim: GJR Z={vz_now:+.2f} & DnSemi > 1.05x UpSemi"
        elif cd > 0:
            status = "COOLDOWN (5d)"
            reason_now = f"{last_cd_trigger} ({cd}d left)"
        else:
            status = "STAY IN CASH (0x)"
            reason_now = gate_reasons[t_last] if not base_sig[t_last] else "Downside GJR Crash Override"

        stop_local = (entry_px * (1.0 - STOCK_HARD_STOP)) if is_open else (last_close * (1.0 - STOCK_HARD_STOP))
        dist_stop = ((last_close / stop_local - 1.0) * 100.0) if stop_local > 0 else None
        return arr, {
            "status": status,
            "signal_mult": round(pos_now, 2),
            "reason": reason_now,
            "days_held": int(days_open) if is_open else 0,
            "max_hold": int(max_hold),
            "cooldown_left": int(cd),
            "entry_date": trades_list[-1]["entry_date"] if (is_open and trades_list) else None,
            "entry_price_local": round(float(entry_px), 4) if is_open else None,
            "hard_stop_local": round(float(stop_local), 4),
            "hard_stop_is_live_entry": bool(is_open),
            "distance_to_stop_pct": round(float(dist_stop), 2) if dist_stop is not None else None,
            "trades_history": list(reversed(trades_list)),
        }

    pos_map = {k: np.zeros(n, dtype=np.float64) for k in STOCK_CONFIGS}
    pos_map["0_Buy_Hold_504d"][STOCK_BURN - 1 : n - 1] = 1.0
    pos_map["1_NoGJR_6m_126d_Stop12"], _ = _run_stock_loop(126, False)
    pos_84, live_84 = _run_stock_loop(84, True)
    pos_126, live_126 = _run_stock_loop(126, True)
    pos_map["2_Locked_GJR_4m_84d_Stop12"] = pos_84
    pos_map["3_Locked_GJR_6m_126d_Stop12"] = pos_126

    eval_res = eval_single_stock(ticker, "Chosen_Stocks", name, df, pos_map)
    sma200_s = pd.Series(closes).rolling(200, min_periods=200).mean().to_numpy(dtype=np.float64)
    _, _, live_gate_diag = _diagnose_stock_weekly_gate(closes[n - STOCK_BURN : n], np.diff(np.log(closes[n - STOCK_BURN : n])))

    diag = {
        "weekly_gate_date": last_gate_date,
        **live_gate_diag,
        "gjr_ann_vol_pct": round(float(gjr_sd[n - 1] * math.sqrt(STOCK_ANN) * 100.0), 2),
        "gjr_vol_z": round(float(gjr_vol_z[n - 1]), 3),
        "up_semi_pct": round(float(up_semi[n - 1] * 100.0), 2),
        "dn_semi_pct": round(float(dn_semi[n - 1] * 100.0), 2),
        "hmm_p_bear": round(float(hmm_probs[n - 1, 0]), 3),
        "bocpd_break_prob": round(float(bocpd_bp[n - 1]), 3),
        "hurst_diag": _hurst_diagnostic(z_innov[-STOCK_BURN:]),
    }

    sl = slice(max(0, n - CHART_BARS), n)
    return {
        "asset_type": "STOCK",
        "symbol": ticker,
        "name": name,
        "currency": currency,
        "fx_ok": fx_ok,
        "usd_per_local": usd_per_local,
        "rows": int(n),
        "first_date": eval_res["first_date"],
        "last_date": last_date,
        "last_close_local": round(last_close, 4),
        "last_close_usd": round(last_close * usd_per_local, 4) if usd_per_local is not None else None,
        "insufficient_history": False,
        "wf_start": eval_res["wf_start"],
        "wf_end": eval_res["wf_end"],
        "wf_days": eval_res["wf_days"],
        "strategies": eval_res["strategies"],
        "live": {"84": live_84, "126": live_126},
        "diagnostics": diag,
        "chart": {
            "dates": [str(d.date()) for d in dates[sl]],
            "closes": [round(float(x), 4) for x in closes[sl]],
            "sma_struct": [_safe_float(round(float(x), 4)) if np.isfinite(x) else None for x in sma200_s[sl]],
            "up_semi_pct": [_safe_float(round(float(x * 100.0), 2)) if np.isfinite(x) else None for x in up_semi[sl]],
            "dn_semi_pct": [_safe_float(round(float(x * 100.0), 2)) if np.isfinite(x) else None for x in dn_semi[sl]],
            "gjr_vol_z": [_safe_float(round(float(x), 3)) if np.isfinite(x) else None for x in gjr_vol_z[sl]],
            "pos_84": [round(float(x), 2) for x in pos_84[sl]],
            "pos_126": [round(float(x), 2) for x in pos_126[sl]],
        },
    }


def _worker_stock(args: tuple[dict[str, Any], dict[str, Any], bool]) -> dict[str, Any]:
    item, fx_rates, use_live_cache = args
    tk = req_key(item, "ticker")
    live_csv = LIVE_STOCK_DIR / f"{tk.replace('.', '_')}.csv"
    if use_live_cache and live_csv.exists():
        df = drop_unclosed_stock_bar(load_csv(live_csv), tk)
    elif item.get("ref_csv") and (APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"]).exists():
        df = drop_unclosed_stock_bar(load_csv((APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"])), tk)
    elif live_csv.exists():
        df = drop_unclosed_stock_bar(load_csv(live_csv), tk)
    else:
        raise FileNotFoundError(f"No CSV found for stock {tk!r}")
    return analyze_stock_v2(tk, req_key(item, "name"), req_key(item, "currency"), df, fx_rates)


# -------------------- Track B: Crypto Engine (365D 00:00 UTC) --------------------
def _trace_crypto_live(
    sym: str,
    df: pd.DataFrame,
    pos_ref: np.ndarray,
    feat: dict[str, Any],
    btc_feat: dict[str, Any],
    hmm_p: np.ndarray,
    btc_hmm_p: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Trace campaign state across [burn-1 .. n-1] matching simulate_with_sticky_hmm bit-for-bit on [0:n-1]."""
    idx = feat["index"]
    closes = feat["closes"]
    n = len(closes)
    burn = feat["burn"]
    r_log = feat["r_log"]
    bar_simple = np.zeros(n, dtype=np.float64)
    bar_simple[1:] = closes[1:] / closes[:-1] - 1.0

    # Extend f1_ok one step to t = n - 1 identically to precompute_coin_features
    f1_ext = feat["f1_ok"].copy()
    t_last = n - 1
    if (t_last - (burn - 1)) % 5 == 0:
        dn_dom_l = bool(feat["dn_semi"][t_last] > feat["up_semi"][t_last] * 1.05)
        f1_ext[t_last] = passes_crypto_onesided_f1(r_log[t_last - burn + 2 : t_last + 1], dn_dom_l)
    else:
        f1_ext[t_last] = f1_ext[t_last - 1]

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

    pos_ext = np.zeros(n, dtype=np.float64)
    is_open = False
    bars_open = 0
    cd = 0
    entry_px = 0.0
    last_cd_trigger = ""
    trades_list: list[dict[str, Any]] = []
    active_trade: dict[str, Any] | None = None
    prev_p = 0.0
    last_block_reason = ""

    for t in range(burn - 1, n):
        if cd > 0:
            cd -= 1
        dn_dom = bool(feat["dn_semi"][t] > feat["up_semi"][t] * 1.05)
        vz = float(feat["gjr_vol_z"][t])
        bp = float(feat["bocpd_bp"][t])
        p_bear = float(hmm_p[t, 0]) if np.isfinite(hmm_p[t, 0]) else 0.33

        above_sma = bool(closes[t] > feat["sma_struct"][t])
        d90_ok = bool(feat["drift_90d"][t] > 0.0)
        d365_ok = bool(feat["drift_365d"][t] > -0.10)
        hmm_ok = bool(p_bear < 0.50)
        trend_ok = above_sma and d90_ok and d365_ok and hmm_ok

        if sym == "BTC":
            anchor_ok, anchor_crash = True, False
        else:
            decoupled = (feat["drift_90d"][t] - btc_d90_s[t]) > 0.15 and (btc_p_bear_s[t] < 0.65)
            anchor_ok = bool(btc_bull_s[t] or decoupled)
            anchor_crash = bool(btc_crash_s[t])

        own_crash = (
            (((feat["ret_1d_eq"][t] < -0.045) or (feat["ret_2d_eq"][t] < -0.075)) and dn_dom and ((vz > 1.0) or (bp > 0.28)))
            or ((p_bear > 0.60) and dn_dom and (vz > 0.85))
        )

        exit_reason = ""
        if not is_open:
            if (cd == 0) and trend_ok and f1_ext[t] and anchor_ok and (not own_crash) and (not anchor_crash):
                is_open = True
                bars_open = 1
                entry_px = closes[t]
            else:
                if cd > 0:
                    last_block_reason = f"{last_cd_trigger} ({cd}d cooldown left)"
                elif anchor_crash:
                    last_block_reason = "BTC Crash Override"
                elif own_crash:
                    last_block_reason = "Downside GJR / BOCPD Crash"
                elif not anchor_ok:
                    last_block_reason = "BTC Traffic Light RED (Cash Shield)"
                elif not above_sma:
                    last_block_reason = "Below SMA150"
                elif not d90_ok:
                    last_block_reason = "90d Drift <= 0"
                elif not d365_ok:
                    last_block_reason = "365d Drift <= -10%"
                elif not hmm_ok:
                    last_block_reason = f"Sticky HMM Bear ({p_bear*100:.0f}% >= 50%)"
                else:
                    last_block_reason = "Failed One-Sided Filter 1"
        else:
            hit_cap = bars_open >= CRYPTO_MAX_HOLD
            hit_stop = (closes[t] / entry_px - 1.0) <= -CRYPTO_HARD_STOP
            if (not trend_ok) or (not f1_ext[t]) or hit_cap or hit_stop or own_crash or anchor_crash:
                if hit_stop:
                    exit_reason = "Hit -12% Hard Stop"
                elif anchor_crash:
                    exit_reason = "BTC Crash Override"
                elif own_crash:
                    exit_reason = "Downside GJR / BOCPD Crash"
                elif hit_cap:
                    exit_reason = f"Hit {CRYPTO_MAX_HOLD}d Cap"
                elif not above_sma:
                    exit_reason = "Below SMA150"
                elif not d90_ok:
                    exit_reason = "90d Drift <= 0"
                elif not hmm_ok:
                    exit_reason = "Sticky HMM Bear >= 50%"
                else:
                    exit_reason = "Filter 1 / Trend Break"
                is_open = False
                bars_open = 0
                if hit_cap or hit_stop or own_crash or anchor_crash:
                    cd = CRYPTO_COOLDOWN
                    last_cd_trigger = exit_reason
                last_block_reason = exit_reason
            else:
                bars_open += 1

        if is_open:
            pos_ext[t] = 0.65 if ((vz > 1.10 or p_bear > 0.40) and dn_dom) else 1.0

        if t < n - 1:
            p = float(pos_ext[t])
            dpos = abs(p - prev_p)
            r_adj = p * bar_simple[t + 1]
            if dpos > 0.0:
                r_adj = (1.0 + r_adj) * (1.0 - dpos * CRYPTO_COST_ONEWAY) - 1.0
            if p > 0.0:
                if active_trade is None:
                    active_trade = {"entry_date": str(idx[t].date()), "entry_px": float(closes[t]), "eq": 1.0, "bars": 0}
                active_trade["eq"] *= 1.0 + r_adj
                active_trade["bars"] += 1
            elif active_trade is not None:
                active_trade["eq"] *= 1.0 + r_adj
                net_ret = float(active_trade["eq"] - 1.0)
                trades_list.append(
                    {
                        "entry_date": active_trade["entry_date"],
                        "exit_date": str(idx[t].date()),
                        "days_held": int(active_trade["bars"]),
                        "entry_px_local": float(active_trade["entry_px"]),
                        "exit_px_local": float(closes[t]),
                        "exit_reason": exit_reason or "Gate Exit",
                        "net_ret_pct": round(net_ret * 100.0, 2),
                        "pnl_500_usd": round(500.0 * net_ret, 2),
                        "is_open": False,
                    }
                )
                active_trade = None
            prev_p = p

    # Hard internal assertion: bit-for-bit match against run_crypto_v2_panel on [0 : n - 1]
    if np.max(np.abs(pos_ext[: n - 1] - pos_ref[: n - 1])) > 1e-12:
        raise AssertionError(f"Crypto trace diverged from run_crypto_v2_panel for {sym}")

    last_close = float(closes[t_last])
    if pos_ext[t_last] > 0.0:
        if active_trade is not None:
            net_ret = float(active_trade["eq"] - 1.0)
            ent_dt, ent_px = active_trade["entry_date"], active_trade["entry_px"]
        else:
            net_ret, ent_dt, ent_px = 0.0, str(idx[t_last].date()), float(entry_px)
        trades_list.append(
            {
                "entry_date": ent_dt,
                "exit_date": "OPEN",
                "days_held": int(bars_open),
                "entry_px_local": float(ent_px),
                "exit_px_local": last_close,
                "exit_reason": "Active Campaign",
                "net_ret_pct": round(net_ret * 100.0, 2),
                "pnl_500_usd": round(500.0 * net_ret, 2),
                "is_open": True,
            }
        )

    pos_now = float(pos_ext[t_last])
    vz_now = float(feat["gjr_vol_z"][t_last])
    dn_dom_now = bool(feat["dn_semi"][t_last] > feat["up_semi"][t_last] * 1.05)
    if pos_now == 1.0:
        status = "BUY / HOLD FULL (1.0x)"
        reason_now = (
            f"Upside Rocket Shield (1.0x): GJR Z={vz_now:+.2f}"
            if (vz_now > 1.10 and not dn_dom_now)
            else f"Trend + BTC Clear (Day {bars_open}/{CRYPTO_MAX_HOLD})"
        )
    elif pos_now == 0.65:
        status = "HOLD TRIMMED (0.65x)"
        reason_now = f"Downside Vol/HMM Trim: GJR Z={vz_now:+.2f}, P(Bear)={hmm_p[t_last,0]*100:.0f}%"
    elif cd > 0:
        status = "COOLDOWN (4d)"
        reason_now = f"{last_cd_trigger} ({cd}d left)"
    else:
        status = "STAY IN CASH (0x)"
        reason_now = last_block_reason or "Gate Blocked"

    stop_px = (entry_px * (1.0 - CRYPTO_HARD_STOP)) if is_open else (last_close * (1.0 - CRYPTO_HARD_STOP))
    dist_stop = ((last_close / stop_px - 1.0) * 100.0) if stop_px > 0 else None
    return pos_ext, {
        "status": status,
        "signal_mult": round(pos_now, 2),
        "reason": reason_now,
        "days_held": int(bars_open) if is_open else 0,
        "max_hold": int(CRYPTO_MAX_HOLD),
        "cooldown_left": int(cd),
        "entry_date": trades_list[-1]["entry_date"] if (is_open and trades_list) else None,
        "entry_price_local": float(entry_px) if is_open else None,
        "hard_stop_local": float(stop_px),
        "hard_stop_is_live_entry": bool(is_open),
        "distance_to_stop_pct": round(float(dist_stop), 2) if dist_stop is not None else None,
        "trades_history": list(reversed(trades_list)),
    }


def analyze_crypto_panel_v2(
    crypto_items: list[dict[str, Any]],
    use_live_cache: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Run locked Crypto V2 panel with silent BTC anchor guardrail and exact ledger parity."""
    visible_syms = [req_key(x, "symbol").upper() for x in crypto_items]
    meta_map = {req_key(x, "symbol").upper(): x for x in crypto_items}
    if "BTC" not in meta_map:
        meta_map["BTC"] = {"symbol": "BTC", "name": "Bitcoin (BTC/USDT)", "ref_csv": str(BTC_REF_CSV)}

    panel_full: dict[str, pd.DataFrame] = {}
    short_coins: dict[str, pd.DataFrame] = {}

    for sym, item in meta_map.items():
        live_csv = LIVE_CRYPTO_DIR / f"{sym}.csv"
        if use_live_cache and live_csv.exists():
            df = filter_closed_crypto_df(load_crypto_csv(live_csv))
        elif item.get("ref_csv") and (APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"]).exists():
            df = load_crypto_csv((APP_DIR / item["ref_csv"]) if not Path(item["ref_csv"]).is_absolute() else Path(item["ref_csv"]))
        elif live_csv.exists():
            df = filter_closed_crypto_df(load_crypto_csv(live_csv))
        else:
            raise FileNotFoundError(f"No 1d CSV found for crypto {sym!r}")

        if len(df) < CRYPTO_BURN:
            short_coins[sym] = df
        else:
            panel_full[sym] = df

    if "BTC" not in panel_full:
        raise RuntimeError("BTC must have >= 365 closed UTC bars for BTC Master Traffic Light.")

    res_map = run_crypto_v2_panel(panel_full, max_hold_days=CRYPTO_MAX_HOLD)
    btc_f = res_map["BTC"]["feat"]
    btc_h = res_map["BTC"]["hmm_probs"]
    tb = len(btc_f["closes"]) - 1
    btc_dn_dom = bool(btc_f["dn_semi"][tb] > btc_f["up_semi"][tb] * 1.05)
    btc_bull = bool(
        (btc_f["closes"][tb] > btc_f["sma_struct"][tb])
        and (btc_f["drift_90d"][tb] > 0.0)
        and (btc_h[tb, 0] < 0.50)
    )
    btc_crash = bool(
        (((btc_f["ret_1d_eq"][tb] < -0.045) or (btc_f["ret_2d_eq"][tb] < -0.075)) and btc_dn_dom and ((btc_f["gjr_vol_z"][tb] > 1.0) or (btc_f["bocpd_bp"][tb] > 0.25)))
        or ((btc_h[tb, 0] > 0.60) and btc_dn_dom and (btc_f["gjr_vol_z"][tb] > 0.8))
    )
    btc_traffic = {
        "is_green": bool(btc_bull and not btc_crash),
        "label": "GREEN (Uptrend)" if (btc_bull and not btc_crash) else "RED / CAUTION (Bear / Cash Shield)",
        "btc_date": str(btc_f["index"][tb].date()),
        "btc_close_usd": float(btc_f["closes"][tb]),
        "btc_sma150_usd": float(btc_f["sma_struct"][tb]),
        "btc_drift_90d_pct": round(100.0 * (math.exp(float(btc_f["drift_90d"][tb])) - 1.0), 2),
        "btc_hmm_p_bear_pct": round(float(btc_h[tb, 0]) * 100.0, 1),
        "btc_crash_override": btc_crash,
    }

    records: list[dict[str, Any]] = []
    sers_for_port: list[pd.Series] = []
    tot_ytd_500 = 0.0

    for sym in visible_syms:
        item = meta_map[sym]
        if sym in short_coins:
            df = short_coins[sym]
            last_c = float(df["Close"].iloc[-1])
            last_dt = str(df.index[-1].date())
            records.append(
                {
                    "asset_type": "CRYPTO",
                    "symbol": sym,
                    "name": req_key(item, "name"),
                    "currency": "USDT",
                    "fx_ok": True,
                    "usd_per_local": 1.0,
                    "rows": int(len(df)),
                    "first_date": str(df.index[0].date()),
                    "last_date": last_dt,
                    "last_close_local": last_c,
                    "last_close_usd": last_c,
                    "insufficient_history": True,
                    "metrics": None,
                    "live": {
                        "90": {
                            "status": f"INSUFFICIENT HISTORY (< {CRYPTO_BURN} BARS)",
                            "signal_mult": 0.0,
                            "reason": f"Only {len(df)}/{CRYPTO_BURN} closed UTC bars available",
                            "days_held": 0,
                            "max_hold": CRYPTO_MAX_HOLD,
                            "cooldown_left": 0,
                            "entry_date": None,
                            "entry_price_local": None,
                            "hard_stop_local": last_c * (1.0 - CRYPTO_HARD_STOP),
                            "hard_stop_is_live_entry": False,
                            "distance_to_stop_pct": round(CRYPTO_HARD_STOP * 100.0, 2),
                            "trades_history": [],
                        }
                    },
                    "diagnostics": {"sma_struct": None, "hurst_diag": None},
                    "chart": {
                        "dates": [str(d.date()) for d in df.index[-CHART_BARS:]],
                        "closes": [float(x) for x in df["Close"].to_numpy()[-CHART_BARS:]],
                        "sma_struct": [None] * min(len(df), CHART_BARS),
                        "up_semi_pct": [],
                        "dn_semi_pct": [],
                        "gjr_vol_z": [],
                        "pos_90": [0.0] * min(len(df), CHART_BARS),
                    },
                }
            )
            continue

        df = panel_full[sym]
        r_obj = res_map[sym]
        pos_ref = r_obj["pos"]
        feat = r_obj["feat"]
        hmm_p = r_obj["hmm_probs"]

        pos_ext, live_90 = _trace_crypto_live(sym, df, pos_ref, feat, btc_f, hmm_p, btc_h)
        d_s, n_tr, n_w = eval_pos_to_daily_utc(df, pos_ref)
        sers_for_port.append(d_s)

        sub_26 = d_s[d_s.index >= YTD_START]
        end_500 = round(500.0 * float(np.prod(1.0 + sub_26.to_numpy(dtype=np.float64))), 2)
        pnl_500 = round(end_500 - 500.0, 2)
        tot_ytd_500 += pnl_500
        m_comm = _perf_metrics(d_s[d_s.index >= COMMON_START], 365.0)

        # Also compute Buy & Hold 2026 YTD on $500 for honest benchmark comparison
        bh_pos = np.zeros(len(df), dtype=np.float64)
        bh_pos[CRYPTO_BURN - 1 : len(df) - 1] = 1.0
        d_bh, _, _ = eval_pos_to_daily_utc(df, bh_pos, is_buy_hold=True)
        bh_26 = d_bh[d_bh.index >= YTD_START]
        bh_pnl_500 = round(500.0 * float(np.prod(1.0 + bh_26.to_numpy(dtype=np.float64))) - 500.0, 2)

        t_last = len(df) - 1
        last_close = float(df["Close"].iloc[-1])
        sma_now = float(feat["sma_struct"][t_last])
        # Compute GJR standardized innovations on trailing 365d for read-only Hurst gauge
        r_sub_z = feat["r_log"][-CRYPTO_BURN:]
        gjr_sub = np.maximum(feat["gjr_sd"][-CRYPTO_BURN:], 1e-6)
        z_est = np.clip(r_sub_z / gjr_sub, -8.0, 8.0)

        sl = slice(max(0, len(df) - CHART_BARS), len(df))
        records.append(
            {
                "asset_type": "CRYPTO",
                "symbol": sym,
                "name": req_key(item, "name"),
                "currency": "USDT",
                "fx_ok": True,
                "usd_per_local": 1.0,
                "rows": int(len(df)),
                "first_date": str(df.index[0].date()),
                "last_date": str(df.index[-1].date()),
                "last_close_local": last_close,
                "last_close_usd": last_close,
                "insufficient_history": False,
                "metrics": {
                    "latest_signal_pos": float(pos_ref[-2]),
                    "trades": int(n_tr),
                    "win_rate_pct": round(100.0 * n_w / n_tr, 1) if n_tr else 0.0,
                    "common_2022_2026": m_comm,
                    "ytd_2026_500_end": end_500,
                    "ytd_2026_500_pnl": pnl_500,
                    "bh_ytd_2026_500_pnl": bh_pnl_500,
                },
                "live": {"90": live_90},
                "diagnostics": {
                    "sma_struct": sma_now,
                    "pct_vs_sma": round(100.0 * (last_close / sma_now - 1.0), 2),
                    "drift_short_pct": round(100.0 * (math.exp(float(feat["drift_90d"][t_last])) - 1.0), 2),
                    "drift_long_pct": round(100.0 * (math.exp(float(feat["drift_365d"][t_last])) - 1.0), 2),
                    "gjr_ann_vol_pct": round(float(feat["gjr_sd"][t_last] * math.sqrt(365.0) * 100.0), 2),
                    "gjr_vol_z": round(float(feat["gjr_vol_z"][t_last]), 3),
                    "up_semi_pct": round(float(feat["up_semi"][t_last] * 100.0), 2),
                    "dn_semi_pct": round(float(feat["dn_semi"][t_last] * 100.0), 2),
                    "hmm_p_bear": round(float(hmm_p[t_last, 0]), 3),
                    "bocpd_break_prob": round(float(feat["bocpd_bp"][t_last]), 3),
                    "hurst_diag": _hurst_diagnostic(z_est),
                },
                "chart": {
                    "dates": [str(d.date()) for d in df.index[sl]],
                    "closes": [float(x) for x in feat["closes"][sl]],
                    "sma_struct": [_safe_float(x) for x in feat["sma_struct"][sl]],
                    "up_semi_pct": [_safe_float(round(float(x * 100.0), 2)) if np.isfinite(x) else None for x in feat["up_semi"][sl]],
                    "dn_semi_pct": [_safe_float(round(float(x * 100.0), 2)) if np.isfinite(x) else None for x in feat["dn_semi"][sl]],
                    "gjr_vol_z": [_safe_float(round(float(x), 3)) if np.isfinite(x) else None for x in feat["gjr_vol_z"][sl]],
                    "pos_90": [round(float(x), 2) for x in pos_ext[sl]],
                },
            }
        )

    crypto_port = {}
    if sers_for_port:
        idx_c = pd.DatetimeIndex(sorted({dt for s in sers_for_port for dt in s.index if dt >= COMMON_START}))
        port_s = pd.concat([s.reindex(idx_c) for s in sers_for_port], axis=1).mean(axis=1, skipna=True).fillna(0.0)
        crypto_port = {
            "portfolio_2022_2026": _perf_metrics(port_s, 365.0),
            "portfolio_all7_2024_2026": _perf_metrics(port_s[idx_c >= ALL7_START], 365.0),
            "ytd_2026_500_each_pnl": round(tot_ytd_500, 2),
        }

    return records, btc_traffic, crypto_port


# -------------------- Unified Snapshot Builder --------------------
def build_v2_snapshot(mode: str = "reference", wl: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build complete dual-track V2 snapshot ('reference' uses read-only ref CSVs; 'live' refreshes data_live_cache)."""
    t0 = time.time()
    wl = wl if wl is not None else load_watchlist()
    stock_items = wl["stocks"]
    crypto_items = wl["crypto"]
    use_live = mode == "live"

    refresh_notes: dict[str, Any] = {}
    ccys = [req_key(x, "currency") for x in stock_items]
    if use_live:
        refresh_notes["stocks"] = refresh_stocks_live_cache(stock_items)
        refresh_notes["crypto"] = refresh_crypto_live_cache(crypto_items)
        fx_payload = fetch_fx_rates(ccys)
    else:
        fx_payload = load_fx_rates(ccys, allow_network=False)

    fx_rates = req_key(fx_payload, "rates")
    stock_tasks = [(item, fx_rates, use_live) for item in stock_items]
    if len(stock_tasks) > 1:
        max_w = min(8, os.cpu_count() or 4, len(stock_tasks))
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
            stock_records = list(ex.map(_worker_stock, stock_tasks))
    else:
        stock_records = [_worker_stock(t) for t in stock_tasks]

    crypto_records, btc_traffic, crypto_port = analyze_crypto_panel_v2(crypto_items, use_live_cache=use_live)

    snap = {
        "version": "V2_Unified_Dual_Track",
        "mode": mode,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_sec": round(time.time() - t0, 2),
        "fx": fx_payload,
        "btc_traffic_light": btc_traffic,
        "crypto_portfolio": crypto_port,
        "refresh_notes": refresh_notes,
        "stocks": stock_records,
        "crypto": crypto_records,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = LIVE_SNAPSHOT_PATH if use_live else REF_SNAPSHOT_PATH
    target.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    return snap


def add_custom_stock_v2(ticker: str, fx_rates: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch closed daily bars + live currency for a new stock and analyze immediately."""
    tk = ticker.strip().upper()
    if not tk or tk.endswith("-USD") or "/" in tk:
        raise ValueError("Enter a stock ticker (e.g., NVDA or AZN.L); use the Crypto tab for coins.")
    tkr_obj = yf.Ticker(tk)
    hist = tkr_obj.history(start="2013-01-01", interval="1d", auto_adjust=True, actions=False)
    df = drop_unclosed_stock_bar(hist, tk) if (hist is not None and not hist.empty) else pd.DataFrame()
    if df.empty:
        df = drop_unclosed_stock_bar(_fetch_stooq_fallback(tk), tk)
    if df.empty:
        raise ValueError(f"No closed daily bars found for stock {tk!r}.")

    ccy = None
    try:
        fi = tkr_obj.fast_info
        ccy = fi["currency"] if "currency" in fi else getattr(fi, "currency", None)
    except Exception:
        ccy = None
    if not ccy:
        ccy = "GBp" if tk.endswith(".L") else "USD"
    ccy = str(ccy)

    nice_name = tk
    try:
        info = tkr_obj.info
        if "shortName" in info and info["shortName"]:
            nice_name = str(info["shortName"])
    except Exception:
        pass

    LIVE_STOCK_DIR.mkdir(parents=True, exist_ok=True)
    live_csv = LIVE_STOCK_DIR / f"{tk.replace('.', '_')}.csv"
    df.to_csv(live_csv, index_label="Date")

    if ccy not in fx_rates:
        fx_payload = fetch_fx_rates(list(fx_rates.keys()) + [ccy])
        fx_rates = req_key(fx_payload, "rates")

    rel_csv = live_csv.relative_to(APP_DIR).as_posix()
    wl_entry = {"ticker": tk, "name": nice_name, "currency": ccy, "ref_csv": rel_csv}
    record = analyze_stock_v2(tk, nice_name, ccy, df, fx_rates)
    return wl_entry, record


def add_custom_crypto_v2(symbol: str, use_live_cache: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fetch closed 1d UTC Binance candles for {SYM}USDT and analyze with BTC Traffic Light."""
    sym = symbol.strip().upper().replace("USDT", "").replace("-USD", "")
    if not sym or not sym.isalnum():
        raise ValueError("Enter a valid crypto ticker symbol (e.g., LINK, AVAX, DOGE).")
    df = fetch_binance_1d_klines(sym)
    if df.empty:
        raise ValueError(f"Invalid Binance USDT pair or no closed 1d candles for {sym}USDT.")
    LIVE_CRYPTO_DIR.mkdir(parents=True, exist_ok=True)
    live_csv = LIVE_CRYPTO_DIR / f"{sym}.csv"
    df.to_csv(live_csv, index=False)

    rel_csv = live_csv.relative_to(APP_DIR).as_posix()
    wl_entry = {"symbol": sym, "name": f"{sym} ({sym}/USDT)", "ref_csv": rel_csv}
    recs, btc_tl, _ = analyze_crypto_panel_v2([wl_entry], use_live_cache=use_live_cache)
    return wl_entry, recs[0], btc_tl


def persist_record_to_live_snapshot(rec: dict[str, Any], btc_tl: dict[str, Any] | None = None) -> Path:
    """Save added stock/crypto record directly into cache/v2_live_snapshot.json so F5 reloads keep it."""
    src = LIVE_SNAPSHOT_PATH if LIVE_SNAPSHOT_PATH.exists() else REF_SNAPSHOT_PATH
    snap = json.loads(src.read_text(encoding="utf-8"))
    key = "stocks" if rec["asset_type"] == "STOCK" else "crypto"
    sym_u = rec["symbol"].upper()
    snap[key] = [x for x in snap[key] if x["symbol"].upper() != sym_u] + [rec]
    if btc_tl is not None:
        snap["btc_traffic_light"] = btc_tl
    snap["mode"] = "live"
    snap["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LIVE_SNAPSHOT_PATH.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    return LIVE_SNAPSHOT_PATH


def remove_record_from_live_snapshot(asset_type: str, sym: str) -> Path | None:
    """Remove deleted stock/crypto from cache/v2_live_snapshot.json so F5 reloads stay clean."""
    src = LIVE_SNAPSHOT_PATH if LIVE_SNAPSHOT_PATH.exists() else REF_SNAPSHOT_PATH
    if not src.exists():
        return None
    snap = json.loads(src.read_text(encoding="utf-8"))
    key = "stocks" if asset_type == "STOCK" else "crypto"
    sym_u = sym.upper()
    snap[key] = [x for x in snap[key] if x["symbol"].upper() != sym_u]
    snap["mode"] = "live"
    LIVE_SNAPSHOT_PATH.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    return LIVE_SNAPSHOT_PATH


def sync_files_to_github(
    rel_paths: list[str],
    commit_msg: str,
    gh_token: str | None,
    gh_repo: str = "sherry12344444-lang/Regime-monitor-GARCH-Hurst",
    branch: str = "main",
) -> tuple[bool, str]:
    """Commit all updated files in ONE atomic GitHub commit so Streamlit never restarts mid-sync."""
    if not gh_token or not gh_repo:
        return False, "local_only"
    headers = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    base = f"https://api.github.com/repos/{gh_repo}/git"
    try:
        r_ref = requests.get(f"{base}/ref/heads/{branch}", headers=headers, timeout=20)
        if r_ref.status_code != 200:
            return False, f"GitHub sync HTTP {r_ref.status_code} on ref"
        head_sha = r_ref.json()["object"]["sha"]

        r_cmt = requests.get(f"{base}/commits/{head_sha}", headers=headers, timeout=20)
        if r_cmt.status_code != 200:
            return False, f"GitHub sync HTTP {r_cmt.status_code} on commit"
        base_tree = r_cmt.json()["tree"]["sha"]

        tree_items = []
        for rel in rel_paths:
            fpath = APP_DIR / rel
            if not fpath.exists():
                continue
            r_blob = requests.post(
                f"{base}/blobs",
                headers=headers,
                json={"content": base64.b64encode(fpath.read_bytes()).decode("ascii"), "encoding": "base64"},
                timeout=60,
            )
            if r_blob.status_code not in (200, 201):
                return False, f"GitHub sync HTTP {r_blob.status_code} on blob {rel}"
            tree_items.append({"path": rel, "mode": "100644", "type": "blob", "sha": r_blob.json()["sha"]})

        if not tree_items:
            return True, "github_synced"

        r_tree = requests.post(f"{base}/trees", headers=headers, json={"base_tree": base_tree, "tree": tree_items}, timeout=30)
        if r_tree.status_code not in (200, 201):
            return False, f"GitHub sync HTTP {r_tree.status_code} on tree"

        r_new = requests.post(
            f"{base}/commits",
            headers=headers,
            json={"message": f"{commit_msg} [skip ci]", "tree": r_tree.json()["sha"], "parents": [head_sha]},
            timeout=20,
        )
        if r_new.status_code not in (200, 201):
            return False, f"GitHub sync HTTP {r_new.status_code} on commit"

        r_upd = requests.patch(f"{base}/refs/heads/{branch}", headers=headers, json={"sha": r_new.json()["sha"]}, timeout=20)
        if r_upd.status_code != 200:
            return False, f"GitHub sync HTTP {r_upd.status_code} on ref update"
    except Exception as exc:
        return False, f"GitHub sync error: {exc}"
    return True, "github_synced"


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 Unified Dual-Track Engine")
    parser.add_argument("--build-ref", action="store_true", help="Build verified reference snapshot (11 stocks + 7 crypto)")
    parser.add_argument("--refresh-live", action="store_true", help="Refresh live closed bars into data_live_cache/")
    args = parser.parse_args()

    if args.build_ref:
        snap = build_v2_snapshot(mode="reference")
        print(
            f"V2 REF SNAPSHOT BUILT in {snap['build_sec']}s -> {REF_SNAPSHOT_PATH} | "
            f"Stocks={len(snap['stocks'])}, Crypto={len(snap['crypto'])}, "
            f"BTC Traffic Light={snap['btc_traffic_light']['label']}"
        )
    if args.refresh_live:
        snap = build_v2_snapshot(mode="live")
        print(
            f"V2 LIVE SNAPSHOT BUILT in {snap['build_sec']}s -> {LIVE_SNAPSHOT_PATH} | "
            f"Stocks={len(snap['stocks'])}, Crypto={len(snap['crypto'])}"
        )


if __name__ == "__main__":
    main()
