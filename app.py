"""V2 Unified Dual-Track Monitor App (Streamlit + Plotly): 11 Chosen Stocks (252D) + 7 Crypto (365D UTC)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import v2_engine as eng

st.set_page_config(
    page_title="V3 Cloud Dual-Track Regime & GJR-GARCH Monitor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2.6rem; padding-bottom: 2.2rem; max-width: 1460px; }
      div[data-testid="stMetricValue"] { font-size: 1.28rem; }
      div[data-testid="stMetricDelta"] { font-size: 0.8rem; }
      .pill-row { display:flex; flex-wrap:wrap; gap:8px; margin: 4px 0 12px 0; align-items:center; }
      .pill { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; border:1px solid #2b384e; background:#141b26; color:#e5ecf6; }
      .pill-green { background:rgba(16,185,129,0.16); border-color:rgba(16,185,129,0.45); color:#34d399; }
      .pill-red { background:rgba(244,63,94,0.16); border-color:rgba(244,63,94,0.45); color:#fda4af; }
      .pill-amber { background:rgba(245,158,11,0.16); border-color:rgba(245,158,11,0.45); color:#fbbf24; }
      .pill-blue { background:rgba(56,189,248,0.14); border-color:rgba(56,189,248,0.40); color:#7dd3fc; }
      .badge { display:inline-block; padding:2px 7px; border-radius:6px; font-size:11.5px; font-weight:700; }
      .b-green { background:rgba(16,185,129,0.18); color:#34d399; border:1px solid rgba(16,185,129,0.4); }
      .b-amber { background:rgba(245,158,11,0.18); color:#fbbf24; border:1px solid rgba(245,158,11,0.4); }
      .b-blue { background:rgba(56,189,248,0.18); color:#7dd3fc; border:1px solid rgba(56,189,248,0.4); }
      .b-red { background:rgba(244,63,94,0.15); color:#fda4af; border:1px solid rgba(244,63,94,0.35); }
      .b-purple { background:rgba(167,139,250,0.18); color:#c4b5fd; border:1px solid rgba(167,139,250,0.4); }
      .row-sub { font-size:11.5px; color:#94a3b8; line-height:1.25; }
      .crypto-stop-tip { font-size:10.5px; color:#fbbf24; font-weight:600; }
      .tbl-hdr { font-size:11px; text-transform:uppercase; letter-spacing:0.04em; color:#94a3b8; font-weight:700; padding-bottom:6px; border-bottom:1px solid #253147; }
      div[data-testid="stHorizontalBlock"] { align-items: center; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_snapshot_cached(path_str: str, mtime: float) -> dict[str, Any]:
    _ = mtime
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def _active_snapshot_path(mode: str) -> Path:
    if mode == "live" and eng.LIVE_SNAPSHOT_PATH.exists():
        return eng.LIVE_SNAPSHOT_PATH
    return eng.REF_SNAPSHOT_PATH


def _get_gh_creds() -> tuple[str | None, str]:
    token = os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPO", "sherry12344444-lang/Regime-monitor-GARCH-Hurst")
    try:
        if not token and "GITHUB_TOKEN" in st.secrets:
            token = str(st.secrets["GITHUB_TOKEN"]).strip()
        if "GITHUB_REPO" in st.secrets:
            repo = str(st.secrets["GITHUB_REPO"]).strip()
    except Exception:
        pass
    return token, repo


def _init_state() -> None:
    if "data_mode" not in st.session_state:
        st.session_state.data_mode = "live" if eng.LIVE_SNAPSHOT_PATH.exists() else "reference"
    st.session_state.watchlist = eng.load_watchlist()
    if "selected_key" not in st.session_state:
        st.session_state.selected_key = ("STOCK", "RR.L")
    if "flash_msg" not in st.session_state:
        st.session_state.flash_msg = None


def _fmt_local(val: float | None, ccy: str) -> str:
    if ccy in ("GBp", "GBX"):
        return eng.fmt_price(val, "", "p")
    if ccy == "GBP":
        return eng.fmt_price(val, "£", "")
    if ccy == "EUR":
        return eng.fmt_price(val, "€", "")
    if ccy in ("USD", "USDT"):
        return eng.fmt_price(val, "$", "")
    return eng.fmt_price(val, "", f" {ccy}")


def _badge_cls(status: str) -> str:
    if status.startswith("BUY"):
        return "b-green"
    if status.startswith("HOLD TRIMMED"):
        return "b-amber"
    if status.startswith("COOLDOWN"):
        return "b-blue"
    if status.startswith("INSUFFICIENT"):
        return "b-purple"
    return "b-red"


def _get_horizon_block(rec: dict[str, Any], stock_horizon: str) -> dict[str, Any]:
    if rec["asset_type"] == "STOCK":
        return rec["live"][stock_horizon]
    return rec["live"]["90"]


def _get_ytd_500(rec: dict[str, Any], stock_horizon: str) -> tuple[float, float]:
    if rec["insufficient_history"]:
        return 0.0, 0.0
    if rec["asset_type"] == "STOCK":
        cfg = "2_Locked_GJR_4m_84d_Stop12" if stock_horizon == "84" else "3_Locked_GJR_6m_126d_Stop12"
        st_pnl = float(rec["strategies"][cfg]["ytd_2026_500_pnl"])
        bh_pnl = float(rec["strategies"]["0_Buy_Hold_504d"]["ytd_2026_500_pnl"])
        return st_pnl, bh_pnl
    m = rec["metrics"]
    return float(m["ytd_2026_500_pnl"]), float(m["bh_ytd_2026_500_pnl"])


def _delete_asset(asset_type: str, sym: str) -> None:
    wl = st.session_state.watchlist
    if asset_type == "STOCK":
        wl["stocks"] = [x for x in wl["stocks"] if x["ticker"].upper() != sym.upper()]
    else:
        wl["crypto"] = [x for x in wl["crypto"] if x["symbol"].upper() != sym.upper()]
    eng.save_watchlist(wl)
    eng.remove_record_from_live_snapshot(asset_type, sym)
    st.session_state.data_mode = "live"
    st.session_state.watchlist = wl
    load_snapshot_cached.clear()
    tok, repo = _get_gh_creds()
    synced, _ = eng.sync_files_to_github(
        ["watchlist_state.json", "cache/v2_live_snapshot.json"],
        f"Remove {sym} from watchlist",
        tok,
        repo,
    )
    note = " & synced to GitHub" if synced else ""
    st.session_state.flash_msg = ("info", f"Removed {sym} ({asset_type}) permanently{note}.")


def _build_price_chart(rec: dict[str, Any], stock_horizon: str) -> go.Figure:
    ch = rec["chart"]
    lv = _get_horizon_block(rec, stock_horizon)
    dates = ch["dates"]
    closes = ch["closes"]
    sma = ch["sma_struct"]
    pos_key = "pos_90" if rec["asset_type"] == "CRYPTO" else ("pos_84" if stock_horizon == "84" else "pos_126")
    pos = ch[pos_key]
    sma_lbl = "SMA150" if rec["asset_type"] == "CRYPTO" else "SMA200"
    is_micro = rec["last_close_local"] < 0.01
    tick_fmt = ".8f" if is_micro else (".4f" if rec["last_close_local"] < 1.0 else ",.2f")

    fig = go.Figure()
    # Shaded campaign zones
    i, n = 0, len(pos)
    while i < n:
        if pos[i] > 0:
            p_val = pos[i]
            j = i + 1
            while j < n and pos[j] == p_val:
                j += 1
            color = "rgba(16,185,129,0.14)" if p_val >= 1.0 else "rgba(245,158,11,0.18)"
            fig.add_vrect(x0=dates[i], x1=dates[j - 1], fillcolor=color, line_width=0, layer="below")
            i = j
        else:
            i += 1

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=closes,
            name="Close",
            line=dict(color="#e2e8f0", width=1.8),
            hovertemplate=f"%{{x}}<br>Close: %{{y:{tick_fmt}}} {rec['currency']}<extra></extra>",
        )
    )
    if any(v is not None for v in sma):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=sma,
                name=sma_lbl,
                line=dict(color="#f59e0b", width=1.4, dash="dash"),
                hovertemplate=f"%{{x}}<br>{sma_lbl}: %{{y:{tick_fmt}}}<extra></extra>",
            )
        )

    # Entry / Exit markers
    en_x, en_y, ex_x, ex_y = [], [], [], []
    for k in range(1, n):
        if pos[k - 1] == 0 and pos[k] > 0:
            en_x.append(dates[k])
            en_y.append(closes[k])
        elif pos[k - 1] > 0 and pos[k] == 0:
            ex_x.append(dates[k])
            ex_y.append(closes[k])
    if en_x:
        fig.add_trace(
            go.Scatter(
                x=en_x, y=en_y, mode="markers", name="Entry",
                marker=dict(symbol="triangle-up", size=9, color="#10b981"),
            )
        )
    if ex_x:
        fig.add_trace(
            go.Scatter(
                x=ex_x, y=ex_y, mode="markers", name="Exit",
                marker=dict(symbol="triangle-down", size=9, color="#f43f5e"),
            )
        )

    stop_val = lv["hard_stop_local"]
    fig.add_hline(
        y=stop_val,
        line_dash="dot",
        line_color="#f43f5e",
        annotation_text=f"-12% Stop ({_fmt_local(stop_val, rec['currency'])})",
        annotation_position="top left",
        annotation_font_color="#fda4af",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e141f",
        plot_bgcolor="#0e141f",
        height=350,
        margin=dict(l=12, r=12, t=42, b=52),
        title=dict(text=f"{rec['symbol']} Price, {sma_lbl}, -12% Stop & Shaded Zones", font=dict(size=13)),
        yaxis=dict(tickformat=tick_fmt, gridcolor="#1e293b"),
        xaxis=dict(gridcolor="#1e293b"),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=10.5)),
    )
    return fig


def _build_gjr_chart(rec: dict[str, Any]) -> go.Figure:
    ch = rec["chart"]
    dates = ch["dates"][-180:]
    up = ch["up_semi_pct"][-180:]
    dn = ch["dn_semi_pct"][-180:]
    vz = ch["gjr_vol_z"][-180:]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if up:
        step = max(1, len(dates) // 35)
        fig.add_trace(
            go.Bar(x=dates[::step], y=up[::step], name="Upside SemiVol %", marker_color="rgba(16,185,129,0.75)"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(x=dates[::step], y=dn[::step], name="Downside SemiVol %", marker_color="rgba(244,63,94,0.75)"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=dates, y=vz, name="GJR Vol Z", line=dict(color="#38bdf8", width=1.8)),
            secondary_y=True,
        )
        fig.add_hline(y=1.10, line_dash="dot", line_color="#fbbf24", secondary_y=True)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e141f",
        plot_bgcolor="#0e141f",
        barmode="group",
        height=350,
        margin=dict(l=12, r=12, t=42, b=52),
        title=dict(text="GJR Upside vs Downside SemiVol & Vol Z (Rocket Shield)", font=dict(size=13)),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=10.5)),
    )
    fig.update_yaxes(title_text="SemiVol %", gridcolor="#1e293b", secondary_y=False)
    fig.update_yaxes(title_text="GJR Vol Z", showgrid=False, secondary_y=True)
    return fig


def main() -> None:
    _init_state()
    snap_path = _active_snapshot_path(st.session_state.data_mode)
    if not snap_path.exists():
        st.error(f"Snapshot missing at {snap_path}. Run `v2_engine.py --build-ref` first.")
        st.stop()

    snap = load_snapshot_cached(str(snap_path), snap_path.stat().st_mtime)
    fx_rates = snap["fx"]["rates"]
    btc_tl = snap["btc_traffic_light"]

    # Map cached snapshot records
    rec_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in snap["stocks"]:
        rec_map[("STOCK", r["symbol"].upper())] = r
    for r in snap["crypto"]:
        rec_map[("CRYPTO", r["symbol"].upper())] = r

    # Header & Master Status Pills
    st.markdown("### Systematic Regime, GJR-GARCH & Campaign Monitor — **V3 Cloud (Dual-Track: Stocks + 24/7 Crypto)**")
    btc_cls = "pill-green" if btc_tl["is_green"] else "pill-red"
    gbp_info = fx_rates["GBP"]
    fx_parts = []
    if gbp_info["fx_ok"]:
        fx_parts.append(f"GBP/USD = {gbp_info['usd_per_unit']:.4f} ({gbp_info['as_of_date']})")
    if "EUR" in fx_rates and fx_rates["EUR"]["fx_ok"]:
        eur_info = fx_rates["EUR"]
        fx_parts.append(f"EUR/USD = {eur_info['usd_per_unit']:.4f} ({eur_info['as_of_date']})")
    fx_pill = (
        f"<span class='pill pill-blue'>Live FX: {' · '.join(fx_parts)}</span>"
        if fx_parts and gbp_info["fx_ok"] and (("EUR" not in fx_rates) or fx_rates["EUR"]["fx_ok"])
        else "<span class='pill pill-red'>FX WARNING: Live FX fetch incomplete (non-USD values unverified)</span>"
    )
    mode_lbl = "Live Refresh Cache" if snap["mode"] == "live" else "Cached Reference Mode (<=1e-9 Verified)"
    st.markdown(
        f"""
        <div class="pill-row">
          <span class="pill {btc_cls}">BTC Traffic Light: {btc_tl['label']} · BTC {eng.fmt_price(btc_tl['btc_close_usd'])} | P(Bear) {btc_tl['btc_hmm_p_bear_pct']}% | 90d {btc_tl['btc_drift_90d_pct']:+.1f}%</span>
          {fx_pill}
          <span class="pill">{mode_lbl} · Built {snap['generated_utc']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.flash_msg:
        lvl, msg = st.session_state.flash_msg
        if lvl == "error":
            st.error(msg)
        elif lvl == "success":
            st.success(msg)
        else:
            st.info(msg)
        st.session_state.flash_msg = None

    # Top Control & Capital Bar
    c1, c2, c3, c4, c5 = st.columns([1.2, 1.4, 2.0, 1.3, 1.1])
    with c1:
        per_asset_usd = float(
            st.number_input("Investment / Asset ($ USD)", min_value=10.0, value=500.0, step=50.0, key="cap_usd")
        )
    with c2:
        stock_h_lbl = st.radio(
            "Stock Max Hold (Crypto=90d)",
            options=["6 Months (126d)", "4 Months (84d)"],
            horizontal=True,
            key="stock_horizon_radio",
        )
        stock_horizon = "84" if "84d" in stock_h_lbl else "126"
    with c3:
        view_filter = st.radio(
            "Unified View Filter",
            options=["All Assets", "Stocks Only", "Crypto Only", "Go Green Only"],
            horizontal=True,
            key="view_filter_radio",
        )
    with c4:
        st.write("")
        if st.button("Refresh Live Closed Bars", type="primary", use_container_width=True):
            with st.spinner("Refreshing closed bars (batched yfinance/Stooq + Binance Vision)..."):
                try:
                    eng.build_v2_snapshot(mode="live", wl=st.session_state.watchlist)
                    st.session_state.data_mode = "live"
                    st.session_state.extra_records = {}
                    load_snapshot_cached.clear()
                    st.session_state.flash_msg = ("success", "Live closed bars refreshed cleanly into data_live_cache/.")
                    st.rerun()
                except Exception as exc:
                    st.session_state.flash_msg = ("error", f"Live refresh failed: {exc}")
                    st.rerun()
    with c5:
        st.write("")
        if st.button("Reset Default List", use_container_width=True):
            st.session_state.watchlist = eng.reset_default_watchlist()
            if eng.LIVE_SNAPSHOT_PATH.exists():
                eng.LIVE_SNAPSHOT_PATH.unlink()
            st.session_state.data_mode = "reference"
            load_snapshot_cached.clear()
            tok, repo = _get_gh_creds()
            eng.sync_files_to_github(["watchlist_state.json"], "Reset default watchlist", tok, repo)
            st.session_state.flash_msg = ("info", "Restored default 18-asset watchlist (11 Stocks + 7 Crypto).")
            st.rerun()

    # Add Stock or Crypto Inline Bar
    a1, a2, a3, a4 = st.columns([1.2, 1.6, 0.9, 3.3])
    with a1:
        add_kind = st.selectbox("Add Track", ["Stock (yfinance)", "Crypto (Binance USDT)"], label_visibility="collapsed")
    with a2:
        add_sym = st.text_input("Ticker", placeholder="Ticker: NVDA or LINK", label_visibility="collapsed")
    with a3:
        if st.button("+ Add Asset", use_container_width=True):
            sym_clean = add_sym.strip().upper()
            if not sym_clean:
                st.warning("Enter a ticker symbol first.")
            else:
                wl = st.session_state.watchlist
                tok, repo = _get_gh_creds()
                try:
                    if add_kind.startswith("Stock"):
                        if any(x["ticker"].upper() == sym_clean for x in wl["stocks"]):
                            raise ValueError(f"{sym_clean} is already in your Stocks list.")
                        with st.spinner(f"Fetching {sym_clean} closed daily bars & running GJR-GARCH..."):
                            entry, rec = eng.add_custom_stock_v2(sym_clean, fx_rates)
                        wl["stocks"].append(entry)
                        eng.save_watchlist(wl)
                        eng.persist_record_to_live_snapshot(rec)
                        st.session_state.data_mode = "live"
                        load_snapshot_cached.clear()
                        synced, sync_msg = eng.sync_files_to_github(
                            ["watchlist_state.json", entry["ref_csv"], "cache/fx_rates.json", "cache/v2_live_snapshot.json"],
                            f"Add stock {rec['symbol']}",
                            tok,
                            repo,
                        )
                        st.session_state.selected_key = ("STOCK", rec["symbol"].upper())
                        note = " (saved to GitHub)" if synced else f" (saved to disk — {sync_msg})"
                        st.session_state.flash_msg = ("success", f"Added stock {rec['symbol']} ({rec['rows']} closed bars){note}.")
                        st.rerun()
                    else:
                        sym_c = sym_clean.replace("USDT", "").replace("-USD", "")
                        if any(x["symbol"].upper() == sym_c for x in wl["crypto"]):
                            raise ValueError(f"{sym_c} is already in your Crypto list.")
                        with st.spinner(f"Fetching {sym_c}USDT closed UTC bars from Binance Vision..."):
                            entry, rec, btc_new = eng.add_custom_crypto_v2(sym_c, use_live_cache=(st.session_state.data_mode == "live"))
                        wl["crypto"].append(entry)
                        eng.save_watchlist(wl)
                        eng.persist_record_to_live_snapshot(rec, btc_tl=btc_new)
                        st.session_state.data_mode = "live"
                        load_snapshot_cached.clear()
                        synced, sync_msg = eng.sync_files_to_github(
                            ["watchlist_state.json", entry["ref_csv"], "cache/v2_live_snapshot.json"],
                            f"Add crypto {sym_c}",
                            tok,
                            repo,
                        )
                        st.session_state.selected_key = ("CRYPTO", sym_c)
                        note = " (saved to GitHub)" if synced else f" (saved to disk — {sync_msg})"
                        st.session_state.flash_msg = ("success", f"Added crypto {sym_c} ({rec['rows']} closed UTC bars){note}.")
                        st.rerun()
                except Exception as exc:
                    st.session_state.flash_msg = ("error", str(exc))
                    st.rerun()
    with a4:
        st.caption("Stocks: 252D (`-12%` Stop · 5d Cooldown · `0.70x` Trim) | Crypto: 365D UTC (`90d` Cap · `-12%` Stop · 4d Cooldown · `0.65x` Trim)")

    # Assemble visible rows according to persisted watchlist_state.json
    wl = st.session_state.watchlist
    all_visible: list[dict[str, Any]] = []
    for item in wl["stocks"]:
        k = ("STOCK", item["ticker"].upper())
        if k in rec_map:
            all_visible.append(rec_map[k])
    for item in wl["crypto"]:
        k = ("CRYPTO", item["symbol"].upper())
        if k in rec_map:
            all_visible.append(rec_map[k])

    if view_filter == "Stocks Only":
        rows = [r for r in all_visible if r["asset_type"] == "STOCK"]
    elif view_filter == "Crypto Only":
        rows = [r for r in all_visible if r["asset_type"] == "CRYPTO"]
    elif view_filter == "Go Green Only":
        rows = [r for r in all_visible if not r["insufficient_history"] and _get_horizon_block(r, stock_horizon)["signal_mult"] > 0]
    else:
        rows = all_visible

    # KPI Summary Strip
    scale = per_asset_usd / 500.0
    green_cnt = sum(1 for r in rows if not r["insufficient_history"] and _get_horizon_block(r, stock_horizon)["signal_mult"] > 0)
    trim_cnt = sum(1 for r in rows if not r["insufficient_history"] and 0 < _get_horizon_block(r, stock_horizon)["signal_mult"] < 1.0)
    deploy_usd = sum(per_asset_usd * _get_horizon_block(r, stock_horizon)["signal_mult"] for r in rows)
    max_cap_usd = per_asset_usd * len(rows)
    ytd_strat = sum(_get_ytd_500(r, stock_horizon)[0] * scale for r in rows)
    ytd_bh = sum(_get_ytd_500(r, stock_horizon)[1] * scale for r in rows)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Target Capital Deployed", f"${deploy_usd:,.2f}", f"of ${max_cap_usd:,.0f} ({len(rows)} assets × ${per_asset_usd:,.0f})")
    k2.metric("Go Green Signals", f"{green_cnt} / {len(rows)}", f"{trim_cnt} trimmed · {len(rows) - green_cnt} cash/cooldown")
    k3.metric("2026 YTD Strategy PnL", f"${ytd_strat:+,.2f}", f"Buy & Hold: ${ytd_bh:+,.2f}")
    cp = snap["crypto_portfolio"].get("portfolio_2022_2026", {})
    k4.metric(
        "Crypto 7-Coin Locked (2022–26)",
        f"{cp.get('cagr_pct', 0):+.2f}% CAGR" if cp else "--",
        f"Sharpe {cp.get('sharpe', 0):.3f} · MaxDD {cp.get('max_dd_pct', 0):.2f}%" if cp else "Reference ledger",
    )

    st.divider()

    # Executive Action Table with Row-Level ✕ Delete Button
    st.markdown(f"#### Executive Action Table ({len(rows)} assets shown)")
    col_w = [1.55, 2.35, 1.35, 1.55, 1.15, 1.25, 1.05, 1.25, 0.55]
    headers = ["Asset", "Status & Reason", "Last Close", "-12% Hard Stop", "Countdown", "Target $ / Qty", "2026 YTD", "Hurst (zₜ)", "Del"]
    hcols = st.columns(col_w)
    for hc, lbl in zip(hcols, headers):
        hc.markdown(f"<div class='tbl-hdr'>{lbl}</div>", unsafe_allow_html=True)

    if not rows:
        st.info("No assets match the current filter.")
    else:
        for r in rows:
            lv = _get_horizon_block(r, stock_horizon)
            d = r["diagnostics"]
            is_crypto = r["asset_type"] == "CRYPTO"
            alloc_usd = per_asset_usd * lv["signal_mult"]
            unit = r["symbol"] if is_crypto else "sh"
            qty_str = (
                eng.fmt_qty(alloc_usd / r["last_close_usd"], unit)
                if (r["last_close_usd"] and r["last_close_usd"] > 0 and alloc_usd > 0)
                else f"0 {unit}"
            )
            ytd_val = _get_ytd_500(r, stock_horizon)[0] * scale
            ytd_color = "#34d399" if ytd_val >= 0 else "#fb7185"

            rc = st.columns(col_w)
            track_tag = "CRYPTO 365D" if is_crypto else f"STOCK · {r['currency']}"
            rc[0].markdown(
                f"<strong>{r['symbol']}</strong> <span class='row-sub'>[{track_tag}]</span><div class='row-sub'>{r['name']}</div>",
                unsafe_allow_html=True,
            )
            rc[1].markdown(
                f"<span class='badge {_badge_cls(lv['status'])}'>{lv['status']}</span><div class='row-sub'>{lv['reason']}</div>",
                unsafe_allow_html=True,
            )
            if r["currency"] not in ("USD", "USDT"):
                usd_sub = f"{eng.fmt_price(r['last_close_usd'])} USD" if r["fx_ok"] else "<span style='color:#fda4af;'>FX Unavailable</span>"
                px_html = f"<strong>{_fmt_local(r['last_close_local'], r['currency'])}</strong><div class='row-sub'>{usd_sub}</div>"
            else:
                px_html = f"<strong>{eng.fmt_price(r['last_close_usd'])}</strong><div class='row-sub'>{r['last_date']}</div>"
            rc[2].markdown(px_html, unsafe_allow_html=True)

            stop_loc = lv["hard_stop_local"]
            stop_usd = (stop_loc * r["usd_per_local"]) if r["usd_per_local"] is not None else None
            stop_tag = "Live Stop" if lv["hard_stop_is_live_entry"] else "Ref -12%"
            if r["currency"] not in ("USD", "USDT"):
                st_html = f"<strong>{_fmt_local(stop_loc, r['currency'])}</strong><div class='row-sub'>{stop_tag} ({eng.fmt_price(stop_usd)})</div>"
            else:
                st_html = f"<strong>{eng.fmt_price(stop_usd if stop_usd is not None else stop_loc)}</strong><div class='row-sub'>{stop_tag} (+{lv['distance_to_stop_pct']:.1f}%)</div>"
            if is_crypto:
                st_html += "<div class='crypto-stop-tip'>Set -12% as Live Exchange Stop-Market Order</div>"
            rc[3].markdown(st_html, unsafe_allow_html=True)

            if lv["days_held"] > 0:
                cd_html = f"<strong>Day {lv['days_held']} of {lv['max_hold']}</strong>"
            elif lv["cooldown_left"] > 0:
                cd_html = f"<strong>{lv['cooldown_left']}d / {'4' if is_crypto else '5'}d left</strong>"
            else:
                cd_html = "<span class='row-sub'>Flat</span>"
            rc[4].markdown(cd_html, unsafe_allow_html=True)

            rc[5].markdown(f"<strong>${alloc_usd:,.2f}</strong><div class='row-sub'>{qty_str}</div>", unsafe_allow_html=True)
            rc[6].markdown(
                f"<strong style='color:{ytd_color};'>{'$' + format(ytd_val, '+,.2f')}</strong>"
                f"<div class='row-sub'>{(ytd_val/per_asset_usd)*100:+.1f}%</div>" if not r["insufficient_history"] else "<span class='row-sub'>N/A</span>",
                unsafe_allow_html=True,
            )

            hd = d.get("hurst_diag") if d else None
            if hd and hd["h_dfa2"] is not None:
                hc = "b-green" if hd["label"] == "Smooth Trend" else ("b-blue" if hd["label"] == "Neutral / Mixed" else "b-amber")
                rc[7].markdown(
                    f"<span class='badge {hc}'>{hd['label']}</span><div class='row-sub'>DFA2 {hd['h_dfa2']:.2f} · KS {hd['h_ksta']:.2f}</div>",
                    unsafe_allow_html=True,
                )
            else:
                rc[7].markdown("<span class='row-sub'>--</span>", unsafe_allow_html=True)

            if rc[8].button("✕", key=f"del_{r['asset_type']}_{r['symbol']}", help=f"Remove {r['symbol']}"):
                _delete_asset(r["asset_type"], r["symbol"])
                st.rerun()

    st.divider()

    # Single-Asset Drilldown View
    if rows:
        opts = [(r["asset_type"], r["symbol"]) for r in rows]
        if st.session_state.selected_key not in opts:
            st.session_state.selected_key = opts[0]
        sel_idx = opts.index(st.session_state.selected_key)
        chosen = st.selectbox(
            "Single-Asset Drilldown Selector",
            options=opts,
            index=sel_idx,
            format_func=lambda k: f"{k[1]} ({k[0]}) — {rec_map[k]['name']}",
        )
        st.session_state.selected_key = chosen
        rec = rec_map[chosen]
        lv = _get_horizon_block(rec, stock_horizon)
        d = rec["diagnostics"]

        if not rec["insufficient_history"]:
            d1, d2, d3, d4, d5, d6 = st.columns(6)
            sma_lbl = "SMA150" if rec["asset_type"] == "CRYPTO" else "SMA200"
            d1.metric(f"Close vs {sma_lbl}", f"{d['pct_vs_sma']:+.2f}%")
            d2.metric("Short / Long Drift", f"{d['drift_short_pct']:+.1f}% / {d['drift_long_pct']:+.1f}%")
            d3.metric("GJR Vol / Vol Z", f"{d['gjr_ann_vol_pct']:.1f}% / {d['gjr_vol_z']:+.2f}")
            d4.metric("Up vs Dn SemiVol", f"{d['up_semi_pct']:.1f}% vs {d['dn_semi_pct']:.1f}%")
            d5.metric("HMM Bear / BOCPD", f"{d['hmm_p_bear']*100:.1f}% / {d['bocpd_break_prob']*100:.1f}%")
            if rec["asset_type"] == "STOCK":
                cfg = "2_Locked_GJR_4m_84d_Stop12" if stock_horizon == "84" else "3_Locked_GJR_6m_126d_Stop12"
                st_m = rec["strategies"][cfg]
                d6.metric(f"Backtest ({stock_horizon}d)", f"{st_m['full']['cagr_pct']:+.2f}% CAGR", f"MaxDD {st_m['full']['max_dd_pct']:.1f}% · WR {st_m['win_rate_pct']}%")
            else:
                cm = rec["metrics"]["common_2022_2026"]
                d6.metric("Backtest (90d 22-26)", f"{cm['cagr_pct']:+.2f}% CAGR", f"MaxDD {cm['max_dd_pct']:.1f}% · WR {rec['metrics']['win_rate_pct']}%")

        p1, p2 = st.columns([1.35, 1.0])
        with p1:
            st.plotly_chart(_build_price_chart(rec, stock_horizon), use_container_width=True)
        with p2:
            st.plotly_chart(_build_gjr_chart(rec), use_container_width=True)

        st.markdown(f"**Trade-by-Trade History — {rec['symbol']} ({len(lv['trades_history'])} trades · scaled to ${per_asset_usd:,.0f})**")
        if lv["trades_history"]:
            tr_rows = []
            for tr in lv["trades_history"]:
                tr_rows.append(
                    {
                        "Entry Date": tr["entry_date"],
                        "Exit Date": tr["exit_date"],
                        "Days Held": tr["days_held"],
                        "Entry Price": _fmt_local(tr["entry_px_local"], rec["currency"]),
                        "Exit / Last": _fmt_local(tr["exit_px_local"], rec["currency"]),
                        "Exit Reason": tr["exit_reason"],
                        "Net %": f"{tr['net_ret_pct']:+.2f}%",
                        f"PnL (${per_asset_usd:,.0f})": f"${tr['pnl_500_usd'] * scale:+,.2f}",
                    }
                )
            st.dataframe(pd.DataFrame(tr_rows), use_container_width=True, hide_index=True, height=280)
        else:
            st.caption("No completed or active campaigns yet in walk-forward window.")


if __name__ == "__main__":
    main()
