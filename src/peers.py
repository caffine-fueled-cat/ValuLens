"""
peers.py - ML-Driven Peer Selection with Explainability & Tiering
===================================================================
Uses scikit-learn NearestNeighbors on normalised financial features to select
comparable peers, supporting Primary (large-cap IT) and Secondary (mid-cap IT)
tiers and FX-normalising all USD-reported Yahoo Finance fields into INR Crores.

Finance Rationale:
In equity research and investment banking, peer selection clusters on:
  1. Market Capitalisation (Revenue Scale Proxy)
  2. 3-Year Revenue CAGR (Growth Profile)
  3. EBIT Margin (Operating Efficiency)
  4. Return on Equity (Capital Efficiency)

Currency & Unit Hygiene:
Yahoo Finance reports `marketCap` in INR for `.NS` tickers, but sets
`financialCurrency = "USD"` for dual/USD-reporting IT companies (`INFY.NS`,
`HCLTECH.NS`). Reading `enterpriseToEbitda` / `enterpriseToRevenue` directly from
`info` divides INR EV by USD EBITDA/Revenue (~1,000x+ error). We convert all
USD-denominated balance sheet / LTM flow items to INR using `USDINR=X` and
compute EV, EV/EBITDA, and EV/Revenue consistently in INR Crores.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.clean import CRORE_DIVISOR, clean_financials
from src.fetch import fetch_financial_data, fetch_fx_rate

logger = logging.getLogger(__name__)


def _safe_get(info: Dict[str, Any], keys: List[str], default=None):
    """Return the first non-None value from a list of key lookups in a dict."""
    for k in keys:
        v = info.get(k)
        if v is not None:
            return v
    return default


def _fetch_peer_profile(
    ticker: str,
    cache_dir: str = "data",
    tier: str = "Primary",
    fx_fallback: float = 92.0,
) -> Optional[Dict[str, Any]]:
    """
    Fetch and extract FX-normalised valuation metrics (INR Crores) for one ticker.
    Returns None on missing statement data so the caller can log & skip cleanly.
    """
    try:
        raw = fetch_financial_data(ticker, cache_dir=cache_dir)
        info = raw.get("info", {})
        mkt_currency = info.get("currency") or "INR"
        fin_currency = info.get("financialCurrency") or mkt_currency

        fx_rate = 1.0
        if fin_currency == "USD" and mkt_currency == "INR":
            fx_rate = fetch_fx_rate(cache_dir=cache_dir, fallback=fx_fallback)

        cleaned = clean_financials(raw, fx_rate=fx_rate)
        summary = cleaned["summary_df"]
        market = cleaned["latest_market"]
        checks = cleaned["accounting_checks"]

        if summary.empty or len(summary) < 2:
            return None

        # ---- Clustering Features ----
        mkt_cap_cr = float(market.get("market_cap_cr") or 0.0)
        if mkt_cap_cr <= 0 and info.get("marketCap"):
            mkt_cap_cr = float(info["marketCap"]) / CRORE_DIVISOR
        if mkt_cap_cr <= 0:
            mkt_cap_cr = 1.0
        log_mkt_cap = float(np.log1p(mkt_cap_cr))

        rev_series = summary["Revenue (Cr)"].dropna()
        if len(rev_series) >= 3:
            rev_cagr = float((rev_series.iloc[-1] / rev_series.iloc[-3]) ** (1 / 2) - 1.0)
        elif len(rev_series) >= 2:
            rev_cagr = float(rev_series.pct_change().dropna().mean())
        else:
            rev_cagr = 0.0

        ebit_margin_avg = float(summary["EBIT Margin (%)"].iloc[-3:].mean()) / 100.0

        latest_ni = float(summary["Net Income (Cr)"].iloc[-1])
        equity_cr = float(checks.get("total_equity_cr") or 1.0)
        roe = float(latest_ni / equity_cr) if equity_cr > 0 else 0.0
        roe = float(np.clip(roe, -0.5, 2.0))

        # ---- FX-Normalised Enterprise Value & Trading Multiples (all in INR Crores) ----
        # `info` balance-sheet/LTM flow fields follow `financialCurrency`
        info_scale = fx_rate / CRORE_DIVISOR

        debt_cr = (
            float(info["totalDebt"]) * info_scale
            if info.get("totalDebt") is not None
            else float(checks.get("total_debt_cr") or 0.0)
        )
        cash_cr = (
            float(info["totalCash"]) * info_scale
            if info.get("totalCash") is not None
            else float(checks.get("cash_and_investments_cr") or 0.0)
        )
        ltm_rev_cr = (
            float(info["totalRevenue"]) * info_scale
            if info.get("totalRevenue") is not None
            else float(summary["Revenue (Cr)"].iloc[-1])
        )
        stmt_ebitda_cr = float(summary["EBIT (Cr)"].iloc[-1] + summary["D&A (Cr)"].iloc[-1])
        ltm_ebitda_cr = (
            float(info["ebitda"]) * info_scale
            if info.get("ebitda") is not None
            else stmt_ebitda_cr
        )
        ltm_ebit_cr = float(summary["EBIT (Cr)"].iloc[-1])

        ev_cr = mkt_cap_cr + debt_cr - cash_cr

        pe_ratio = _safe_get(info, ["trailingPE", "forwardPE"])
        if pe_ratio is None and latest_ni > 0:
            pe_ratio = mkt_cap_cr / latest_ni

        ev_ebitda = (ev_cr / ltm_ebitda_cr) if ltm_ebitda_cr and ltm_ebitda_cr > 0 else None
        ev_revenue = (ev_cr / ltm_rev_cr) if ltm_rev_cr and ltm_rev_cr > 0 else None

        current_price = market.get("current_price_inr") or 1.0
        fx_note = (
            f"{fin_currency} -> {mkt_currency} @ {fx_rate:.2f}"
            if fx_rate != 1.0
            else f"{mkt_currency} (native)"
        )
        if fx_rate != 1.0:
            logger.info(
                f"  [FX] {ticker} ({market.get('company_name', ticker)}): "
                f"financialCurrency={fin_currency} converted to {mkt_currency} @ {fx_rate:.2f} "
                f"(statements: {checks.get('statement_currency', mkt_currency)})"
            )

        return {
            "ticker": ticker,
            "company_name": market.get("company_name", ticker),
            "tier": tier,
            "currency": mkt_currency,
            "financial_currency": fin_currency,
            "fx_applied": round(fx_rate, 2),
            "fx_note": fx_note,
            "statement_currency": checks.get("statement_currency", mkt_currency),
            "mkt_cap_cr": round(mkt_cap_cr, 2),
            "debt_cr": round(debt_cr, 2),
            "cash_cr": round(cash_cr, 2),
            "ev_cr": round(ev_cr, 2),
            "ltm_revenue_cr": round(ltm_rev_cr, 2),
            "ltm_ebitda_cr": round(ltm_ebitda_cr, 2),
            "ltm_ebit_cr": round(ltm_ebit_cr, 2),
            "log_mkt_cap": round(log_mkt_cap, 4),
            "rev_cagr_3y": round(rev_cagr, 4),
            "ebit_margin_avg": round(ebit_margin_avg, 4),
            "roe": round(roe, 4),
            "trailing_pe": round(float(pe_ratio), 2) if pe_ratio is not None else None,
            "ev_ebitda": round(float(ev_ebitda), 2) if ev_ebitda is not None else None,
            "ev_revenue": round(float(ev_revenue), 2) if ev_revenue is not None else None,
            "current_price": current_price,
            "latest_revenue_cr": round(float(summary["Revenue (Cr)"].iloc[-1]), 2),
        }
    except Exception as e:
        logger.warning(f"Failed to build profile for {ticker}: {e}")
        return None


def _resolve_peer_tiers(
    target_ticker: str,
    candidate_tickers: Optional[List[str]],
    config: Dict[str, Any],
    include_secondary: Optional[bool],
) -> Tuple[List[str], List[str], bool]:
    """Resolve primary and secondary peer lists from config or explicit candidates."""
    comps_cfg = config.get("comps", {})
    use_secondary = (
        bool(include_secondary)
        if include_secondary is not None
        else bool(comps_cfg.get("include_secondary_peers", False))
    )

    primary_cfg = list(comps_cfg.get("primary_peers", []))
    secondary_cfg = list(comps_cfg.get("secondary_peers", []))

    if candidate_tickers is not None:
        primary = [t for t in candidate_tickers if t != target_ticker and t not in secondary_cfg]
        secondary = [t for t in candidate_tickers if t != target_ticker and t in secondary_cfg]
        # If caller explicitly passed a flat list with no tier split, treat all passed tickers as active
        if not primary:
            primary = [t for t in candidate_tickers if t != target_ticker]
            secondary = []
        return primary, secondary, use_secondary

    primary = [t for t in primary_cfg if t != target_ticker]
    secondary = [t for t in secondary_cfg if t != target_ticker]
    return primary, secondary, use_secondary


def select_peers(
    target_ticker: str,
    candidate_tickers: Optional[List[str]] = None,
    config: Optional[Dict[str, Any]] = None,
    n_peers: int = 7,
    cache_dir: str = "data",
    include_secondary: Optional[bool] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """
    Select comparable peers for `target_ticker` using tiered peer lists and
    ML nearest-neighbour clustering on 4 normalised financial features.

    By default (`include_secondary=False`), only Primary (large-cap) peers are
    eligible; Secondary (mid-cap) peers are logged in `audit_log` as excluded.
    """
    config = config or {}
    fx_fallback = float(config.get("fx_fallback_usdinr", 92.0))
    primary_list, secondary_list, use_secondary = _resolve_peer_tiers(
        target_ticker, candidate_tickers, config, include_secondary
    )

    logger.info(
        f"Building peer profiles for target: {target_ticker} "
        f"(include_secondary={use_secondary})"
    )

    target_profile = _fetch_peer_profile(
        target_ticker, cache_dir=cache_dir, tier="Target", fx_fallback=fx_fallback
    )
    if not target_profile:
        raise ValueError(f"Could not build profile for target ticker {target_ticker}")

    tier_map = {t: "Primary" for t in primary_list}
    for t in secondary_list:
        tier_map[t] = "Secondary"

    active_candidates = list(primary_list) + (list(secondary_list) if use_secondary else [])

    profiles: Dict[str, Dict[str, Any]] = {target_ticker: target_profile}
    audit_log: List[Dict[str, str]] = []

    for t in active_candidates:
        logger.info(f"  Fetching profile for {t} ({tier_map[t]})...")
        p = _fetch_peer_profile(t, cache_dir=cache_dir, tier=tier_map[t], fx_fallback=fx_fallback)
        if p:
            profiles[t] = p
        else:
            audit_log.append({
                "ticker": t,
                "company_name": t,
                "tier": tier_map[t],
                "status": "EXCLUDED",
                "reason": "Missing or invalid financial statements from Yahoo Finance",
            })

    if not use_secondary:
        for t in secondary_list:
            audit_log.append({
                "ticker": t,
                "company_name": t,
                "tier": "Secondary",
                "status": "EXCLUDED",
                "reason": "Secondary (mid-cap) tier excluded by default; enable toggle to include",
            })

    peer_tickers = [t for t in active_candidates if t in profiles]
    if not peer_tickers:
        raise ValueError("No valid candidate peers found.")

    feature_cols = ["log_mkt_cap", "rev_cagr_3y", "ebit_margin_avg", "roe"]
    target_feat = np.array([[profiles[target_ticker][c] for c in feature_cols]])
    peer_feat = np.array([[profiles[t][c] for c in feature_cols] for t in peer_tickers])

    scaler = StandardScaler()
    scaler.fit(np.vstack([target_feat, peer_feat]))
    target_scaled = scaler.transform(target_feat)
    peer_scaled = scaler.transform(peer_feat)

    k = min(n_peers, len(peer_tickers))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(peer_scaled)
    distances, indices = nn.kneighbors(target_scaled)

    selected_indices = list(indices[0])
    selected_set = set(selected_indices)
    feat_names = ["Market Cap scale", "Revenue CAGR", "EBIT Margin", "Return on Equity"]

    for i, t in enumerate(peer_tickers):
        p = profiles[t]
        mkt_ratio = p["mkt_cap_cr"] / target_profile["mkt_cap_cr"]
        if i in selected_set:
            diffs = np.abs(peer_scaled[i] - target_scaled[0])
            closest_feat = feat_names[int(np.argmin(diffs))]
            dist = round(float(distances[0][selected_indices.index(i)]), 3)
            audit_log.append({
                "ticker": t,
                "company_name": p["company_name"],
                "tier": p["tier"],
                "status": "INCLUDED",
                "reason": (
                    f"{p['tier']} peer | Euclidean distance {dist:.3f} | "
                    f"Closest on '{closest_feat}' | Mkt Cap: INR {p['mkt_cap_cr']:,.0f} Cr ({mkt_ratio:.2f}x target)."
                ),
            })
        else:
            diff_margin = abs(p["ebit_margin_avg"] - target_profile["ebit_margin_avg"])
            reason_parts = []
            if mkt_ratio > 5.0:
                reason_parts.append(f"Market Cap {mkt_ratio:.1f}x target — scale too large")
            elif mkt_ratio < 0.1:
                reason_parts.append(f"Market Cap {mkt_ratio:.2f}x target — scale too small")
            if diff_margin > 0.08:
                reason_parts.append(f"EBIT margin divergence {diff_margin*100:.1f}pp vs target")
            if not reason_parts:
                reason_parts.append("Lower normalised similarity than top-K selected peers")
            audit_log.append({
                "ticker": t,
                "company_name": p["company_name"],
                "tier": p["tier"],
                "status": "EXCLUDED",
                "reason": "; ".join(reason_parts),
            })

    selected_tickers = [peer_tickers[i] for i in selected_indices]
    peers_df = pd.DataFrame([profiles[t] for t in selected_tickers]).set_index("ticker")
    target_df = pd.DataFrame([target_profile]).set_index("ticker")
    peers_df = pd.concat([target_df, peers_df])

    return peers_df, audit_log


if __name__ == "__main__":
    import yaml

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    peers_df, audit = select_peers(
        target_ticker=config["ticker"],
        config=config,
        n_peers=config["comps"].get("max_peers", 7),
    )

    print("\n" + "=" * 90)
    print("PEER SELECTION AUDIT LOG (Default: Primary Tier Only)")
    print("=" * 90)
    for entry in audit:
        marker = "[IN]" if entry["status"] == "INCLUDED" else "[--]"
        print(f"{marker} {entry['ticker']:14s} | {entry.get('tier',''):9s} | {entry['company_name'][:28]:28s} | {entry['reason']}")

    converted = peers_df[peers_df["fx_applied"] != 1.0]
    if not converted.empty:
        print("\n[FX CONVERSIONS APPLIED]")
        for t_idx, row in converted.iterrows():
            print(f"  - {t_idx:14s} ({row['company_name']}): {row['fx_note']} | Statements: {row.get('statement_currency', 'N/A')}")

    print("\n" + "=" * 90)
    print("SELECTED PEER GROUP PROFILES (All INR Crores)")
    print("=" * 90)
    cols = [
        "company_name", "tier", "financial_currency", "fx_applied", "mkt_cap_cr",
        "ev_cr", "ltm_revenue_cr", "ltm_ebitda_cr", "ebit_margin_avg",
        "trailing_pe", "ev_ebitda", "ev_revenue",
    ]
    print(peers_df[[c for c in cols if c in peers_df.columns]].to_string())
