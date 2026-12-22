"""
comps.py - Comparable Company Analysis (Trading Multiples)
==========================================================
Computes min, P25, median, P75, max, and sample count (n) from the selected peer
group and derives implied valuation ranges for the target company.

Uniform Outlier & Plausibility Rules (applied identically across all multiples):
  1. Exclude missing (NaN) or non-finite values.
  2. Exclude non-positive (<= 0) multiples (loss-making earnings, negative EBITDA/EV).
  3. Apply the 1.5 * IQR fence ONLY when n >= 5 positive peers are available; when
     n < 5, skip IQR filtering and log that it was skipped.
  4. Plausibility check: flag (never silently cap) any peer with post-FX
     EV/EBITDA outside 3-60x or EV/Revenue above 15x.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> Tuple[float, float]:
    """Return (lower, upper) 1.5*IQR fences for a numeric series."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    return q1 - multiplier * iqr, q3 + multiplier * iqr


def _remove_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """
    Remove outliers using the Interquartile Range (IQR) fence method.
    Retains values within [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
    """
    if series.empty:
        return series
    lower, upper = _iqr_bounds(series, multiplier=multiplier)
    return series[(series >= lower) & (series <= upper)]


def check_peer_plausibility(peer_df: pd.DataFrame) -> List[str]:
    """
    Flag (without silently capping) any peer whose post-FX multiples fall outside
    institutional plausibility bounds:
      - EV/EBITDA outside [3.0x, 60.0x]
      - EV/Revenue above 15.0x
    """
    warnings: List[str] = []
    for ticker, row in peer_df.iterrows():
        ev_ebitda = row.get("ev_ebitda")
        if ev_ebitda is not None and pd.notnull(ev_ebitda) and np.isfinite(ev_ebitda):
            val = float(ev_ebitda)
            if val < 3.0 or val > 60.0:
                msg = (
                    f"PLAUSIBILITY WARNING: {ticker} post-FX EV/EBITDA = {val:.2f}x "
                    f"is outside 3.0x-60.0x (not capped; verify FX/units or one-off earnings)."
                )
                logger.warning(msg)
                warnings.append(msg)

        ev_rev = row.get("ev_revenue")
        if ev_rev is not None and pd.notnull(ev_rev) and np.isfinite(ev_rev):
            val = float(ev_rev)
            if val > 15.0:
                msg = (
                    f"PLAUSIBILITY WARNING: {ticker} post-FX EV/Revenue = {val:.2f}x "
                    f"exceeds 15.0x (not capped; verify FX/units or revenue scale)."
                )
                logger.warning(msg)
                warnings.append(msg)

    return warnings


def _filter_multiple_uniform(
    peer_df: pd.DataFrame,
    col: str,
    multiple_label: str,
    iqr_multiplier: float = 1.5,
) -> Tuple[pd.Series, List[Dict[str, Any]], List[str], bool, str]:
    """
    Apply the uniform cleaning pipeline (finite -> positive -> 1.5*IQR if n >= 5)
    to one multiple column and return (clean_series, audit_rows, notes, iqr_applied, iqr_note).
    """
    audit_rows: List[Dict[str, Any]] = []
    notes: List[str] = []
    positive_vals: Dict[str, float] = {}

    for ticker, row in peer_df.iterrows():
        comp_name = row.get("company_name", ticker)
        val = row.get(col)
        if val is None or pd.isna(val) or not np.isfinite(val):
            reason = f"{multiple_label}: {ticker} excluded (missing / non-finite)"
            audit_rows.append({
                "multiple": multiple_label, "ticker": ticker, "company_name": comp_name,
                "value": None, "status": "EXCLUDED", "reason": "Missing or non-finite value",
            })
            notes.append(reason)
        elif float(val) <= 0:
            val_f = float(val)
            reason_short = (
                f"Negative P/E ({val_f:.2f}x; net loss)"
                if multiple_label == "P/E"
                else f"Non-positive {multiple_label} ({val_f:.2f}x)"
            )
            audit_rows.append({
                "multiple": multiple_label, "ticker": ticker, "company_name": comp_name,
                "value": round(val_f, 2), "status": "EXCLUDED", "reason": reason_short,
            })
            notes.append(f"{multiple_label}: {ticker} excluded ({reason_short})")
        else:
            positive_vals[ticker] = float(val)

    pos_series = pd.Series(positive_vals, dtype=float)
    if pos_series.empty:
        iqr_note = f"{multiple_label}: 1.5x IQR outlier filter skipped (n=0 positive peers)"
        logger.info(iqr_note)
        return pos_series, audit_rows, notes, False, iqr_note

    if len(pos_series) >= 5:
        lower, upper = _iqr_bounds(pos_series, multiplier=iqr_multiplier)
        clean_series = pos_series[(pos_series >= lower) & (pos_series <= upper)]
        iqr_applied = True
        iqr_note = (
            f"{multiple_label}: 1.5x IQR filter applied (n={len(pos_series)} >= 5; "
            f"fence [{lower:.2f}x, {upper:.2f}x])"
        )
        logger.info(iqr_note)
    else:
        lower, upper = -np.inf, np.inf
        clean_series = pos_series
        iqr_applied = False
        iqr_note = (
            f"{multiple_label}: 1.5x IQR filter skipped (n={len(pos_series)} < 5); "
            f"retaining all {len(pos_series)} positive peers"
        )
        logger.info(iqr_note)
        notes.append(iqr_note)

    for ticker, val_f in pos_series.items():
        comp_name = peer_df.loc[ticker].get("company_name", ticker)
        if ticker in clean_series.index:
            audit_rows.append({
                "multiple": multiple_label, "ticker": ticker, "company_name": comp_name,
                "value": round(val_f, 2), "status": "INCLUDED",
                "reason": (
                    "Included (within 1.5x IQR fence)"
                    if iqr_applied
                    else f"Included (IQR skipped: n={len(pos_series)} < 5)"
                ),
            })
        else:
            fence_dir = f"> upper fence {upper:.2f}x" if val_f > upper else f"< lower fence {lower:.2f}x"
            reason_short = f"IQR outlier ({val_f:.2f}x {fence_dir})"
            audit_rows.append({
                "multiple": multiple_label, "ticker": ticker, "company_name": comp_name,
                "value": round(val_f, 2), "status": "EXCLUDED", "reason": reason_short,
            })
            notes.append(f"{multiple_label}: {ticker} excluded ({reason_short})")

    return clean_series, audit_rows, notes, iqr_applied, iqr_note


def compute_comps_valuation(
    peers_df: pd.DataFrame,
    target_ticker: str,
    cleaned_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Derive implied valuation ranges from peer multiples using uniform rules,
    min/median/max + n reporting, plausibility checks, and per-multiple auditability.
    """
    summary_df = cleaned_data["summary_df"]
    market = cleaned_data["latest_market"]
    checks = cleaned_data["accounting_checks"]

    peer_df = peers_df.drop(index=target_ticker, errors="ignore")

    # Plausibility audit (flag only, never silently cap)
    plausibility_warnings = check_peer_plausibility(peer_df)

    # Record FX conversions applied across all rows in peers_df (target + peers)
    fx_conversions: List[Dict[str, Any]] = []
    if "fx_applied" in peers_df.columns:
        for t_idx, row in peers_df.iterrows():
            fx_val = row.get("fx_applied", 1.0)
            if fx_val is not None and float(fx_val) != 1.0:
                fx_conversions.append({
                    "ticker": t_idx,
                    "company_name": row.get("company_name", t_idx),
                    "financial_currency": row.get("financial_currency", "USD"),
                    "target_currency": row.get("currency", "INR"),
                    "fx_rate": float(fx_val),
                    "fx_note": row.get("fx_note", f"USD -> INR @ {float(fx_val):.2f}"),
                    "statement_currency": row.get("statement_currency", "N/A"),
                })

    multiple_specs = [
        ("P/E", "trailing_pe"),
        ("EV/EBITDA", "ev_ebitda"),
        ("EV/Revenue", "ev_revenue"),
    ]

    clean_series_map: Dict[str, pd.Series] = {}
    multiple_audit_log: List[Dict[str, Any]] = []
    exclusion_notes: List[str] = []
    iqr_notes: List[str] = []
    iqr_meta: Dict[str, Tuple[bool, str]] = {}
    included_peers: Dict[str, Dict[str, float]] = {}

    for mult_label, col in multiple_specs:
        clean_s, audit_rows, notes, iqr_applied, iqr_note = _filter_multiple_uniform(
            peer_df, col, mult_label
        )
        clean_series_map[mult_label] = clean_s
        multiple_audit_log.extend(audit_rows)
        exclusion_notes.extend(notes)
        iqr_notes.append(iqr_note)
        iqr_meta[mult_label] = (iqr_applied, iqr_note)
        included_peers[mult_label] = {t: round(float(v), 2) for t, v in clean_s.items()}

    def _stats(s: pd.Series, mult_label: str) -> Dict[str, Any]:
        iqr_applied, iqr_note = iqr_meta[mult_label]
        if s.empty:
            return {
                "min": np.nan, "p25": np.nan, "median": np.nan, "p75": np.nan, "max": np.nan,
                "count": 0, "peers": [], "iqr_applied": iqr_applied, "iqr_note": iqr_note,
            }
        return {
            "min": round(float(s.min()), 2),
            "p25": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "p75": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
            "count": int(len(s)),
            "peers": list(s.index),
            "iqr_applied": iqr_applied,
            "iqr_note": iqr_note,
        }

    multiples_stats = {
        mult_label: _stats(clean_series_map[mult_label], mult_label)
        for mult_label, _ in multiple_specs
    }

    # ---- Target Company Fundamentals (LTM) ----
    latest = summary_df.iloc[-1]
    revenue_ltm = float(latest["Revenue (Cr)"])
    ebit_ltm = float(latest["EBIT (Cr)"])
    da_ltm = float(latest["D&A (Cr)"])
    ebitda_ltm = ebit_ltm + da_ltm
    net_income_ltm = float(latest["Net Income (Cr)"])
    shares_cr = market.get("shares_outstanding_cr") or 1.0
    current_price = market.get("current_price_inr") or 1.0
    total_debt_cr = checks.get("total_debt_cr") or 0.0
    cash_cr = checks.get("cash_and_investments_cr") or 0.0
    minority_cr = market.get("minority_interest_cr") or 0.0

    eps_ltm = (net_income_ltm / shares_cr) if shares_cr > 0 else 0.0

    target_fundamentals = {
        "revenue_ltm_cr": round(revenue_ltm, 2),
        "ebitda_ltm_cr": round(ebitda_ltm, 2),
        "net_income_ltm_cr": round(net_income_ltm, 2),
        "eps_ltm": round(eps_ltm, 2),
        "shares_outstanding_cr": round(shares_cr, 4),
        "total_debt_cr": round(total_debt_cr, 2),
        "cash_cr": round(cash_cr, 2),
        "minority_interest_cr": round(minority_cr, 2),
        "current_price": round(current_price, 2),
    }

    def _ev_to_price(ev_cr: float) -> float:
        eq_val_cr = ev_cr - total_debt_cr + cash_cr - minority_cr
        return round((eq_val_cr / shares_cr) if shares_cr > 0 else 0.0, 2)

    implied_prices: Dict[str, Dict[str, Any]] = {}

    def _build_implied_entry(stats: Dict[str, Any], price_fn, metric_str: str) -> Dict[str, Any]:
        return {
            "min": price_fn(stats["min"]),
            "p25": price_fn(stats["p25"]),
            "median": price_fn(stats["median"]),
            "p75": price_fn(stats["p75"]),
            "max": price_fn(stats["max"]),
            "count": stats["count"],
            "min_max_range": f"{stats['min']:.1f}x – {stats['max']:.1f}x",
            "multiple_range": f"{stats['min']:.1f}x – {stats['max']:.1f}x (n={stats['count']})",
            "p25_p75_range": f"{stats['p25']:.1f}x – {stats['p75']:.1f}x",
            "metric_applied": metric_str,
            "peers_used": stats["peers"],
            "iqr_applied": stats["iqr_applied"],
            "iqr_note": stats["iqr_note"],
        }

    stats_pe = multiples_stats["P/E"]
    if not np.isnan(stats_pe["median"]):
        implied_prices["P/E"] = _build_implied_entry(
            stats_pe, lambda m: round(m * eps_ltm, 2), f"EPS LTM = INR {eps_ltm:.2f}"
        )

    stats_ev_ebitda = multiples_stats["EV/EBITDA"]
    if not np.isnan(stats_ev_ebitda["median"]):
        implied_prices["EV/EBITDA"] = _build_implied_entry(
            stats_ev_ebitda, lambda m: _ev_to_price(m * ebitda_ltm), f"EBITDA LTM = INR {ebitda_ltm:,.0f} Cr"
        )

    stats_ev_rev = multiples_stats["EV/Revenue"]
    if not np.isnan(stats_ev_rev["median"]):
        implied_prices["EV/Revenue"] = _build_implied_entry(
            stats_ev_rev, lambda m: _ev_to_price(m * revenue_ltm), f"Revenue LTM = INR {revenue_ltm:,.0f} Cr"
        )

    # ---- Peer Multiples Display Table ----
    display_cols = ["company_name", "trailing_pe", "ev_ebitda", "ev_revenue",
                    "mkt_cap_cr", "rev_cagr_3y", "ebit_margin_avg"]
    rename_map = {
        "company_name": "Company",
        "trailing_pe": "P/E (LTM)",
        "ev_ebitda": "EV/EBITDA",
        "ev_revenue": "EV/Revenue",
        "mkt_cap_cr": "Mkt Cap (Cr)",
        "rev_cagr_3y": "Rev CAGR 3Y",
        "ebit_margin_avg": "EBIT Margin",
    }
    if "fx_note" in peer_df.columns:
        display_cols.insert(1, "fx_note")
        rename_map["fx_note"] = "FX Used"
    if "tier" in peer_df.columns:
        display_cols.insert(1, "tier")
        rename_map["tier"] = "Tier"

    multiples_table = peer_df[display_cols].rename(columns=rename_map).copy()
    multiples_table["Rev CAGR 3Y"] = (multiples_table["Rev CAGR 3Y"] * 100).round(1).astype(str) + "%"
    multiples_table["EBIT Margin"] = (multiples_table["EBIT Margin"] * 100).round(1).astype(str) + "%"

    return {
        "multiples_table": multiples_table,
        "multiples_stats": multiples_stats,
        "implied_prices": implied_prices,
        "target_fundamentals": target_fundamentals,
        "exclusion_notes": exclusion_notes,
        "iqr_notes": iqr_notes,
        "plausibility_warnings": plausibility_warnings,
        "fx_conversions": fx_conversions,
        "multiple_audit_log": multiple_audit_log,
        "included_peers": included_peers,
    }


if __name__ == "__main__":
    import yaml
    from src.clean import clean_financials
    from src.fetch import fetch_financial_data
    from src.peers import select_peers

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw = fetch_financial_data("TCS.NS")
    cleaned = clean_financials(raw)

    peers_df, audit = select_peers(
        target_ticker="TCS.NS",
        config=config,
        n_peers=config["comps"].get("max_peers", 7),
    )

    comps_result = compute_comps_valuation(peers_df, "TCS.NS", cleaned)

    print("\n" + "=" * 90)
    print("COMPARABLE COMPANY ANALYSIS (COMPS) — TCS.NS (Primary Peers)")
    print("=" * 90)

    if comps_result["fx_conversions"]:
        print("\n[0] FX CONVERSIONS APPLIED:")
        for fx in comps_result["fx_conversions"]:
            print(f"  - {fx['ticker']} ({fx['company_name']}): {fx['fx_note']} (Statements: {fx['statement_currency']})")

    if comps_result["plausibility_warnings"]:
        print("\n[!] PLAUSIBILITY WARNINGS:")
        for w in comps_result["plausibility_warnings"]:
            print(f"  - {w}")

    print("\n[1] PEER MULTIPLES TABLE:")
    print(comps_result["multiples_table"].to_string())

    print("\n[2] MULTIPLE STATISTICS (Min / Median / Max & n) + IQR STATUS:")
    for mult, stats in comps_result["multiples_stats"].items():
        print(
            f"  {mult}: Min={stats['min']:.2f}x | P25={stats['p25']:.2f}x | "
            f"Median={stats['median']:.2f}x | P75={stats['p75']:.2f}x | Max={stats['max']:.2f}x (n={stats['count']})"
        )
        print(f"    {stats['iqr_note']}")
        print(f"    Feeding values: {comps_result['included_peers'][mult]}")

    print("\n[3] IMPLIED SHARE PRICE RANGES (Min / Median / Max, n):")
    for mult, prices in comps_result["implied_prices"].items():
        print(
            f"  {mult} ({prices['multiple_range']}): "
            f"Min INR {prices['min']:,.0f} | Median INR {prices['median']:,.0f} | Max INR {prices['max']:,.0f}"
        )

    print("\n[4] PER-MULTIPLE AUDIT LOG:")
    for entry in comps_result["multiple_audit_log"]:
        print(f"  [{entry['status']:8s}] {entry['multiple']:10s} | {entry['ticker']:13s} | {entry['value']} | {entry['reason']}")
