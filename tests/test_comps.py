"""
test_comps.py - Unit Tests for Comps Engine
============================================
Tests: IQR outlier filtering, harmonic mean alternative, negative-PE exclusion,
and structural sanity of implied price calculations.
"""

import numpy as np
import pandas as pd
import pytest

from src.comps import _remove_outliers_iqr, compute_comps_valuation


def test_iqr_removes_outliers():
    """IQR filter should eliminate values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    s = pd.Series([10.0, 12.0, 14.0, 13.0, 11.0, 150.0])  # 150 is a clear outlier
    filtered = _remove_outliers_iqr(s)
    assert 150.0 not in filtered.values
    assert len(filtered) == 5


def test_iqr_keeps_normal_distribution():
    """IQR filter should not drop values from a tight distribution."""
    s = pd.Series([15.0, 16.0, 17.0, 18.0, 19.0, 20.0])
    filtered = _remove_outliers_iqr(s)
    assert len(filtered) == len(s)


def test_comps_negative_pe_excluded():
    """Negative P/E ratios from loss-making peers must be excluded."""
    # Inject a peer with negative PE
    peers_data = {
        "ticker": ["TARGET.NS", "PEER1.NS", "PEER2.NS", "PEER3.NS"],
        "company_name": ["Target Corp", "Peer 1", "Peer 2", "Peer 3 (Loss)"],
        "trailing_pe": [None, 20.0, 25.0, -15.0],  # -15 is a loss-making peer
        "ev_ebitda": [None, 14.0, 16.0, 12.0],
        "ev_revenue": [None, 3.0, 3.5, 2.5],
        "mkt_cap_cr": [100000.0, 80000.0, 60000.0, 20000.0],
        "rev_cagr_3y": [0.06, 0.05, 0.07, 0.04],
        "ebit_margin_avg": [0.24, 0.22, 0.20, 0.18],
        "log_mkt_cap": [11.5, 11.3, 11.0, 9.9],
        "roe": [0.45, 0.30, 0.35, 0.20],
        "current_price": [1500.0, 1200.0, 900.0, 300.0],
        "latest_revenue_cr": [50000.0, 40000.0, 30000.0, 10000.0],
    }
    peers_df = pd.DataFrame(peers_data).set_index("ticker")

    cleaned = {
        "summary_df": pd.DataFrame({
            "Revenue (Cr)": [45000.0, 48000.0, 50000.0],
            "EBIT (Cr)": [10800.0, 11520.0, 12500.0],
            "EBIT Margin (%)": [24.0, 24.0, 25.0],
            "D&A (Cr)": [900.0, 960.0, 1000.0],
            "Capex (Cr)": [675.0, 720.0, 750.0],
            "Delta NWC (Cr)": [450.0, 480.0, 500.0],
            "Net Income (Cr)": [8100.0, 8640.0, 9375.0],
            "Pretax Income (Cr)": [10800.0, 11520.0, 12500.0],
            "Tax Provision (Cr)": [2700.0, 2880.0, 3125.0],
        }, index=["FY2022", "FY2023", "FY2024"]),
        "latest_market": {
            "current_price_inr": 1500.0,
            "shares_outstanding_cr": 100.0,
            "market_cap_cr": 150000.0,
            "minority_interest_cr": 500.0,
        },
        "accounting_checks": {
            "total_debt_cr": 5000.0,
            "cash_and_investments_cr": 15000.0,
        },
    }

    result = compute_comps_valuation(peers_df, "TARGET.NS", cleaned)

    # Negative PE peer should be called out in exclusion notes
    exclusion_text = " ".join(result["exclusion_notes"])
    assert "Negative P/E" in exclusion_text or "PEER3.NS" in exclusion_text

    # P/E stats should be computed from only positive PE peers
    pe_stats = result["multiples_stats"]["P/E"]
    assert pe_stats["median"] > 0
    assert pe_stats["count"] == 2  # only PEER1 and PEER2


def test_comps_implied_prices_positive():
    """All implied share prices must be positive for a net-cash company with valid peers."""
    peers_data = {
        "ticker": ["TARGET.NS", "PEER1.NS", "PEER2.NS", "PEER3.NS"],
        "company_name": ["Target", "Peer 1", "Peer 2", "Peer 3"],
        "trailing_pe": [None, 22.0, 28.0, 25.0],
        "ev_ebitda": [None, 18.0, 20.0, 22.0],
        "ev_revenue": [None, 3.5, 4.0, 3.8],
        "mkt_cap_cr": [100000.0, 80000.0, 60000.0, 50000.0],
        "rev_cagr_3y": [0.07, 0.06, 0.08, 0.07],
        "ebit_margin_avg": [0.25, 0.22, 0.23, 0.24],
        "log_mkt_cap": [11.5, 11.3, 11.0, 10.8],
        "roe": [0.45, 0.30, 0.35, 0.40],
        "current_price": [1500.0, 1200.0, 900.0, 800.0],
        "latest_revenue_cr": [50000.0, 40000.0, 30000.0, 25000.0],
    }
    peers_df = pd.DataFrame(peers_data).set_index("ticker")

    cleaned = {
        "summary_df": pd.DataFrame({
            "Revenue (Cr)": [45000.0, 48000.0, 50000.0],
            "EBIT (Cr)": [11250.0, 12000.0, 12500.0],
            "EBIT Margin (%)": [25.0, 25.0, 25.0],
            "D&A (Cr)": [900.0, 960.0, 1000.0],
            "Capex (Cr)": [675.0, 720.0, 750.0],
            "Delta NWC (Cr)": [450.0, 480.0, 500.0],
            "Net Income (Cr)": [8440.0, 9000.0, 9375.0],
            "Pretax Income (Cr)": [11250.0, 12000.0, 12500.0],
            "Tax Provision (Cr)": [2812.5, 3000.0, 3125.0],
        }, index=["FY2022", "FY2023", "FY2024"]),
        "latest_market": {
            "current_price_inr": 1500.0,
            "shares_outstanding_cr": 100.0,
            "market_cap_cr": 150000.0,
            "minority_interest_cr": 0.0,
        },
        "accounting_checks": {
            "total_debt_cr": 3000.0,
            "cash_and_investments_cr": 20000.0,
        },
    }

    result = compute_comps_valuation(peers_df, "TARGET.NS", cleaned)
    for mult, prices in result["implied_prices"].items():
        assert prices["p25"] > 0, f"{mult} P25 should be positive"
        assert prices["median"] > 0, f"{mult} median should be positive"
        assert prices["p75"] >= prices["median"], f"{mult} P75 should be >= median"


def test_fx_normalized_peer_multiples_realistic():
    """Regression #1c: INFY.NS and HCLTECH.NS must have realistic FX-normalized EV/EBITDA and EV/Revenue."""
    import yaml
    from src.peers import select_peers

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    peers_df, _ = select_peers("TCS.NS", config=config, include_secondary=False)
    for ticker in ["INFY.NS", "HCLTECH.NS"]:
        assert ticker in peers_df.index
        ev_ebitda = peers_df.loc[ticker, "ev_ebitda"]
        ev_rev = peers_df.loc[ticker, "ev_revenue"]
        assert 5.0 < ev_ebitda < 40.0, f"{ticker} EV/EBITDA should be realistic, got {ev_ebitda}"
        assert 1.0 < ev_rev < 10.0, f"{ticker} EV/Revenue should be realistic, got {ev_rev}"


def test_comps_per_multiple_audit_log_and_reconciliation():
    """Regression #2 & #5: Audit log must record every exclusion per multiple using uniform rules."""
    peers_df = pd.DataFrame({
        "ticker": ["TARGET.NS", "P1.NS", "P2.NS", "P3.NS", "P4.NS", "P5.NS", "P6.NS"],
        "company_name": ["Target", "P1", "P2", "P3", "P4 (Neg)", "P5 (Outlier)", "P6"],
        "tier": ["Target", "Primary", "Primary", "Primary", "Primary", "Primary", "Primary"],
        "trailing_pe": [None, 15.0, 18.0, 20.0, -10.0, 120.0, 17.0],
        "ev_ebitda": [None, 10.0, 12.0, 14.0, -5.0, 100.0, 11.0],
        "ev_revenue": [None, 2.0, 2.5, 3.0, 2.8, 30.0, 2.4],
        "mkt_cap_cr": [100000.0] * 7,
        "rev_cagr_3y": [0.06] * 7,
        "ebit_margin_avg": [0.22] * 7,
    }).set_index("ticker")

    cleaned = {
        "summary_df": pd.DataFrame({
            "Revenue (Cr)": [50000.0], "EBIT (Cr)": [12000.0], "EBIT Margin (%)": [24.0],
            "D&A (Cr)": [1000.0], "Net Income (Cr)": [9000.0],
        }, index=["FY2026"]),
        "latest_market": {"current_price_inr": 1500.0, "shares_outstanding_cr": 100.0, "minority_interest_cr": 0.0},
        "accounting_checks": {"total_debt_cr": 2000.0, "cash_and_investments_cr": 10000.0},
    }

    res = compute_comps_valuation(peers_df, "TARGET.NS", cleaned)
    audit = res["multiple_audit_log"]

    # Every multiple must audit every peer (6 peers x 3 multiples = 18 rows)
    assert len(audit) == 18

    # P4.NS negative P/E and negative EV/EBITDA must both be logged as EXCLUDED
    p4_pe = [r for r in audit if r["multiple"] == "P/E" and r["ticker"] == "P4.NS"][0]
    p4_ev = [r for r in audit if r["multiple"] == "EV/EBITDA" and r["ticker"] == "P4.NS"][0]
    assert p4_pe["status"] == "EXCLUDED"
    assert p4_ev["status"] == "EXCLUDED"

    # P5.NS IQR outliers must be logged as EXCLUDED in ALL THREE multiples (uniform rule)
    for m in ["P/E", "EV/EBITDA", "EV/Revenue"]:
        p5_row = [r for r in audit if r["multiple"] == m and r["ticker"] == "P5.NS"][0]
        assert p5_row["status"] == "EXCLUDED", f"Expected P5.NS excluded as IQR outlier in {m}"
        # Feeding peers must reconcile exactly with multiples_stats
        feeding_vals = pd.Series(list(res["included_peers"][m].values()))
        assert res["multiples_stats"][m]["median"] == pytest.approx(float(feeding_vals.median()), abs=0.02)


def test_peer_tiering_primary_vs_secondary():
    """Regression #5: Primary tier excludes mid-caps by default; toggle includes secondary tier."""
    import yaml
    from src.peers import select_peers

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    primary_df, audit_primary = select_peers("TCS.NS", config=config, include_secondary=False)
    for sec in config["comps"]["secondary_peers"]:
        assert sec not in primary_df.index
        assert any(a["ticker"] == sec and a["status"] == "EXCLUDED" for a in audit_primary)

    with_sec_df, _ = select_peers("TCS.NS", config=config, include_secondary=True)
    assert any(sec in with_sec_df.index for sec in config["comps"]["secondary_peers"])


def test_primary_peers_min_median_max_and_iqr_skipped_when_n_lt_5():
    """Follow-up #2: With 4 primary peers, skip 1.5x IQR (log why), and expose min/median/max and n."""
    import yaml
    from src.clean import clean_financials
    from src.fetch import fetch_financial_data
    from src.peers import select_peers

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    cleaned = clean_financials(fetch_financial_data("TCS.NS"))
    peers_df, _ = select_peers("TCS.NS", config=config, include_secondary=False)
    res = compute_comps_valuation(peers_df, "TCS.NS", cleaned)

    for mult in ["P/E", "EV/EBITDA", "EV/Revenue"]:
        stats = res["multiples_stats"][mult]
        prices = res["implied_prices"][mult]
        assert stats["count"] == 4
        assert stats["iqr_applied"] is False
        assert "skipped" in stats["iqr_note"].lower()
        assert "n=4" in prices["multiple_range"]
        assert prices["min"] <= prices["median"] <= prices["max"]
        assert prices["count"] == 4
    assert any("skipped" in note.lower() for note in res["exclusion_notes"])

    # With secondary peers included (n >= 5), IQR must be applied
    peers_all, _ = select_peers("TCS.NS", config=config, include_secondary=True)
    res_all = compute_comps_valuation(peers_all, "TCS.NS", cleaned)
    assert res_all["multiples_stats"]["EV/EBITDA"]["iqr_applied"] is True


def test_plausibility_check_flags_without_capping():
    """Follow-up #3: Flag EV/EBITDA outside 3-60x or EV/Revenue > 15x post-FX; never silently cap."""
    peers_df = pd.DataFrame({
        "ticker": ["TARGET.NS", "LOW_EV.NS", "HIGH_EV.NS", "OK1.NS", "OK2.NS"],
        "company_name": ["Target", "Low EV", "High EV", "OK 1", "OK 2"],
        "tier": ["Target", "Primary", "Primary", "Primary", "Primary"],
        "trailing_pe": [None, 12.0, 45.0, 18.0, 22.0],
        "ev_ebitda": [None, 2.1, 75.0, 12.0, 15.0],
        "ev_revenue": [None, 1.2, 22.5, 2.5, 3.0],
        "mkt_cap_cr": [100000.0] * 5,
        "rev_cagr_3y": [0.06] * 5,
        "ebit_margin_avg": [0.22] * 5,
    }).set_index("ticker")

    cleaned = {
        "summary_df": pd.DataFrame({
            "Revenue (Cr)": [50000.0], "EBIT (Cr)": [12000.0], "EBIT Margin (%)": [24.0],
            "D&A (Cr)": [1000.0], "Net Income (Cr)": [9000.0],
        }, index=["FY2026"]),
        "latest_market": {"current_price_inr": 1500.0, "shares_outstanding_cr": 100.0, "minority_interest_cr": 0.0},
        "accounting_checks": {"total_debt_cr": 2000.0, "cash_and_investments_cr": 10000.0},
    }

    res = compute_comps_valuation(peers_df, "TARGET.NS", cleaned)
    warnings_text = " ".join(res["plausibility_warnings"])

    assert "LOW_EV.NS" in warnings_text and "EV/EBITDA" in warnings_text
    assert "HIGH_EV.NS" in warnings_text and "EV/Revenue" in warnings_text
    assert len(res["plausibility_warnings"]) == 3  # LOW_EV EV/EBITDA, HIGH_EV EV/EBITDA, HIGH_EV EV/Revenue

    # Ensure values were NEVER silently capped in the table or audit
    assert res["multiples_table"].loc["LOW_EV.NS", "EV/EBITDA"] == pytest.approx(2.1)
    assert res["multiples_table"].loc["HIGH_EV.NS", "EV/EBITDA"] == pytest.approx(75.0)
    assert res["multiples_table"].loc["HIGH_EV.NS", "EV/Revenue"] == pytest.approx(22.5)
