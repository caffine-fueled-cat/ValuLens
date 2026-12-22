"""
test_clean.py - Unit Tests & Accounting Sanity Checks for clean.py
==================================================================
Tests both:
1. Deterministic toy financials with hand-calculated expectations.
2. Structure and consistency of cached TCS.NS real financial data.
"""

import numpy as np
import pandas as pd
import pytest

from src.clean import clean_financials


@pytest.fixture
def toy_raw_data():
    """Create a hand-constructed set of 3 fiscal years of financials."""
    dates = ["2022-03-31", "2023-03-31", "2024-03-31"]
    cols = [pd.to_datetime(d) for d in dates]

    # Units in raw INR (1 Cr = 1e7)
    # FY22: 100,000 Cr -> 1e12
    # FY23: 110,000 Cr -> 1.1e12 (10% growth)
    # FY24: 121,000 Cr -> 1.21e12 (10% growth)
    income_stmt = pd.DataFrame(
        {
            cols[0]: [1.00e12, 0.25e12, 0.25e12, 0.0625e12, 0.1875e12],
            cols[1]: [1.10e12, 0.275e12, 0.275e12, 0.06875e12, 0.20625e12],
            cols[2]: [1.21e12, 0.3025e12, 0.3025e12, 0.075625e12, 0.226875e12],
        },
        index=[
            "Total Revenue",
            "Operating Income",
            "Pretax Income",
            "Tax Provision",
            "Net Income",
        ],
    )

    balance_sheet = pd.DataFrame(
        {
            cols[0]: [0.80e12, 0.50e12, 0.20e12, 0.25e12, 0.05e12, 0.55e12],
            cols[1]: [0.88e12, 0.55e12, 0.22e12, 0.27e12, 0.05e12, 0.61e12],
            cols[2]: [0.96e12, 0.60e12, 0.24e12, 0.30e12, 0.05e12, 0.66e12],
        },
        index=[
            "Total Assets",
            "Current Assets",
            "Cash Cash Equivalents And Short Term Investments",
            "Current Liabilities",
            "Total Debt",
            "Stockholders Equity",
        ],
    )

    # Cash flows: Capex is negative outflow
    cash_flow = pd.DataFrame(
        {
            cols[0]: [0.03e12, -0.02e12, -0.01e12],
            cols[1]: [0.033e12, -0.022e12, -0.015e12],
            cols[2]: [0.0363e12, -0.0242e12, -0.01e12],
        },
        index=[
            "Depreciation And Amortization",
            "Capital Expenditure",
            "Change In Working Capital",
        ],
    )

    info = {
        "ticker": "TOY.NS",
        "longName": "Toy Corp India Ltd",
        "sharesOutstanding": 1_000_000_000,
        "currentPrice": 1500.0,
        "beta": 0.85,
    }

    return {
        "ticker": "TOY.NS",
        "income_stmt": income_stmt,
        "balance_sheet": balance_sheet,
        "cash_flow": cash_flow,
        "info": info,
    }


def test_clean_toy_financials(toy_raw_data):
    """Verify that clean_financials produces exact hand-calculated figures."""
    cleaned = clean_financials(toy_raw_data)
    summary = cleaned["summary_df"]
    ratios = cleaned["ratios_df"]

    # 1. Check revenue conversion to Crores (1e12 / 1e7 = 100,000 Cr)
    assert summary.loc["FY2022", "Revenue (Cr)"] == pytest.approx(100_000.0)
    assert summary.loc["FY2023", "Revenue (Cr)"] == pytest.approx(110_000.0)
    assert summary.loc["FY2024", "Revenue (Cr)"] == pytest.approx(121_000.0)

    # 2. Check YoY growth rates
    assert ratios.loc["FY2023", "Revenue Growth (%)"] == pytest.approx(10.0, rel=1e-2)
    assert ratios.loc["FY2024", "Revenue Growth (%)"] == pytest.approx(10.0, rel=1e-2)

    # 3. Check EBIT margin: 25,000 / 100,000 = 25.0%
    assert summary.loc["FY2022", "EBIT Margin (%)"] == pytest.approx(25.0, rel=1e-2)
    assert summary.loc["FY2024", "EBIT Margin (%)"] == pytest.approx(25.0, rel=1e-2)

    # 4. Check Effective Tax Rate: 6,250 / 25,000 = 25.0%
    assert summary.loc["FY2022", "Effective Tax Rate (%)"] == pytest.approx(25.0, rel=1e-2)

    # 5. Check Capex conversion (must be positive 2,000 Cr in FY22)
    assert summary.loc["FY2022", "Capex (Cr)"] == pytest.approx(2_000.0)

    # 6. Check Net Debt: Debt (5,000 Cr) - Cash (24,000 Cr) = -19,000 Cr (Net Cash)
    checks = cleaned["accounting_checks"]
    assert checks["net_debt_cr"] == pytest.approx(-19_000.0)
    assert checks["is_net_cash_positive"] is True


def test_tcs_real_cached_data():
    """Verify integrity of real cached TCS.NS financial statements."""
    from src.fetch import fetch_financial_data
    raw = fetch_financial_data("TCS.NS")
    cleaned = clean_financials(raw)

    summary = cleaned["summary_df"]
    assert len(summary) >= 4, "TCS should have at least 4 historical fiscal years"
    assert summary["Revenue (Cr)"].iloc[-1] > 200_000.0, "TCS revenue should exceed 200,000 Cr"
    assert summary["EBIT Margin (%)"].mean() > 20.0, "TCS EBIT margin should average >20%"
    assert cleaned["latest_market"]["current_price_inr"] > 1000.0
    assert cleaned["accounting_checks"]["is_net_cash_positive"] is True, "TCS is a net cash company"


def test_infy_usd_statements_converted_to_inr():
    """Regression #1a: INFY.NS reports statements in USD; clean_financials must convert to INR Crores."""
    from src.fetch import fetch_financial_data
    raw = fetch_financial_data("INFY.NS")
    cleaned = clean_financials(raw, fx_rate=92.0)

    latest_rev = cleaned["summary_df"]["Revenue (Cr)"].iloc[-1]
    assert latest_rev > 100_000.0, f"INFY revenue in INR Crores should exceed 100,000 Cr, got {latest_rev}"
    assert cleaned["accounting_checks"]["stmt_fx_applied"] == pytest.approx(92.0)
    assert 15.0 < cleaned["summary_df"]["EBIT Margin (%)"].iloc[-1] < 25.0


def test_hcltech_ebit_not_distorted_by_non_op_expense():
    """Regression #1b: HCLTECH.NS Operating Income is distorted (31.4%); clean_financials must use EBIT (~18-20%)."""
    from src.fetch import fetch_financial_data
    raw = fetch_financial_data("HCLTECH.NS")
    cleaned = clean_financials(raw, fx_rate=92.0)

    latest_margin = cleaned["summary_df"]["EBIT Margin (%)"].iloc[-1]
    assert 15.0 <= latest_margin <= 22.0, f"HCLTECH EBIT margin should be ~17-21%, got {latest_margin}%"
    assert any("Operating Income" in msg for msg in cleaned["anomalies"])


def test_historical_table_includes_other_income_finance_cost_exceptional_items():
    """Round 2 #11 & #13: Historical table exposes Other Income, Finance Cost, Exceptional Items, and Lease Liabilities."""
    from src.fetch import fetch_financial_data
    raw = fetch_financial_data("TCS.NS")
    cleaned = clean_financials(raw)
    summary = cleaned["summary_df"]
    checks = cleaned["accounting_checks"]

    for col in ["Other Income (Cr)", "Finance Cost (Cr)", "Exceptional Items (Cr)"]:
        assert col in summary.columns

    assert summary.loc["FY2026", "Finance Cost (Cr)"] == pytest.approx(1227.0)
    assert summary.loc["FY2026", "Exceptional Items (Cr)"] == pytest.approx(-4384.0)
    assert checks["interest_expense_cr"] == pytest.approx(1227.0)
    assert checks["lease_liabilities_cr"] == pytest.approx(11283.0)
    assert checks["borrowings_ex_leases_cr"] == pytest.approx(0.0)
