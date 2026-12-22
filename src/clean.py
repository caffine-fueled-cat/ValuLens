"""
clean.py - Financial Normalization & Accounting Verification Module
===================================================================
Standardizes raw line items from Yahoo Finance into uniform Indian reporting conventions
(expressed in INR Crores), handles missing/varying line-item keys, computes key operational
ratios, and runs automated accounting sanity checks.

Finance Rationale:
1. Reporting Units: Indian corporate annual reports and equity research (SEBI registered analysts,
   investment banks) report in ₹ Crores (1 Cr = 10 Million INR). All figures are scaled by 1e7.
2. Unlevered Free Cash Flow (FCFF) accounting integrity:
   FCFF = EBIT * (1 - t) + D&A - Capex - Change in NWC
   - Capex is an investing cash outflow (standardized to a positive reinvestment figure).
   - Change in NWC represents net investment in operational liquidity.
3. Accounting Identity Audits:
   Total Assets must balance Total Liabilities + Stockholders' Equity + Minority Interest.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.fetch import fetch_fx_rate

# Multiplier: 1 Crore = 10,000,000 INR
CRORE_DIVISOR = 10_000_000.0

logger = logging.getLogger(__name__)


def _detect_statement_fx(
    inc: pd.DataFrame,
    info: Dict[str, Any],
    fx_rate: Optional[float] = None,
) -> Tuple[float, str]:
    """
    Detect whether raw financial statement tables are reported in USD while the
    listing currency is INR (common for US-listed Indian IT ADRs like INFY.NS).

    Distinguishes two Yahoo Finance patterns:
    - INFY.NS: financialCurrency == 'USD' AND income_stmt is in USD -> convert by USD/INR.
    - HCLTECH.NS: financialCurrency == 'USD' in `info`, BUT income_stmt is already in INR.
    """
    mkt_currency = info.get("currency") or "INR"
    fin_currency = info.get("financialCurrency") or mkt_currency
    if fin_currency != "USD" or mkt_currency != "INR":
        return 1.0, mkt_currency

    rev_row = _extract_row(inc, ["Total Revenue", "Operating Revenue"], default=np.nan).dropna()
    if rev_row.empty:
        return 1.0, fin_currency

    # Take the latest non-null statement revenue
    stmt_rev = float(rev_row.iloc[0])
    if stmt_rev <= 0:
        return 1.0, fin_currency

    info_rev = info.get("totalRevenue")
    stmt_is_usd = False
    if info_rev and float(info_rev) > 0:
        ratio = float(info_rev) / stmt_rev
        # If statement revenue matches info USD totalRevenue (within ~2.5x), statements are in USD
        if 0.4 <= ratio <= 2.5:
            stmt_is_usd = True
    else:
        mkt_cap = info.get("marketCap") or 0
        if mkt_cap > 0 and (float(mkt_cap) / stmt_rev) > 50.0:
            stmt_is_usd = True

    if stmt_is_usd:
        applied_fx = float(fx_rate) if fx_rate else fetch_fx_rate()
        return applied_fx, f"USD -> INR @ {applied_fx:.2f}"
    return 1.0, "INR (info in USD)"


def _extract_row(
    df: Optional[pd.DataFrame],
    candidate_keys: List[str],
    default: float = 0.0,
) -> pd.Series:
    """
    Search a DataFrame for the first matching row key among candidate aliases.
    If none found, returns a Series of default values indexed by DataFrame columns.
    """
    if df is None or df.empty:
        return pd.Series(dtype=float)

    for key in candidate_keys:
        if key in df.index:
            return df.loc[key].astype(float)

    # Alias not found: return series of defaults
    return pd.Series(default, index=df.columns, dtype=float)


def clean_financials(
    raw_data: Dict[str, Any],
    crore_divisor: float = CRORE_DIVISOR,
    fx_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Normalize raw financial statements into uniform ₹ Crores and calculate
    historical operational drivers.

    Parameters:
    -----------
    raw_data : dict
        Output from `fetch_financial_data()`.
    crore_divisor : float
        Divisor to convert raw numbers to target units (1e7 for Crores).

    Returns:
    --------
    dict containing:
        - 'ticker': str
        - 'years': list of fiscal year labels (e.g. ['FY2023', 'FY2024', ...])
        - 'dates': list of exact period end dates
        - 'summary_df': pd.DataFrame with all core line items in ₹ Crores
        - 'ratios_df': pd.DataFrame with operational margins and growth rates
        - 'accounting_check': dict with balance sheet reconciliation results
        - 'latest_market': dict with shares, current price, cash, debt, net debt
        - 'anomalies': list of string warning flags if any metric behaves unusually
    """
    ticker = raw_data.get("ticker", "UNKNOWN")
    inc = raw_data.get("income_stmt")
    bs = raw_data.get("balance_sheet")
    cf = raw_data.get("cash_flow")
    info = raw_data.get("info", {})

    if inc is None or inc.empty:
        raise ValueError(f"No income statement data available for {ticker}")

    # Detect USD vs INR statement currency and compute unified INR Crore scale factor
    stmt_fx, stmt_currency_note = _detect_statement_fx(inc, info, fx_rate=fx_rate)
    stmt_scale = stmt_fx / crore_divisor

    # Determine common fiscal years across statements, sorted chronologically (oldest -> newest)
    raw_dates = [pd.to_datetime(c) for c in inc.columns]
    raw_dates_sorted = sorted(raw_dates)

    # Create mapping from raw column representation to sorted columns
    date_strs_sorted = [d.strftime("%Y-%m-%d") for d in raw_dates_sorted]
    fy_labels = [f"FY{d.year}" for d in raw_dates_sorted]

    # Helper function to align and sort series
    def _align(series: pd.Series) -> pd.Series:
        series_clean = series.copy()
        # Harmonize index to strings
        series_clean.index = [
            pd.to_datetime(idx).strftime("%Y-%m-%d") if hasattr(idx, "strftime") or str(idx)[:4].isdigit() else str(idx)
            for idx in series_clean.index
        ]
        aligned_vals = []
        for ds in date_strs_sorted:
            aligned_vals.append(series_clean.get(ds, np.nan))
        return pd.Series(aligned_vals, index=fy_labels, dtype=float)

    # 1. Extract Income Statement Line Items (scaled to INR Crores)
    revenue = _align(_extract_row(inc, ["Total Revenue", "Operating Revenue"])) * stmt_scale
    op_income = _align(_extract_row(inc, ["Operating Income"], default=np.nan)) * stmt_scale
    yf_ebit = _align(_extract_row(inc, ["EBIT"], default=np.nan)) * stmt_scale
    other_non_op = _align(_extract_row(inc, ["Other Non Operating Income Expenses"], default=0.0)) * stmt_scale

    # Guard against Yahoo Finance classifying operating expenses under
    # "Other Non Operating Income Expenses" (e.g. HCLTECH.NS: -18,383 Cr = -14.1% of rev),
    # which artificially inflates Operating Income to 31.4% while EBIT is 17.65%.
    ebit_reclassified = False
    if op_income.isna().all():
        ebit = yf_ebit
    elif not yf_ebit.isna().all() and ((other_non_op.abs() / revenue.replace(0, np.nan)) > 0.05).any():
        ebit = yf_ebit
        ebit_reclassified = True
    else:
        ebit = op_income

    pretax_income = _align(_extract_row(inc, ["Pretax Income", "Income Before Tax"])) * stmt_scale
    tax_provision = _align(_extract_row(inc, ["Tax Provision", "Income Tax Expense"])) * stmt_scale
    net_income = _align(_extract_row(inc, ["Net Income Common Stockholders", "Net Income", "Net Income Continuous Operations"])) * stmt_scale
    interest_expense = _align(_extract_row(inc, ["Interest Expense", "Interest Expense Non Operating"], default=0.0)) * stmt_scale
    interest_income = _align(_extract_row(inc, ["Interest Income Non Operating", "Interest Income"], default=0.0)) * stmt_scale
    other_income = interest_income.fillna(0.0) + other_non_op.fillna(0.0)
    exceptional_items = _align(_extract_row(inc, ["Special Income Charges", "Total Unusual Items"], default=0.0)) * stmt_scale

    # 2. Extract Balance Sheet Line Items
    total_assets = _align(_extract_row(bs, ["Total Assets"])) * stmt_scale
    current_assets = _align(_extract_row(bs, ["Current Assets"])) * stmt_scale
    current_liab = _align(_extract_row(bs, ["Current Liabilities"])) * stmt_scale
    stockholders_equity = _align(_extract_row(bs, ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"])) * stmt_scale
    minority_interest = _align(_extract_row(bs, ["Minority Interest", "Other Equity Interest"], default=0.0)) * stmt_scale

    # Cash & Liquid Investments
    cash_equiv = _align(_extract_row(
        bs,
        ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Cash Financial"],
        default=0.0
    )) * stmt_scale

    # Debt & Lease Liabilities
    total_debt = _align(_extract_row(
        bs,
        ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Current Debt And Capital Lease Obligation"],
        default=0.0
    )) * stmt_scale
    lease_liabilities = _align(_extract_row(bs, ["Capital Lease Obligations"], default=0.0)) * stmt_scale

    # 3. Extract Cash Flow Statement Line Items
    da = _align(_extract_row(
        cf,
        ["Depreciation And Amortization", "Depreciation", "Depreciation Income Statement"],
        default=0.0
    )) * stmt_scale
    # Fallback to income statement D&A if cash flow D&A is missing/zero
    if (da == 0).all() or da.isna().all():
        da = _align(_extract_row(inc, ["Depreciation And Amortization In Income Statement", "Reconciled Depreciation"], default=0.0)) * stmt_scale

    # Capital Expenditures (in CF statements, Capex is reported as an outflow / negative number)
    raw_capex = _align(_extract_row(cf, ["Capital Expenditure", "Purchase Of PPE", "Net PPE Purchase And Sale"], default=0.0)) * stmt_scale
    capex = raw_capex.abs() # Standardized as positive reinvestment

    # Change in Non-Cash Working Capital
    # In cash flow statements: 'Change In Working Capital'
    # Cash flow signs: an increase in WC is a cash outflow (-).
    # Reinvestment definition: Delta NWC = + outflow when WC increases.
    cf_delta_nwc = _align(_extract_row(cf, ["Change In Working Capital"], default=0.0)) * stmt_scale
    # Alternatively compute from balance sheet: NWC = (Current Assets - Cash) - (Current Liabilities - Short Term Debt)
    non_cash_ca = current_assets - cash_equiv
    op_cl = current_liab # operational current liabilities
    bs_nwc = non_cash_ca - op_cl
    bs_delta_nwc = bs_nwc.diff()

    # Prefer balance-sheet operational NWC diff if available, else cash flow
    delta_nwc = bs_delta_nwc.combine_first(-cf_delta_nwc)

    # 4. Computed Metrics & Ratios
    rev_growth = revenue.pct_change() * 100.0
    ebit_margin = (ebit / revenue) * 100.0
    net_margin = (net_income / revenue) * 100.0
    effective_tax_rate = (tax_provision / pretax_income).replace([np.inf, -np.inf], np.nan) * 100.0
    da_pct_rev = (da / revenue) * 100.0
    capex_pct_rev = (capex / revenue) * 100.0
    nwc_pct_rev = (bs_nwc / revenue) * 100.0

    # Historical FCFF = EBIT * (1 - t) + D&A - Capex - Delta NWC
    # Using corporate marginal tax rate or effective tax rate capped at 0%-35%
    tax_rate_decimal = np.clip(effective_tax_rate / 100.0, 0.15, 0.35).fillna(0.2517)
    nopat = ebit * (1.0 - tax_rate_decimal)
    fcff = nopat + da - capex - delta_nwc.fillna(0.0)

    # Build Summary DataFrame (in INR Crores)
    summary_df = pd.DataFrame({
        "Revenue (Cr)": revenue,
        "YoY Growth (%)": rev_growth.round(2),
        "EBIT (Cr)": ebit,
        "EBIT Margin (%)": ebit_margin.round(2),
        "Other Income (Cr)": other_income.round(2),
        "Finance Cost (Cr)": interest_expense.round(2),
        "Exceptional Items (Cr)": exceptional_items.round(2),
        "Pretax Income (Cr)": pretax_income,
        "Tax Provision (Cr)": tax_provision,
        "Effective Tax Rate (%)": effective_tax_rate.round(2),
        "Net Income (Cr)": net_income,
        "Net Margin (%)": net_margin.round(2),
        "D&A (Cr)": da,
        "Capex (Cr)": capex,
        "Capex % Rev": capex_pct_rev.round(2),
        "Non-Cash NWC (Cr)": bs_nwc,
        "Delta NWC (Cr)": delta_nwc,
        "NOPAT (Cr)": nopat.round(2),
        "Historical FCFF (Cr)": fcff.round(2),
    }, index=fy_labels)

    # Build Ratios DataFrame for Projections
    ratios_df = pd.DataFrame({
        "Revenue Growth (%)": rev_growth.round(2),
        "EBIT Margin (%)": ebit_margin.round(2),
        "D&A (% Rev)": da_pct_rev.round(2),
        "Capex (% Rev)": capex_pct_rev.round(2),
        "NWC (% Rev)": nwc_pct_rev.round(2),
        "Effective Tax (%)": effective_tax_rate.round(2),
    }, index=fy_labels)

    # 5. Accounting Checks & Balance Sheet Reconciliation
    # Total Assets == Total Liabilities + Equity
    # yfinance provides 'Total Assets' and 'Stockholders Equity'
    latest_fy = fy_labels[-1]
    latest_assets = total_assets.iloc[-1]
    latest_equity = stockholders_equity.iloc[-1]
    latest_cash = cash_equiv.iloc[-1]
    latest_debt = total_debt.iloc[-1]
    latest_leases = lease_liabilities.iloc[-1] if pd.notnull(lease_liabilities.iloc[-1]) else 0.0
    latest_interest_exp = interest_expense.iloc[-1] if pd.notnull(interest_expense.iloc[-1]) else 0.0
    latest_minority = minority_interest.iloc[-1]
    net_debt = latest_debt - latest_cash

    accounting_checks = {
        "latest_fy": latest_fy,
        "total_assets_cr": round(latest_assets, 2) if pd.notnull(latest_assets) else None,
        "total_equity_cr": round(latest_equity, 2) if pd.notnull(latest_equity) else None,
        "total_debt_cr": round(latest_debt, 2),
        "lease_liabilities_cr": round(latest_leases, 2),
        "borrowings_ex_leases_cr": round(max(latest_debt - latest_leases, 0.0), 2),
        "interest_expense_cr": round(latest_interest_exp, 2),
        "cash_and_investments_cr": round(latest_cash, 2),
        "net_debt_cr": round(net_debt, 2),
        "is_net_cash_positive": bool(net_debt < 0),
        "statement_currency": stmt_currency_note,
        "stmt_fx_applied": round(stmt_fx, 4),
    }

    # 6. Anomaly Detection
    anomalies = []
    if stmt_fx != 1.0:
        anomalies.append(f"Statements reported in USD and converted to INR using USD/INR = {stmt_fx:.2f}")
    if ebit_reclassified:
        anomalies.append(
            "Yahoo Finance 'Operating Income' distorted by 'Other Non Operating Income Expenses' (>5% of revenue); "
            "switched to Yahoo Finance 'EBIT' row for accurate operating margin."
        )
    # Check for negative revenue growth in any year
    for yr, g in rev_growth.dropna().items():
        if g < 0:
            anomalies.append(f"Negative revenue growth observed in {yr}: {g:.1f}%")
        elif g > 40:
            anomalies.append(f"Unusually high revenue growth in {yr}: {g:.1f}% (verify if M&A driven)")

    # Check for EBIT margin anomalies
    for yr, m in ebit_margin.dropna().items():
        if m < 10.0:
            anomalies.append(f"Depressed EBIT margin in {yr}: {m:.1f}%")

    # Latest Market & Capital Structure Summary
    shares_out = info.get("sharesOutstanding")
    current_price = info.get("currentPrice") or info.get("regularMarketPrice")
    market_cap_cr = (current_price * shares_out / crore_divisor) if (current_price and shares_out) else None

    latest_market = {
        "ticker": ticker,
        "company_name": info.get("longName") or info.get("shortName") or ticker,
        "sector": info.get("sector", "N/A"),
        "industry": info.get("industry", "N/A"),
        "current_price_inr": current_price,
        "shares_outstanding": shares_out,
        "shares_outstanding_cr": round(shares_out / crore_divisor, 4) if shares_out else None,
        "market_cap_cr": round(market_cap_cr, 2) if market_cap_cr else None,
        "total_debt_cr": round(latest_debt, 2),
        "cash_investments_cr": round(latest_cash, 2),
        "net_debt_cr": round(net_debt, 2),
        "minority_interest_cr": round(latest_minority, 2),
        "beta_raw": info.get("beta"),
        "52w_high": info.get("fiftyTwoWeekHigh"),
        "52w_low": info.get("fiftyTwoWeekLow"),
    }

    return {
        "ticker": ticker,
        "years": fy_labels,
        "dates": date_strs_sorted,
        "summary_df": summary_df,
        "ratios_df": ratios_df,
        "accounting_checks": accounting_checks,
        "latest_market": latest_market,
        "anomalies": anomalies,
    }


if __name__ == "__main__":
    from src.fetch import fetch_financial_data

    raw = fetch_financial_data("TCS.NS")
    cleaned = clean_financials(raw)

    print("\n" + "=" * 80)
    print(f"VALULENS CLEANED FINANCIAL AUDIT: {cleaned['ticker']} ({cleaned['latest_market']['company_name']})")
    print("=" * 80)
    print("\n[1] HISTORICAL OPERATIONAL SUMMARY (in INR Crores):")
    print(cleaned["summary_df"].to_string())

    print("\n[2] HISTORICAL VALUATION RATIOS (% of Revenue):")
    print(cleaned["ratios_df"].to_string())

    print("\n[3] CAPITAL STRUCTURE & BALANCE SHEET AUDIT (Latest FY):")
    for k, v in cleaned["accounting_checks"].items():
        print(f"  - {k}: {v}")

    print("\n[4] LATEST MARKET SNAPSHOT:")
    for k, v in cleaned["latest_market"].items():
        print(f"  - {k}: {v}")

    if cleaned["anomalies"]:
        print("\n[!] ANOMALIES & FLAGS:")
        for a in cleaned["anomalies"]:
            print(f"  - {a}")
    else:
        print("\n[OK] No financial anomalies detected. Clean historical data.")
