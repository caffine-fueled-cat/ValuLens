"""
sensitivity.py - Multi-Scenario & Sensitivity Matrix Engine
===========================================================
Generates 2-dimensional institutional valuation sensitivity matrices:
1. Valuation Matrix: Discount Rate (WACC +/-2.0pp, step 0.5pp) vs. Terminal Growth Rate (g)
2. Operating Matrix: Revenue Growth CAGR vs. Target EBIT Margin

All values are rounded to whole INR rupees, centered on the exact same normalised
terminal-year base case as the headline DCF valuation, with the base row/column marked.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.dcf import compute_terminal_year_fcff, project_fcff

logger = logging.getLogger(__name__)


def _price_from_fcff_normalised(
    fcff_series: np.ndarray,
    year5_rev_cr: float,
    wacc: float,
    terminal_growth: float,
    target_ebit_margin: float,
    marginal_tax_rate: float,
    da_pct_rev: float,
    incremental_nwc_ratio: float,
    terminal_capex_to_da: float,
    total_debt: float,
    cash: float,
    minority: float,
    shares: float,
) -> float:
    """Compute whole-rupee implied share price using the normalised Terminal Year FCFF."""
    if wacc <= terminal_growth or shares <= 0:
        return np.nan
    n_years = len(fcff_series)
    discount_factors = [1.0 / ((1.0 + wacc) ** (i + 1)) for i in range(n_years)]
    pv_fcff_sum = sum(round(float(f) * df, 2) for f, df in zip(fcff_series, discount_factors))

    term_row = compute_terminal_year_fcff(
        year5_rev_cr=year5_rev_cr,
        terminal_growth=terminal_growth,
        target_ebit_margin=target_ebit_margin,
        marginal_tax_rate=marginal_tax_rate,
        da_pct_rev=da_pct_rev,
        incremental_nwc_ratio=incremental_nwc_ratio,
        terminal_capex_to_da=terminal_capex_to_da,
    )
    tv = float(term_row["FCFF (Cr)"]) / (wacc - terminal_growth)
    pv_tv = tv / ((1.0 + wacc) ** n_years)
    ev = pv_fcff_sum + pv_tv
    eq_val = ev - total_debt + cash - minority
    return float(round(eq_val / shares, 0))


def generate_wacc_terminal_growth_matrix(
    cleaned_data: Dict[str, Any],
    config: Dict[str, Any],
    base_dcf_result: Dict[str, Any],
    wacc_steps: Optional[List[float]] = None,
    terminal_growth_steps: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Generate 2D Sensitivity Grid: WACC (+/-2.0pp, step 0.5pp) vs. Terminal Growth Rate (g).
    Values are whole INR rupees, centered on `base_dcf_result`'s exact base case.
    """
    if wacc_steps is None:
        wacc_steps = [-0.020, -0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015, 0.020]
    if terminal_growth_steps is None:
        terminal_growth_steps = [-0.005, -0.0025, 0.0, 0.0025, 0.005]

    assumptions = base_dcf_result.get("assumptions", {})
    base_wacc = float(assumptions.get("wacc", base_dcf_result["wacc_details"]["wacc"]))
    base_g = float(assumptions.get("terminal_growth_rate", base_dcf_result["terminal_value"]["gordon_growth_rate"]))
    target_ebit_margin = float(assumptions.get("target_ebit_margin", base_dcf_result["forecast_df"]["EBIT Margin (%)"].iloc[0] / 100.0))
    tax_rate = float(assumptions.get("marginal_tax_rate", config.get("macro", {}).get("marginal_tax_rate", 0.2517)))
    da_pct = float(assumptions.get("da_pct_rev", 0.02))
    inc_nwc_ratio = float(assumptions.get("incremental_nwc_ratio", 0.25))
    term_capex_to_da = float(assumptions.get("terminal_capex_to_da", 1.0))

    wacc_vals = [base_wacc + step for step in wacc_steps]
    g_vals = [base_g + step for step in terminal_growth_steps]

    row_labels = [
        f"WACC {w * 100:.2f}% (Base)" if abs(step) < 1e-9 else f"WACC {w * 100:.2f}%"
        for w, step in zip(wacc_vals, wacc_steps)
    ]
    col_labels = [
        f"g = {g * 100:.2f}% (Base)" if abs(step) < 1e-9 else f"g = {g * 100:.2f}%"
        for g, step in zip(g_vals, terminal_growth_steps)
    ]

    bridge = base_dcf_result["ev_to_equity_bridge"]
    total_debt = float(bridge["total_debt_cr"])
    cash = float(bridge["cash_investments_cr"])
    minority = float(bridge["minority_interest_cr"])
    shares = float(bridge["shares_outstanding_cr"])
    fcff_series = base_dcf_result["forecast_df"]["FCFF (Cr)"].values
    year5_rev_cr = float(base_dcf_result["forecast_df"]["Revenue (Cr)"].iloc[-1])

    matrix = []
    for w in wacc_vals:
        row = [
            _price_from_fcff_normalised(
                fcff_series=fcff_series,
                year5_rev_cr=year5_rev_cr,
                wacc=w,
                terminal_growth=g,
                target_ebit_margin=target_ebit_margin,
                marginal_tax_rate=tax_rate,
                da_pct_rev=da_pct,
                incremental_nwc_ratio=inc_nwc_ratio,
                terminal_capex_to_da=term_capex_to_da,
                total_debt=total_debt,
                cash=cash,
                minority=minority,
                shares=shares,
            )
            for g in g_vals
        ]
        matrix.append(row)

    sens_df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)
    base_row = next((lbl for lbl, step in zip(row_labels, wacc_steps) if abs(step) < 1e-9), row_labels[len(row_labels) // 2])
    base_col = next((lbl for lbl, step in zip(col_labels, terminal_growth_steps) if abs(step) < 1e-9), col_labels[len(col_labels) // 2])

    w_span_pp = max(abs(s) for s in wacc_steps) * 100.0
    g_span_pp = max(abs(s) for s in terminal_growth_steps) * 100.0
    sens_df.attrs["base_row"] = base_row
    sens_df.attrs["base_col"] = base_col
    sens_df.attrs["base_wacc"] = base_wacc
    sens_df.attrs["base_g"] = base_g
    sens_df.attrs["implied_wacc"] = base_dcf_result.get("valuation_summary", {}).get("implied_wacc")
    sens_df.attrs["range_description"] = f"WACC +/-{w_span_pp:g}pt, g +/-{g_span_pp:g}pt"
    return sens_df


def generate_growth_margin_matrix(
    cleaned_data: Dict[str, Any],
    config: Dict[str, Any],
    base_dcf_result: Dict[str, Any],
    growth_steps: Optional[List[float]] = None,
    margin_steps: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Generate 2D Sensitivity Grid: Revenue Growth CAGR vs. Target EBIT Margin.
    Uses exact unrounded base assumptions from `base_dcf_result` so the center
    cell matches the headline DCF price identically. Values are whole INR rupees.
    """
    if growth_steps is None:
        growth_steps = [-0.020, -0.010, 0.0, 0.010, 0.020]
    if margin_steps is None:
        margin_steps = [-0.020, -0.010, 0.0, 0.010, 0.020]

    assumptions = base_dcf_result.get("assumptions", {})
    forecast_df = base_dcf_result["forecast_df"]

    base_growth_rates = list(assumptions.get("growth_rates", [float(forecast_df["YoY Growth (%)"].iloc[0] / 100.0)] * len(forecast_df)))
    base_growth = float(assumptions.get("base_growth_rate", base_growth_rates[0]))
    base_margin = float(assumptions.get("target_ebit_margin", forecast_df["EBIT Margin (%)"].iloc[0] / 100.0))
    wacc = float(assumptions.get("wacc", base_dcf_result["wacc_details"]["wacc"]))
    terminal_g = float(assumptions.get("terminal_growth_rate", base_dcf_result["terminal_value"]["gordon_growth_rate"]))

    bridge = base_dcf_result["ev_to_equity_bridge"]
    total_debt = float(bridge["total_debt_cr"])
    cash = float(bridge["cash_investments_cr"])
    minority = float(bridge["minority_interest_cr"])
    shares = float(bridge["shares_outstanding_cr"])

    summary_df = cleaned_data["summary_df"]
    base_rev = float(summary_df["Revenue (Cr)"].iloc[-1])
    tax_rate = float(assumptions.get("marginal_tax_rate", config.get("macro", {}).get("marginal_tax_rate", 0.2517)))
    da_pct = float(assumptions.get("da_pct_rev", 0.02))
    capex_pct = float(assumptions.get("capex_pct_rev", 0.015))
    inc_nwc_ratio = float(assumptions.get("incremental_nwc_ratio", 0.25))
    term_capex_to_da = float(assumptions.get("terminal_capex_to_da", 1.0))
    n_years = len(forecast_df)

    growth_vals = [base_growth + step for step in growth_steps]
    margin_vals = [base_margin + step for step in margin_steps]

    row_labels = [
        f"Growth {g * 100:.1f}% (Base)" if abs(step) < 1e-9 else f"Growth {g * 100:.1f}%"
        for g, step in zip(growth_vals, growth_steps)
    ]
    col_labels = [
        f"Margin {m * 100:.1f}% (Base)" if abs(step) < 1e-9 else f"Margin {m * 100:.1f}%"
        for m, step in zip(margin_vals, margin_steps)
    ]

    matrix = []
    for g_step in growth_steps:
        row = []
        shifted_rates = [max(r + g_step, -0.10) for r in base_growth_rates]
        for m_rate in margin_vals:
            proj = project_fcff(
                base_revenue_cr=base_rev,
                forecast_years=n_years,
                growth_rates=shifted_rates,
                target_ebit_margin=m_rate,
                marginal_tax_rate=tax_rate,
                da_pct_rev=da_pct,
                capex_pct_rev=capex_pct,
                incremental_nwc_ratio=inc_nwc_ratio,
            )
            price = _price_from_fcff_normalised(
                fcff_series=proj["FCFF (Cr)"].values,
                year5_rev_cr=float(proj["Revenue (Cr)"].iloc[-1]),
                wacc=wacc,
                terminal_growth=terminal_g,
                target_ebit_margin=m_rate,
                marginal_tax_rate=tax_rate,
                da_pct_rev=da_pct,
                incremental_nwc_ratio=inc_nwc_ratio,
                terminal_capex_to_da=term_capex_to_da,
                total_debt=total_debt,
                cash=cash,
                minority=minority,
                shares=shares,
            )
            row.append(price)
        matrix.append(row)

    sens_df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)
    base_row = next((lbl for lbl, step in zip(row_labels, growth_steps) if abs(step) < 1e-9), row_labels[len(row_labels) // 2])
    base_col = next((lbl for lbl, step in zip(col_labels, margin_steps) if abs(step) < 1e-9), col_labels[len(col_labels) // 2])
    sens_df.attrs["base_row"] = base_row
    sens_df.attrs["base_col"] = base_col
    sens_df.attrs["base_wacc"] = wacc
    sens_df.attrs["base_g"] = terminal_g
    return sens_df
