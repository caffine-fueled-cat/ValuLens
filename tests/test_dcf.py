"""
test_dcf.py - Deterministic Benchmark & Unit Tests for DCF Engine
=================================================================
Tests all mathematical components of the DCF model using:
1. Exact hand-calculated toy company financials.
2. Sensitivity to terminal growth and WACC boundaries.
3. Realistic execution on real TCS data.
"""

import numpy as np
import pandas as pd
import pytest

from src.dcf import calculate_wacc, project_fcff, run_dcf_valuation


def test_wacc_calculation():
    """Verify CAPM Cost of Equity and WACC weighting math."""
    # Toy company: Rf = 7%, ERP = 6%, Beta = 1.0 -> Ke = 13%
    # Total Debt = 20,000 Cr, Market Cap = 80,000 Cr -> We = 80%, Wd = 20%
    # Interest = 1,600 Cr -> Kd pretax = 8% -> Kd aftertax (25% tax) = 6%
    # WACC = 0.80 * 13% + 0.20 * 6% = 10.40% + 1.20% = 11.60%
    res = calculate_wacc(
        risk_free_rate=0.07,
        equity_risk_premium=0.06,
        beta=1.0,
        interest_expense_cr=1600.0,
        total_debt_cr=20000.0,
        market_cap_cr=80000.0,
        marginal_tax_rate=0.25,
    )

    assert res["cost_of_equity"] == pytest.approx(0.13, abs=1e-4)
    assert res["cost_of_debt_pretax"] == pytest.approx(0.08, abs=1e-4)
    assert res["cost_of_debt_aftertax"] == pytest.approx(0.06, abs=1e-4)
    assert res["weight_equity"] == pytest.approx(0.80, abs=1e-4)
    assert res["weight_debt"] == pytest.approx(0.20, abs=1e-4)
    assert res["wacc"] == pytest.approx(0.1160, abs=1e-4)


def test_fcff_hand_computed_toy_benchmark():
    """
    Hand-calculated benchmark test:
    - Base Revenue = 100,000 Cr
    - Growth = 10% per year for 5 years
    - EBIT Margin = 25%
    - Tax Rate = 25%
    - D&A = 2% of Rev
    - Capex = 1.5% of Rev
    - Delta NWC = 1.0% of Rev
    - WACC = 12%
    - Terminal Growth = 4.5%
    """
    growth = [0.10] * 5
    proj = project_fcff(
        base_revenue_cr=100000.0,
        forecast_years=5,
        growth_rates=growth,
        target_ebit_margin=0.25,
        marginal_tax_rate=0.25,
        da_pct_rev=0.02,
        capex_pct_rev=0.015,
        delta_nwc_pct_rev=0.01,
    )

    # Check Year 1:
    # Rev = 110,000
    # EBIT = 27,500
    # Tax = 6,875
    # NOPAT = 20,625
    # D&A = 2,200
    # Capex = 1,650
    # Delta NWC = 1,100
    # FCFF = 20,625 + 2,200 - 1,650 - 1,100 = 20,075.00
    assert proj.loc["Year 1", "Revenue (Cr)"] == pytest.approx(110000.0)
    assert proj.loc["Year 1", "EBIT (Cr)"] == pytest.approx(27500.0)
    assert proj.loc["Year 1", "NOPAT (Cr)"] == pytest.approx(20625.0)
    assert proj.loc["Year 1", "FCFF (Cr)"] == pytest.approx(20075.0)

    # Check Year 5:
    # Rev = 100,000 * 1.10^5 = 161,051.00
    # EBIT = 40,262.75
    # NOPAT = 30,197.0625
    # FCFF = 30,197.0625 + 3,221.02 - 2,415.765 - 1,610.51 = 29,391.81
    assert proj.loc["Year 5", "Revenue (Cr)"] == pytest.approx(161051.0, rel=1e-3)
    assert proj.loc["Year 5", "FCFF (Cr)"] == pytest.approx(29391.81, rel=1e-3)


def test_dcf_complete_pipeline():
    """Verify full DCF pipeline on synthetic company data."""
    dates = ["2022-03-31", "2023-03-31", "2024-03-31"]
    cols = [pd.to_datetime(d) for d in dates]

    toy_summary = pd.DataFrame(
        {
            "Revenue (Cr)": [100000.0, 110000.0, 121000.0],
            "EBIT (Cr)": [25000.0, 27500.0, 30250.0],
            "EBIT Margin (%)": [25.0, 25.0, 25.0],
            "Pretax Income (Cr)": [25000.0, 27500.0, 30250.0],
            "Tax Provision (Cr)": [6250.0, 6875.0, 7562.5],
            "Net Income (Cr)": [18750.0, 20625.0, 22687.5],
            "D&A (Cr)": [2000.0, 2200.0, 2420.0],
            "Capex (Cr)": [1500.0, 1650.0, 1815.0],
            "Delta NWC (Cr)": [1000.0, 1100.0, 1210.0],
        },
        index=["FY2022", "FY2023", "FY2024"],
    )

    toy_ratios = pd.DataFrame(
        {
            "Revenue Growth (%)": [None, 10.0, 10.0],
            "EBIT Margin (%)": [25.0, 25.0, 25.0],
        },
        index=["FY2022", "FY2023", "FY2024"],
    )

    cleaned = {
        "ticker": "TEST.NS",
        "summary_df": toy_summary,
        "ratios_df": toy_ratios,
        "accounting_checks": {
            "total_debt_cr": 10000.0,
            "cash_and_investments_cr": 30000.0,
            "net_debt_cr": -20000.0,
        },
        "latest_market": {
            "current_price_inr": 3000.0,
            "shares_outstanding_cr": 100.0,
            "market_cap_cr": 300000.0,
            "minority_interest_cr": 0.0,
        },
    }

    config = {
        "macro": {
            "risk_free_rate": 0.07,
            "equity_risk_premium": 0.05,
            "marginal_tax_rate": 0.25,
            "terminal_growth_rate": 0.045,
        },
        "dcf": {
            "forecast_years": 5,
            "override_wacc": 0.12,  # Fixed 12% WACC for deterministic verification
            "manual_revenue_growth_rates": [0.10, 0.10, 0.10, 0.10, 0.10],
            "override_ebit_margin": 0.25,
            "da_pct_revenue": 0.02,
            "capex_pct_revenue": 0.015,
            "nwc_pct_revenue": 0.01,
            "tv_warn_threshold_pct": 75.0,
        },
    }

    result = run_dcf_valuation(cleaned, config)

    # In our hand calculation:
    # Enterprise Value ≈ 385,811.46 Cr (based on base revenue 121,000 Cr)
    # Per share value must be positive and reasonable
    val = result["valuation_summary"]
    bridge = result["ev_to_equity_bridge"]

    assert bridge["enterprise_value_cr"] > 0
    assert bridge["equity_value_cr"] > bridge["enterprise_value_cr"], "Net cash company equity value should exceed EV"
    assert val["implied_share_price_gordon"] > 0
    assert result["terminal_value"]["tv_pct_of_ev"] < 75.0


def test_sensitivity_monotonicity():
    """Verify that sensitivity matrices obey fundamental financial monotonicity rules."""
    from src.clean import clean_financials
    from src.fetch import fetch_financial_data
    from src.sensitivity import generate_growth_margin_matrix, generate_wacc_terminal_growth_matrix
    import yaml

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw = fetch_financial_data("TCS.NS")
    cleaned = clean_financials(raw)
    base_dcf = run_dcf_valuation(cleaned, config, beta_override=0.80)

    # 1. WACC vs g matrix
    wacc_g = generate_wacc_terminal_growth_matrix(cleaned, config, base_dcf)
    # Higher WACC -> strictly lower share price (along any column)
    for col in wacc_g.columns:
        vals = wacc_g[col].dropna().values
        assert np.all(np.diff(vals) < 0), f"Higher WACC must decrease share price for {col}"

    # Higher terminal growth -> strictly higher share price (along any row)
    for idx in wacc_g.index:
        vals = wacc_g.loc[idx].dropna().values
        assert np.all(np.diff(vals) > 0), f"Higher terminal growth must increase share price for {idx}"

    # 2. Growth vs Margin matrix
    growth_margin = generate_growth_margin_matrix(cleaned, config, base_dcf)
    # Higher margin -> strictly higher share price (along any row)
    for idx in growth_margin.index:
        vals = growth_margin.loc[idx].dropna().values
        assert np.all(np.diff(vals) > 0), f"Higher EBIT margin must increase share price for {idx}"

    # Higher revenue growth -> strictly higher share price (along any column)
    for col in growth_margin.columns:
        vals = growth_margin[col].dropna().values
        assert np.all(np.diff(vals) > 0), f"Higher revenue growth must increase share price for {col}"


def test_base_case_consistency_headline_tables_football_field():
    """Regression #3 & #6: Headline DCF, both sensitivity centers (whole INR), and football field must align."""
    import copy
    import yaml
    from src.clean import clean_financials
    from src.comps import compute_comps_valuation
    from src.fetch import fetch_financial_data
    from src.peers import select_peers
    from src.report import build_football_field
    from src.sensitivity import generate_growth_margin_matrix, generate_wacc_terminal_growth_matrix

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg["macro"]["terminal_growth_rate"] = 0.045
    cfg["dcf"]["manual_revenue_growth_rates"] = [0.058] * 5
    cfg["dcf"]["override_ebit_margin"] = 0.247

    cleaned = clean_financials(fetch_financial_data("TCS.NS"))
    dcf_res = run_dcf_valuation(cleaned, cfg, beta_override=0.80)
    headline = round(dcf_res["valuation_summary"]["implied_share_price_gordon"], 0)

    wacc_g = generate_wacc_terminal_growth_matrix(cleaned, cfg, dcf_res)
    gm = generate_growth_margin_matrix(cleaned, cfg, dcf_res)

    # Center cells must equal headline DCF in whole rupees and carry (Base) markers
    assert wacc_g.attrs["base_row"].endswith("(Base)")
    assert wacc_g.attrs["base_col"].endswith("(Base)")
    assert wacc_g.loc[wacc_g.attrs["base_row"], wacc_g.attrs["base_col"]] == pytest.approx(headline, abs=1.0)
    assert gm.loc[gm.attrs["base_row"], gm.attrs["base_col"]] == pytest.approx(headline, abs=1.0)

    # Every non-NaN cell must be a whole rupee
    for df in (wacc_g, gm):
        vals = df.stack().dropna().values
        assert np.all(vals == np.round(vals, 0))

    # Football field DCF Gordon bar must use the same base case & sensitivity range
    peers_df, _ = select_peers("TCS.NS", config=cfg, include_secondary=False)
    comps_res = compute_comps_valuation(peers_df, "TCS.NS", cleaned)
    fig = build_football_field(dcf_res, comps_res, cleaned, sensitivity_result=wacc_g)
    gordon_bar = next(tr for tr in fig.data if tr.type == "bar" and "DCF — Gordon Growth" in tr.name)
    assert gordon_bar.base[0] <= headline <= (gordon_bar.base[0] + gordon_bar.x[0])


def test_reverse_dcf_implied_wacc_and_verdict():
    """Regression #4: Reverse DCF solves implied WACC matching CMP, and verdict avoids OVERVALUED/UNDERVALUED."""
    import copy
    import yaml
    from src.clean import clean_financials
    from src.dcf import solve_implied_wacc
    from src.fetch import fetch_financial_data

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    cleaned = clean_financials(fetch_financial_data("TCS.NS"))
    dcf_res = run_dcf_valuation(cleaned, cfg, beta_override=0.80)
    val = dcf_res["valuation_summary"]

    implied_wacc = val["implied_wacc"]
    assert implied_wacc is not None
    assert 0.05 < implied_wacc < 0.25

    # Plug implied WACC back in and confirm DCF recovers current market price within 1 INR
    cfg_check = copy.deepcopy(cfg)
    cfg_check["dcf"]["override_wacc"] = implied_wacc
    dcf_at_implied = run_dcf_valuation(cleaned, cfg_check, beta_override=0.80)
    assert dcf_at_implied["valuation_summary"]["implied_share_price_gordon"] == pytest.approx(
        val["current_market_price"], abs=2.0
    )

    assert "OVERVALUED" not in val["verdict"]
    assert "UNDERVALUED" not in val["verdict"]
    assert "under current assumptions" in val["verdict"]
    assert "Implied WACC" in val["verdict_detail"]


def test_terminal_growth_4_5_centered_and_exact_headline_match():
    """Follow-up #1: Base terminal growth = 4.5%, both grids centered on it (4.0-5.0%), headline == centre cell."""
    import copy
    import yaml
    from src.clean import clean_financials
    from src.fetch import fetch_financial_data
    from src.sensitivity import generate_growth_margin_matrix, generate_wacc_terminal_growth_matrix

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    assert cfg["macro"]["terminal_growth_rate"] == pytest.approx(0.045)

    cleaned = clean_financials(fetch_financial_data("TCS.NS"))
    dcf_res = run_dcf_valuation(cleaned, cfg, beta_override=0.80)
    headline = round(dcf_res["valuation_summary"]["implied_share_price_gordon"], 0)

    wacc_g = generate_wacc_terminal_growth_matrix(cleaned, cfg, dcf_res)
    gm = generate_growth_margin_matrix(cleaned, cfg, dcf_res)

    assert list(wacc_g.columns) == [
        "g = 4.00%", "g = 4.25%", "g = 4.50% (Base)", "g = 4.75%", "g = 5.00%"
    ]
    assert gm.attrs["base_g"] == pytest.approx(0.045)
    assert wacc_g.loc[wacc_g.attrs["base_row"], wacc_g.attrs["base_col"]] == headline
    assert wacc_g.iloc[4, 2] == headline
    assert gm.iloc[2, 2] == headline


def test_football_field_range_label_and_fx_rates_recorded():
    """Follow-up #4: Football field DCF bar states its range definition, and FX rates are recorded."""
    import copy
    import yaml
    from src.clean import clean_financials
    from src.comps import compute_comps_valuation
    from src.fetch import fetch_financial_data
    from src.peers import select_peers
    from src.report import build_football_field, generate_valuation_summary
    from src.sensitivity import generate_wacc_terminal_growth_matrix

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    cleaned = clean_financials(fetch_financial_data("TCS.NS"))
    dcf_res = run_dcf_valuation(cleaned, cfg, beta_override=0.80)
    wacc_g = generate_wacc_terminal_growth_matrix(cleaned, cfg, dcf_res)

    peers_df, audit = select_peers("TCS.NS", config=cfg, include_secondary=False)
    comps_res = compute_comps_valuation(peers_df, "TCS.NS", cleaned)

    fig = build_football_field(dcf_res, comps_res, cleaned, sensitivity_result=wacc_g)
    gordon_bar = next(tr for tr in fig.data if tr.type == "bar" and "DCF — Gordon Growth" in tr.name)
    assert "WACC +/-2pt, g +/-0.5pt" in gordon_bar.name

    fx_tickers = {fx["ticker"]: fx for fx in comps_res["fx_conversions"]}
    assert "INFY.NS" in fx_tickers and fx_tickers["INFY.NS"]["fx_rate"] > 50.0
    assert "HCLTECH.NS" in fx_tickers and fx_tickers["HCLTECH.NS"]["fx_rate"] > 50.0
    assert "FX Used" in comps_res["multiples_table"].columns

    tear_sheet = generate_valuation_summary(dcf_res, comps_res, cleaned, audit, cfg, sensitivity_result=wacc_g)
    assert "FX Conversions Applied" in tear_sheet
    assert "USD -> INR @" in tear_sheet


def test_normalised_terminal_year_and_exit_multiple_cross_checks():
    """Round 2 #7, #8, #11: Normalised terminal year, peer-median exit multiple, cross-checks, and actual Kd."""
    import copy
    import yaml
    from src.clean import clean_financials
    from src.comps import compute_comps_valuation
    from src.fetch import fetch_financial_data
    from src.peers import select_peers

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    cleaned = clean_financials(fetch_financial_data("TCS.NS"))
    peers_df, _ = select_peers("TCS.NS", config=cfg, include_secondary=False)
    comps_res = compute_comps_valuation(peers_df, "TCS.NS", cleaned)
    peer_med_mult = comps_res["multiples_stats"]["EV/EBITDA"]["median"]

    dcf_res = run_dcf_valuation(
        cleaned, cfg, beta_override=0.80, exit_multiple_override=peer_med_mult
    )

    # Normalised terminal year checks
    term_df = dcf_res["terminal_year_df"]
    y5_rev = dcf_res["forecast_df"]["Revenue (Cr)"].iloc[-1]
    g = dcf_res["terminal_value"]["gordon_growth_rate"]
    assert term_df["Revenue (Cr)"].iloc[0] == pytest.approx(y5_rev * (1 + g), abs=0.5)
    assert term_df["Capex (Cr)"].iloc[0] == pytest.approx(term_df["D&A (Cr)"].iloc[0], abs=0.1)

    # Exit multiple uses peer median, exposes Gordon-implied EV/EBITDA & Exit-implied g
    exit_chk = dcf_res["exit_multiple_check"]
    assert exit_chk["multiple_value"] == pytest.approx(peer_med_mult, abs=0.01)
    assert exit_chk["target_current_ev_ebitda"] is not None
    assert dcf_res["terminal_value"]["gordon_implied_exit_ebitda"] is not None
    assert exit_chk["exit_implied_perpetual_g"] is not None

    # Cost of debt uses actual Interest Expense / Total Debt (~10.87%, not clipped 14%)
    assert dcf_res["wacc_details"]["cost_of_debt_pretax"] == pytest.approx(1227.0 / 11283.0, abs=0.002)


def test_growth_path_options_and_nwc_methods():
    """Round 2 #9 & #10: Growth path options (flat, fade_to_g, latest_yoy) and NWC methods (incremental_historic, level_pct)."""
    import copy
    import yaml
    from src.clean import clean_financials
    from src.fetch import fetch_financial_data

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cleaned = clean_financials(fetch_financial_data("TCS.NS"))

    prices_by_path = {}
    for path in ["flat", "fade_to_g", "latest_yoy"]:
        c = copy.deepcopy(cfg)
        c["dcf"]["revenue_growth_path"] = path
        res = run_dcf_valuation(cleaned, c, beta_override=0.80)
        prices_by_path[path] = res["valuation_summary"]["implied_share_price_gordon"]
        assert res["assumptions"]["growth_path"] == path

    # fade_to_g and latest_yoy (4.58%) must both be below flat 5.8%
    assert prices_by_path["fade_to_g"] < prices_by_path["flat"]
    assert prices_by_path["latest_yoy"] < prices_by_path["flat"]

    # level_pct has lower NWC reinvestment than incremental_historic for TCS, so higher DCF
    c_inc = copy.deepcopy(cfg)
    c_inc["dcf"]["nwc_method"] = "incremental_historic"
    c_lvl = copy.deepcopy(cfg)
    c_lvl["dcf"]["nwc_method"] = "level_pct"
    p_inc = run_dcf_valuation(cleaned, c_inc, beta_override=0.80)["valuation_summary"]["implied_share_price_gordon"]
    p_lvl = run_dcf_valuation(cleaned, c_lvl, beta_override=0.80)["valuation_summary"]["implied_share_price_gordon"]
    assert p_lvl > p_inc


def test_sensitivity_wacc_plus_minus_2pp_and_football_field_display():
    """Round 2 #1, #3, #4, #5, #6: WACC +/-2pp grid, dark Plotly fonts, EV/Rev grey reference, +/-1.5x exit bar, dynamic risk text."""
    import copy
    import yaml
    from src.clean import clean_financials
    from src.comps import compute_comps_valuation
    from src.fetch import fetch_financial_data
    from src.peers import select_peers
    from src.report import build_football_field, generate_valuation_summary
    from src.sensitivity import generate_wacc_terminal_growth_matrix

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))

    cleaned = clean_financials(fetch_financial_data("TCS.NS"))
    peers_df, audit = select_peers("TCS.NS", config=cfg, include_secondary=False)
    comps_res = compute_comps_valuation(peers_df, "TCS.NS", cleaned)
    peer_med = comps_res["multiples_stats"]["EV/EBITDA"]["median"]

    dcf_res = run_dcf_valuation(cleaned, cfg, beta_override=0.80, exit_multiple_override=peer_med)
    wacc_g = generate_wacc_terminal_growth_matrix(cleaned, cfg, dcf_res)

    # WACC axis widened to +/-2pp (step 0.5) => 9 rows
    assert wacc_g.shape == (9, 5)
    assert "WACC +/-2pt, g +/-0.5pt" in wacc_g.attrs["range_description"]

    fig = build_football_field(dcf_res, comps_res, cleaned, sensitivity_result=wacc_g)
    assert fig.layout.font.color == "#111827"
    assert fig.layout.title.font.color == "#111827"
    assert fig.layout.xaxis.tickfont.color == "#111827"
    assert fig.layout.yaxis.tickfont.color == "#111827"

    bar_names = [tr.name for tr in fig.data if tr.type == "bar"]
    assert any("+/-1.5x EV/EBITDA" in n for n in bar_names)
    assert any("EV/Revenue — reference only" in n for n in bar_names)

    tear_sheet = generate_valuation_summary(dcf_res, comps_res, cleaned, audit, cfg, sensitivity_result=wacc_g)
    assert "| Comps — EV/Revenue" not in tear_sheet.split("## Valuation Summary")[1].split("## Key Investment Risks")[0]
    assert "~50%" not in tear_sheet
    assert "600" not in tear_sheet

