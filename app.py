"""
app.py - ValuLens Interactive Streamlit Dashboard
=================================================
One-click equity valuation with live assumption sliders, real-time DCF recalculation,
interactive football field chart, and a downloadable valuation tear sheet.
"""

import yaml
import streamlit as st

st.set_page_config(
    page_title="ValuLens — Indian Equity Valuation",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Imports (deferred for fast startup) ----
import copy
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.clean import clean_financials
from src.comps import compute_comps_valuation
from src.dcf import run_dcf_valuation
from src.fetch import fetch_financial_data
from src.peers import select_peers
from src.report import build_football_field, generate_valuation_summary
from src.sensitivity import generate_growth_margin_matrix, generate_wacc_terminal_growth_matrix
from src.extract import (
    extract_text_from_pdf,
    build_extraction_prompt,
    call_gemini_extractor,
    validate_extracted_vs_api,
    extract_and_validate,
    generate_commentary_from_numbers,
    PDF_AVAILABLE,
    GEMINI_AVAILABLE,
)


@st.cache_data(show_spinner=False)
def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner="Fetching financial data...")
def run_pipeline(ticker: str, beta: float, rf: float, erp: float, wacc_override: float | None,
                  growth_rate: float, ebit_margin: float, terminal_g: float,
                  growth_path: str = "flat", nwc_method: str = "incremental_historic",
                  exit_multiple_source: str = "peer_median",
                  include_secondary: bool = False, force_refresh: bool = False):
    config = copy.deepcopy(load_config())
    raw = fetch_financial_data(ticker, cache_dir="data", force_refresh=force_refresh)
    cleaned = clean_financials(raw)

    # Apply slider & selector overrides into config
    config["macro"]["risk_free_rate"] = rf
    config["macro"]["equity_risk_premium"] = erp
    config["macro"]["terminal_growth_rate"] = terminal_g
    config["dcf"]["revenue_growth_path"] = growth_path
    config["dcf"]["nwc_method"] = nwc_method
    config["dcf"]["exit_multiple_source"] = exit_multiple_source
    if growth_path == "latest_yoy":
        config["dcf"]["manual_revenue_growth_rates"] = None
    else:
        config["dcf"]["manual_revenue_growth_rates"] = [growth_rate] * 5
    config["dcf"]["override_ebit_margin"] = ebit_margin
    config["dcf"]["override_wacc"] = wacc_override if wacc_override else None

    primary_peers = list(config["comps"].get("primary_peers", []))
    default_target = config.get("ticker")
    if default_target and default_target != ticker and default_target not in primary_peers:
        primary_peers.insert(0, default_target)
    config["comps"]["primary_peers"] = primary_peers

    peers_df, audit = select_peers(
        target_ticker=ticker,
        config=config,
        n_peers=config["comps"].get("max_peers", 7),
        include_secondary=include_secondary,
    )
    comps_res = compute_comps_valuation(peers_df, ticker, cleaned)

    # Always derive primary-peer median EV/EBITDA for exit multiple cross-check
    primary_only_df = peers_df[peers_df["tier"] == "Primary"] if "tier" in peers_df.columns else peers_df.drop(index=ticker, errors="ignore")
    peer_ev_ebitda = None
    if not primary_only_df.empty and "ev_ebitda" in primary_only_df.columns:
        pos_mults = primary_only_df["ev_ebitda"].dropna()
        pos_mults = pos_mults[pos_mults > 0]
        if not pos_mults.empty:
            peer_ev_ebitda = float(pos_mults.median())

    dcf_res = run_dcf_valuation(
        cleaned,
        config,
        beta_override=beta,
        exit_multiple_override=peer_ev_ebitda,
    )

    wacc_g_matrix = generate_wacc_terminal_growth_matrix(cleaned, config, dcf_res)
    gm_matrix = generate_growth_margin_matrix(cleaned, config, dcf_res)

    return cleaned, dcf_res, comps_res, peers_df, audit, wacc_g_matrix, gm_matrix, config


def _style_sensitivity_df(df: pd.DataFrame, current_price: float):
    """Format sensitivity cells as whole rupees, highlight >= CMP, and border the base cell."""
    base_row = df.attrs.get("base_row")
    base_col = df.attrs.get("base_col")

    def _cell_styles(frame: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for r in frame.index:
            for c in frame.columns:
                val = frame.loc[r, c]
                css = []
                if pd.notnull(val) and float(val) >= current_price:
                    css.append("background-color: #d1e7dd; color: #0f5132; font-weight: 600")
                if r == base_row and c == base_col:
                    css.append("border: 2px solid #0d6efd; font-weight: 700")
                styles.loc[r, c] = "; ".join(css)
        return styles

    return df.style.format("₹{:,.0f}", na_rep="—").apply(_cell_styles, axis=None)


# ======================== SIDEBAR ========================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/combo-chart.png", width=60)
    st.title("ValuLens")
    st.caption("Automated Equity Valuation for Indian Listed Companies")
    st.divider()

    ticker = st.text_input("NSE Ticker", value="TCS.NS", help="e.g. TCS.NS, INFY.NS, HCLTECH.NS")
    force_refresh = st.checkbox("Force Data Refresh", value=False)

    st.subheader("Macro Assumptions")
    beta = st.slider("Domestic Market Beta (β)", 0.40, 1.60, 0.80, 0.05,
                      help="Beta vs NIFTY 50. 0.80 = 80% of market volatility.")
    rf = st.slider("Risk-Free Rate (%)", 5.0, 9.0, 7.05, 0.05,
                    help="10-Year India G-Sec yield.")
    erp = st.slider("Equity Risk Premium (%)", 4.0, 9.0, 6.50, 0.25,
                     help="Damodaran India ERP estimate.")
    ke = rf / 100 + beta * (erp / 100)
    st.metric("Cost of Equity (Ke)", f"{ke*100:.2f}%")

    override_wacc = st.number_input("Override WACC (%, leave 0 for auto)", min_value=0.0,
                                     max_value=25.0, value=0.0, step=0.1)
    wacc_in = override_wacc / 100.0 if override_wacc > 0 else None

    st.subheader("Operating Assumptions")
    growth_path = st.selectbox(
        "5-Year Growth Path",
        options=["flat", "fade_to_g", "latest_yoy"],
        format_func=lambda x: {
            "flat": "Flat 5.8% (default)",
            "fade_to_g": "Linear fade (base -> terminal g)",
            "latest_yoy": "Flat at latest-year YoY growth",
        }[x],
    )
    growth_rate = st.slider("Base Revenue Growth Rate (%)", 2.0, 20.0, 5.8, 0.1,
                             help="Used for 'flat' and Year 1 of 'fade_to_g'.")
    ebit_margin = st.slider("Target EBIT Margin (%)", 10.0, 35.0, 24.7, 0.1,
                             help="Forecasted operating profit margin.")
    terminal_g = st.slider("Terminal Growth Rate (%)", 2.0, 7.0, 4.5, 0.25,
                            help="Perpetuity growth rate. Must be below India nominal GDP growth.")
    nwc_method = st.selectbox(
        "NWC Projection Method",
        options=["incremental_historic", "level_pct"],
        format_func=lambda x: {
            "incremental_historic": "Incremental Historic (Sum ΔNWC / ΔRev)",
            "level_pct": "Level % (3Y Avg Non-Cash NWC / Rev)",
        }[x],
    )
    exit_multiple_source = st.selectbox(
        "Exit Multiple Cross-Check Source",
        options=["peer_median", "fallback"],
        format_func=lambda x: {
            "peer_median": "Primary Peer Median EV/EBITDA",
            "fallback": "Config Fallback (20.0x)",
        }[x],
    )

    st.subheader("Comps Peer Tier")
    include_secondary = st.checkbox(
        "Include secondary (mid-cap) peers",
        value=False,
        help="Primary peers = large-cap IT (INFY, HCLTECH, WIPRO, TECHM). Toggle to add mid-caps (PERSISTENT, COFORGE, MPHASIS).",
    )

    run_button = st.button("Run Valuation", type="primary", use_container_width=True)


# ======================== MAIN ========================
st.title(f"ValuLens — {ticker}")
st.caption("Automated DCF + Comparable Company Analysis | Indian Listed Equities")

if run_button or True:  # auto-run on load
    try:
        with st.spinner(f"Running full valuation pipeline for {ticker}..."):
            (cleaned, dcf_res, comps_res, peers_df, audit,
             wacc_g_matrix, gm_matrix, config) = run_pipeline(
                ticker, beta, rf / 100, erp / 100, wacc_in, growth_rate / 100,
                ebit_margin / 100, terminal_g / 100, growth_path, nwc_method,
                exit_multiple_source, include_secondary, force_refresh,
            )

        market = cleaned["latest_market"]
        val = dcf_res["valuation_summary"]
        w = dcf_res["wacc_details"]
        tv = dcf_res["terminal_value"]
        implied_wacc_val = val.get("implied_wacc")

        # ---- KPI Strip ----
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Current Price", f"₹{market['current_price_inr']:,.0f}")
        c2.metric("DCF Fair Value", f"₹{val['implied_share_price_gordon']:,.0f}",
                  f"{val['upside_downside_pct']:+.1f}%")
        c3.metric("Model WACC", f"{w['wacc']*100:.2f}%")
        c4.metric(
            "Implied WACC (Reverse DCF)",
            f"{implied_wacc_val*100:.2f}%" if implied_wacc_val is not None else "N/A",
            delta=f"{(implied_wacc_val - w['wacc'])*100:+.2f}pp vs model" if implied_wacc_val is not None else None,
        )
        c5.metric("TV % of EV", f"{tv['tv_pct_of_ev']:.1f}%",
                  delta="⚠ High" if tv["tv_warning"] else "OK",
                  delta_color="inverse" if tv["tv_warning"] else "normal")

        st.info(f"**Model Assessment:** {val.get('verdict_detail', val['verdict'])}")

        if tv["tv_warning"]:
            st.warning(tv["tv_warning_message"])
        exit_chk = dcf_res.get("exit_multiple_check", {})
        if exit_chk.get("dcf_divergence_warning"):
            st.warning(exit_chk["dcf_divergence_message"])
        for pw in comps_res.get("plausibility_warnings", []):
            st.warning(pw)

        st.divider()

        # ---- Football Field ----
        st.subheader("Football Field Chart")
        fig = build_football_field(dcf_res, comps_res, cleaned, sensitivity_result=wacc_g_matrix)
        st.plotly_chart(fig, use_container_width=True, theme=None)

        # ---- Tabs ----
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
            ["📊 Historical Financials", "💰 DCF Details", "📐 Sensitivity",
             "🏢 Comps", "📄 Tear Sheet", "🤖 PDF Extract / AI"]
        )

        with tab1:
            stmt_fx = cleaned["accounting_checks"].get("stmt_fx_applied", 1.0)
            if stmt_fx != 1.0:
                st.info(f"Statements converted from USD to INR at USD/INR = {stmt_fx:.2f}")
            st.subheader("Historical Financial Summary (INR Crores)")
            st.dataframe(cleaned["summary_df"].style.format("{:,.1f}", na_rep="—"), use_container_width=True)
            st.subheader("Ratio Analysis")
            st.dataframe(cleaned["ratios_df"].style.format("{:.2f}", na_rep="—"), use_container_width=True)

        with tab2:
            assumptions = dcf_res.get("assumptions", {})
            st.subheader("WACC Build-Up")
            if w.get("is_overridden"):
                st.info(f"Manual WACC override active: {w['wacc']*100:.2f}%")
            else:
                w_inputs = w.get("inputs", {})
                reg_beta = assumptions.get("regression_beta_5y")
                beta_label = (
                    f"{w_inputs.get('beta', 0):.2f} (assumption; 5Y NIFTY ref: {reg_beta:.3f})"
                    if assumptions.get("beta_source") == "assumption" and reg_beta
                    else f"{w_inputs.get('beta', 0):.3f} (computed 5Y NIFTY regression)"
                )
                wc = {
                    "Component": ["Risk-Free Rate (Rf)", "Beta (β)", "Equity Risk Premium",
                                   "Cost of Equity (Ke)", "Pre-tax Cost of Debt (Kd)",
                                   "After-tax Kd", "Equity Weight (We)", "Debt Weight (Wd)", "WACC"],
                    "Value": [f"{w_inputs.get('risk_free_rate', 0)*100:.2f}%",
                               beta_label,
                               f"{w_inputs.get('equity_risk_premium', 0)*100:.2f}%",
                               f"{w['cost_of_equity']*100:.2f}%",
                               f"{w['cost_of_debt_pretax']*100:.2f}%",
                               f"{w['cost_of_debt_aftertax']*100:.2f}%",
                               f"{w['weight_equity']*100:.2f}%",
                               f"{w['weight_debt']*100:.2f}%",
                               f"{w['wacc']*100:.2f}%"],
                }
                st.dataframe(wc, use_container_width=True, hide_index=True)
                if w.get("kd_source_note"):
                    st.caption(f"Cost of Debt source: {w['kd_source_note']}")

            st.subheader("5-Year FCFF Projection + Normalised Terminal Year (INR Crores)")
            term_df = dcf_res.get("terminal_year_df")
            proj_display = pd.concat([dcf_res["forecast_df"], term_df]) if term_df is not None else dcf_res["forecast_df"]
            st.dataframe(proj_display.style.format("{:,.2f}", na_rep="—"), use_container_width=True)
            st.caption(
                f"NWC Definition: Non-Cash NWC = (Current Assets − Cash & ST Investments) − Current Liabilities | "
                f"Method: `{assumptions.get('nwc_method', 'incremental_historic')}` | "
                f"Ratio used: {assumptions.get('incremental_nwc_ratio', 0)*100:.2f}% ({assumptions.get('nwc_formula_note', '')}) | "
                f"Terminal Capex/D&A: {assumptions.get('terminal_capex_to_da', 1.0):.2f}x"
            )

            st.subheader("EV to Equity Bridge & Exit Multiple Cross-Check")
            bridge = dcf_res["ev_to_equity_bridge"]
            g_imp_mult = tv.get("gordon_implied_exit_ebitda")
            e_imp_g = exit_chk.get("exit_implied_perpetual_g")
            tcs_curr_mult = exit_chk.get("target_current_ev_ebitda")
            bridge_data = {
                "Line Item": ["Sum PV(FCFF) — 5 Years", "Normalised Terminal Year FCFF", "PV of Terminal Value", "Enterprise Value",
                               "Less: Total Debt (Lease Liabilities)", "Plus: Cash & Investments",
                               "Less: Minority Interest", "Equity Value", "Diluted Shares (Cr)",
                               "Implied Share Price (Gordon)",
                               f"Implied Share Price (Exit Mult: {exit_chk.get('multiple_value', 0):.2f}x — {exit_chk.get('multiple_source', '')})",
                               "Gordon-Implied Terminal EV/EBITDA",
                               "Exit-Implied Perpetual Growth (g)",
                               "Target Current EV/EBITDA"],
                "INR Crores / INR": [
                    f"{dcf_res['sum_pv_fcff_cr']:,.0f}",
                    f"{tv.get('terminal_fcff_cr', 0):,.0f}",
                    f"{tv['pv_tv_cr']:,.0f} ({tv['tv_pct_of_ev']:.1f}% of EV)",
                    f"{bridge['enterprise_value_cr']:,.0f}",
                    f"({bridge['total_debt_cr']:,.0f})",
                    f"{bridge['cash_investments_cr']:,.0f}",
                    f"({bridge['minority_interest_cr']:,.0f})",
                    f"{bridge['equity_value_cr']:,.0f}",
                    f"{bridge['shares_outstanding_cr']:.2f}",
                    f"₹{val['implied_share_price_gordon']:,.0f}",
                    f"₹{val['implied_share_price_exit']:,.0f}",
                    f"{g_imp_mult:.2f}x" if g_imp_mult is not None else "—",
                    f"{e_imp_g*100:.2f}%" if e_imp_g is not None else "—",
                    f"{tcs_curr_mult:.2f}x" if tcs_curr_mult is not None else "—",
                ],
            }
            st.dataframe(bridge_data, use_container_width=True, hide_index=True)

        with tab3:
            assumptions = dcf_res.get("assumptions", {})
            st.info(
                f"**Base Case Held Consistent Across Headline DCF, Both Tables & Football Field:** "
                f"DCF = **₹{val['implied_share_price_gordon']:,.0f}** | "
                f"WACC = **{w['wacc']*100:.2f}%** | "
                f"Terminal Growth (g) = **{tv['gordon_growth_rate']*100:.2f}%** | "
                f"5Y Rev Growth = **{assumptions.get('base_growth_rate', 0)*100:.1f}%** | "
                f"Target EBIT Margin = **{assumptions.get('target_ebit_margin', 0)*100:.1f}%** | "
                f"Green cells ≥ CMP (**₹{market['current_price_inr']:,.0f}**); blue border = Base Case."
            )

            st.subheader("Sensitivity Table 1: WACC (+/-2pt, step 0.5pt) vs Terminal Growth Rate")
            imp_w_txt = f"{implied_wacc_val*100:.2f}%" if implied_wacc_val is not None else "—"
            st.caption(
                f"Implied Share Price (whole INR) | Held constant: 5Y Rev Growth ({assumptions.get('growth_path', 'flat')}) = {assumptions.get('base_growth_rate', 0)*100:.1f}%, "
                f"EBIT Margin = {assumptions.get('target_ebit_margin', 0)*100:.1f}% | "
                f"Reverse DCF Implied WACC (where DCF = CMP ₹{market['current_price_inr']:,.0f}): **{imp_w_txt}**"
            )
            styled_wacc_g = _style_sensitivity_df(wacc_g_matrix, market["current_price_inr"])
            st.dataframe(styled_wacc_g, use_container_width=True)

            st.subheader("Sensitivity Table 2: Revenue Growth vs EBIT Margin")
            st.caption(
                f"Implied Share Price (whole INR) | Held constant: WACC = {w['wacc']*100:.2f}%, "
                f"Terminal Growth (g) = {tv['gordon_growth_rate']*100:.2f}%"
            )
            styled_gm = _style_sensitivity_df(gm_matrix, market["current_price_inr"])
            st.dataframe(styled_gm, use_container_width=True)

        with tab4:
            if comps_res.get("fx_conversions"):
                fx_text = " | ".join(
                    f"**{fx['ticker']}**: `{fx['fx_note']}`"
                    for fx in comps_res["fx_conversions"]
                )
                st.info(f"**FX Rates Applied for USD-Reporting Companies:** {fx_text}")

            for pw in comps_res.get("plausibility_warnings", []):
                st.warning(pw)

            st.subheader("Peer Group Selection & Audit Log")
            audit_df = [{
                "Tier": e.get("tier", "Primary"),
                "Status": e["status"],
                "Ticker": e["ticker"],
                "Company": e["company_name"],
                "Reason": e["reason"],
            } for e in audit]
            st.dataframe(audit_df, use_container_width=True, hide_index=True)

            st.subheader("Peer Multiples Table (FX-Normalised to INR)")
            multiples_display = comps_res["multiples_table"].fillna("—")
            st.dataframe(multiples_display, use_container_width=True)

            st.subheader("Implied Valuation Ranges from Comps (Min / Median / Max & n)")
            for mult, prices in comps_res["implied_prices"].items():
                n_cnt = prices.get("count", 0)
                if mult == "EV/Revenue":
                    st.markdown("**EV/Revenue (Reference Only — excluded from Valuation Summary headline because TCS's EBIT margin is well above the peer median)**")
                col1, col2, col3 = st.columns(3)
                col1.metric(f"{mult} — Min (n={n_cnt})", f"₹{prices.get('min', prices['p25']):,.0f}")
                col2.metric(f"{mult} — Median (n={n_cnt})", f"₹{prices['median']:,.0f}")
                col3.metric(f"{mult} — Max (n={n_cnt})", f"₹{prices.get('max', prices['p75']):,.0f}")
                feeding = comps_res.get("included_peers", {}).get(mult, {})
                feeding_str = ", ".join(f"{t}: {v:.2f}x" for t, v in feeding.items())
                st.caption(
                    f"Range: {prices['multiple_range']} | Applied to: {prices['metric_applied']} | "
                    f"{prices.get('iqr_note', '')} | Peers ({len(feeding)}): {feeding_str}"
                )

            st.subheader("Per-Multiple Inclusion & Exclusion Audit Log")
            mult_audit_df = [{
                "Multiple": r["multiple"],
                "Ticker": r["ticker"],
                "Company": r["company_name"],
                "Value": f"{r['value']:.2f}x" if r["value"] is not None else "—",
                "Status": r["status"],
                "Reason": r["reason"],
            } for r in comps_res.get("multiple_audit_log", [])]
            st.dataframe(mult_audit_df, use_container_width=True, hide_index=True)

        with tab5:
            st.subheader("Valuation Tear Sheet")
            tear_sheet = generate_valuation_summary(
                dcf_res, comps_res, cleaned, audit, config, sensitivity_result=wacc_g_matrix
            )
            st.markdown(tear_sheet)
            st.download_button(
                label="Download Tear Sheet (Markdown)",
                data=tear_sheet.encode("utf-8"),
                file_name=f"valulens_{ticker.replace('.', '_')}_tearsheet.md",
                mime="text/markdown",
            )

        with tab6:
            st.subheader("Annual Report PDF Extractor (Gemini)")
            st.caption(
                "Upload pages from the company's annual report to extract line items "
                "not available from Yahoo Finance (e.g. lease liabilities, contract liabilities). "
                "Uses Gemini Flash free tier — all values are cross-validated against API data."
            )

            env_key = os.environ.get("GEMINI_API_KEY", "")
            override_key = st.text_input(
                "Optional Gemini API Key Override (defaults to GEMINI_API_KEY env var)",
                type="password",
                help="Recommended: set GEMINI_API_KEY in your environment. Never stored to disk or logs.",
                value="",
            )
            gemini_key = override_key.strip() if override_key.strip() else env_key
            if env_key:
                st.caption("Using GEMINI_API_KEY from environment.")
            elif not gemini_key:
                st.info("Set the GEMINI_API_KEY environment variable (or enter an optional override above) to enable Gemini.")

            col_pdf, col_ai = st.columns(2)

            with col_pdf:
                st.markdown("#### PDF Line-Item Extraction")
                if not PDF_AVAILABLE:
                    st.warning("pdfplumber not installed. Run: `pip install pdfplumber`")
                else:
                    uploaded_pdf = st.file_uploader(
                        "Upload Annual Report PDF",
                        type=["pdf"],
                        help="Upload the relevant pages (e.g. Standalone P&L, Balance Sheet)",
                    )
                    page_range = st.text_input(
                        "Page numbers (comma-separated)",
                        value="",
                        help="e.g. 110,111,112,113 — leave blank for all pages (slow for large PDFs)",
                    )
                    fy_hint = st.text_input("Fiscal Year to extract", value="FY2026")

                    if st.button("Extract from PDF", disabled=not gemini_key) and uploaded_pdf:
                        # Save uploaded file temporarily
                        tmp_path = os.path.join("data", "uploaded_annual_report.pdf")
                        with open(tmp_path, "wb") as f:
                            f.write(uploaded_pdf.read())

                        pages = None
                        if page_range.strip():
                            try:
                                pages = [int(p.strip()) for p in page_range.split(",")]
                            except ValueError:
                                st.error("Invalid page numbers. Use comma-separated integers.")
                                pages = None

                        with st.spinner("Extracting text & calling Gemini..."):
                            try:
                                result = extract_and_validate(
                                    pdf_path=tmp_path,
                                    company_name=market.get("company_name", ticker),
                                    cleaned_data=cleaned,
                                    api_key=gemini_key,
                                    fiscal_year_hint=fy_hint,
                                    page_numbers=pages,
                                )

                                st.success(f"Extraction complete. Confidence: {result['extraction_confidence']}")
                                if result["extraction_notes"]:
                                    st.info(f"Gemini notes: {result['extraction_notes']}")

                                st.markdown("**Extracted & Validated Line Items:**")
                                items_table = []
                                for item_key, item_data in result["merged_items"].items():
                                    items_table.append({
                                        "Line Item": item_key,
                                        "Value (Cr)": f"{item_data['value']:,.1f}" if item_data["value"] else "—",
                                        "Source": item_data["source"],
                                        "Validated": "Yes" if item_data.get("validated") else ("—" if item_data.get("validated") is None else "No"),
                                    })
                                st.dataframe(items_table, use_container_width=True, hide_index=True)

                                st.markdown("**Validation Report:**")
                                for line in result["validation_report"]:
                                    if "[OK]" in line:
                                        st.success(line, icon="✅")
                                    elif "[WARN]" in line:
                                        st.warning(line, icon="⚠️")
                                    elif "[NEW]" in line:
                                        st.info(line, icon="🆕")
                                    else:
                                        st.write(line)
                            except Exception as e:
                                st.error(f"Extraction failed: {e}")

            with col_ai:
                st.markdown("#### AI Investment Commentary")
                st.caption(
                    "Generate an analyst-style commentary from the computed valuation numbers. "
                    "Gemini synthesises prose only — no financial math by AI."
                )
                if not GEMINI_AVAILABLE:
                    st.warning("google-generativeai not installed. Run: `pip install google-generativeai`")
                elif st.button("Generate Commentary", disabled=not gemini_key):
                    with st.spinner("Drafting commentary via Gemini..."):
                        try:
                            commentary = generate_commentary_from_numbers(
                                dcf_res, comps_res, cleaned, gemini_key,
                            )
                            st.markdown(commentary)
                            st.download_button(
                                label="Download Commentary",
                                data=commentary.encode("utf-8"),
                                file_name=f"valulens_{ticker.replace('.', '_')}_commentary.md",
                                mime="text/markdown",
                            )
                        except Exception as e:
                            st.error(f"Commentary generation failed: {e}")

    except Exception as e:
        st.error(f"Pipeline error: {e}")
        st.exception(e)
