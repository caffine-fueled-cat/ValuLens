"""
report.py - Football Field Chart & One-Page Valuation Tear Sheet
================================================================
Assembles a Plotly interactive football field chart with high-contrast dark
typography on a white background and generates a structured one-page valuation
summary combining DCF, comps, and 52-week market data.
"""

import logging
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


def _dcf_range_from_sensitivity(
    dcf_base: float,
    sensitivity_result: Optional[Union[pd.DataFrame, Dict[str, Any]]],
) -> Tuple[float, float, str]:
    """
    Extract Bear/Bull DCF range and range definition label from the full
    WACC x Terminal Growth sensitivity grid. Falls back to +/- 12% if absent.
    """
    grid = None
    if isinstance(sensitivity_result, pd.DataFrame):
        grid = sensitivity_result
    elif isinstance(sensitivity_result, dict):
        grid = sensitivity_result.get("wacc_g_matrix")

    if grid is not None and not grid.empty:
        vals = pd.to_numeric(grid.stack(), errors="coerce").dropna()
        if not vals.empty:
            range_desc = grid.attrs.get("range_description", "WACC +/-2pt, g +/-0.5pt")
            return (
                round(min(float(vals.min()), dcf_base), 0),
                round(max(float(vals.max()), dcf_base), 0),
                range_desc,
            )

    return round(dcf_base * 0.88, 0), round(dcf_base * 1.12, 0), "±12% fallback"


def _exit_multiple_price_range(
    dcf_result: Dict[str, Any],
    delta_mult: float = 1.5,
) -> Tuple[float, float, float]:
    """
    Vary the exit EV/EBITDA multiple itself by +/- `delta_mult` (default +/-1.5x)
    and return (low_price, base_price, high_price).
    """
    exit_chk = dcf_result.get("exit_multiple_check", {})
    bridge = dcf_result["ev_to_equity_bridge"]
    wacc = float(dcf_result["wacc_details"]["wacc"])
    n_years = len(dcf_result["forecast_df"])
    sum_pv_fcff = float(dcf_result["sum_pv_fcff_cr"])
    final_ebitda = float(exit_chk.get("final_ebitda_cr", 0.0))
    base_mult = float(exit_chk.get("multiple_value", 15.0))
    base_price = float(dcf_result["valuation_summary"]["implied_share_price_exit"])

    total_debt = float(bridge["total_debt_cr"])
    cash = float(bridge["cash_investments_cr"])
    minority = float(bridge["minority_interest_cr"])
    shares = float(bridge["shares_outstanding_cr"])

    if final_ebitda <= 0 or shares <= 0:
        return round(base_price, 0), round(base_price, 0), round(base_price, 0)

    def _price_for_mult(m: float) -> float:
        pv_tv = (final_ebitda * max(m, 0.5)) / ((1.0 + wacc) ** n_years)
        ev = sum_pv_fcff + pv_tv
        eq = ev - total_debt + cash - minority
        return round(eq / shares, 0)

    low_m = max(base_mult - delta_mult, 1.0)
    high_m = base_mult + delta_mult
    return _price_for_mult(low_m), round(base_price, 0), _price_for_mult(high_m)


def build_football_field(
    dcf_result: Dict[str, Any],
    comps_result: Dict[str, Any],
    cleaned_data: Dict[str, Any],
    sensitivity_result: Optional[Union[pd.DataFrame, Dict[str, Any]]] = None,
) -> go.Figure:
    """
    Build the interactive Plotly football field chart with explicit dark font
    colours on a white canvas so all titles, subtitles, ticks, and annotations
    remain crisp and readable regardless of theme.
    """
    current_price = float(cleaned_data["latest_market"].get("current_price_inr", 0.0))
    high_52w = float(cleaned_data["latest_market"].get("52w_high", current_price * 1.1))
    low_52w = float(cleaned_data["latest_market"].get("52w_low", current_price * 0.9))
    ticker = cleaned_data["ticker"]

    bars = []

    # 1. 52-Week Trading Range (market benchmark)
    bars.append({
        "label": "52-Week Market Range",
        "low": low_52w,
        "base": current_price,
        "high": high_52w,
        "color": "rgba(108, 117, 125, 0.72)",
        "category": "Market",
    })

    # 2. DCF Gordon Growth anchored to sensitivity grid
    dcf_base = float(dcf_result["valuation_summary"]["implied_share_price_gordon"])
    dcf_low, dcf_high, range_desc = _dcf_range_from_sensitivity(dcf_base, sensitivity_result)
    base_g = dcf_result["terminal_value"]["gordon_growth_rate"]

    bars.append({
        "label": f"DCF — Gordon Growth ({range_desc}; g={base_g*100:.2f}%)",
        "low": dcf_low,
        "base": round(dcf_base, 0),
        "high": dcf_high,
        "color": "rgba(13, 110, 253, 0.78)",
        "category": "DCF",
    })

    # 3. DCF Exit Multiple varied by +/- 1.5x EV/EBITDA
    exit_low, exit_base, exit_high = _exit_multiple_price_range(dcf_result, delta_mult=1.5)
    exit_mult_val = dcf_result.get("exit_multiple_check", {}).get("multiple_value", 0.0)
    bars.append({
        "label": f"DCF — Exit Multiple ({exit_mult_val:.1f}x +/-1.5x EV/EBITDA)",
        "low": exit_low,
        "base": exit_base,
        "high": exit_high,
        "color": "rgba(10, 88, 202, 0.72)",
        "category": "DCF",
    })

    # 4. Comps ranges: P/E and EV/EBITDA in green; EV/Revenue in grey as reference only
    implied = comps_result.get("implied_prices", {})
    comp_colors = {
        "P/E": "rgba(25, 135, 84, 0.78)",
        "EV/EBITDA": "rgba(32, 160, 96, 0.72)",
        "EV/Revenue": "rgba(134, 142, 150, 0.55)",  # grey: reference only
    }
    for mult_name in ["P/E", "EV/EBITDA", "EV/Revenue"]:
        prices = implied.get(mult_name)
        if not prices:
            continue
        n_peers = prices.get("count", 0)
        low_val = prices.get("min", prices.get("p25", 0.0)) if n_peers < 5 else prices.get("p25", 0.0)
        med = prices.get("median", 0.0)
        high_val = prices.get("max", prices.get("p75", 0.0)) if n_peers < 5 else prices.get("p75", 0.0)
        if high_val >= low_val > 0:
            suffix = " — reference only" if mult_name == "EV/Revenue" else ""
            bars.append({
                "label": f"Comps — {mult_name}{suffix} ({prices.get('multiple_range', '')})",
                "low": low_val,
                "base": med,
                "high": high_val,
                "color": comp_colors.get(mult_name, "rgba(25, 135, 84, 0.72)"),
                "category": "Comps",
            })

    fig = go.Figure()
    for bar in bars:
        width = max(bar["high"] - bar["low"], 1.0)
        fig.add_trace(go.Bar(
            x=[width],
            y=[bar["label"]],
            base=[bar["low"]],
            orientation="h",
            marker=dict(color=bar["color"], line=dict(color="#ffffff", width=1)),
            name=bar["label"],
            hovertemplate=(
                f"<b>{bar['label']}</b><br>"
                f"Low: INR {bar['low']:,.0f}<br>"
                f"Base / Median: INR {bar['base']:,.0f}<br>"
                f"High: INR {bar['high']:,.0f}<extra></extra>"
            ),
            showlegend=False,
        ))

        fig.add_trace(go.Scatter(
            x=[bar["base"]],
            y=[bar["label"]],
            mode="markers",
            marker=dict(
                color="#ffffff",
                size=10,
                symbol="diamond",
                line=dict(color="#111827", width=2),
            ),
            hovertemplate=f"Base / Median: INR {bar['base']:,.0f}<extra></extra>",
            showlegend=False,
        ))

    implied_wacc = dcf_result["valuation_summary"].get("implied_wacc")
    model_wacc = dcf_result["wacc_details"]["wacc"]
    cmp_label = (
        f" CMP: INR {current_price:,.0f} (Implied WACC: {implied_wacc*100:.2f}%)"
        if implied_wacc is not None
        else f" CMP: INR {current_price:,.0f}"
    )

    fig.add_vline(
        x=current_price,
        line=dict(color="#dc2626", width=2.5, dash="dash"),
        annotation_text=cmp_label,
        annotation_position="top right",
        annotation=dict(
            font=dict(color="#b91c1c", size=12),
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor="#dc2626",
            borderwidth=1,
        ),
    )

    sub_text = (
        f"DCF, Trading Comps & 52-Week Range | CMP: INR {current_price:,.0f} | "
        f"Model WACC: {model_wacc*100:.2f}% | "
        + (f"Reverse DCF Implied WACC: {implied_wacc*100:.2f}%" if implied_wacc is not None else "Implied WACC: N/A")
    )

    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=(
                f"<b>ValuLens Football Field — {ticker}</b><br>"
                f"<span style='font-size:12px;color:#374151'>{sub_text}</span>"
            ),
            x=0.5,
            font=dict(color="#111827", size=18),
        ),
        xaxis=dict(
            title=dict(text="Implied Share Price (INR)", font=dict(color="#111827", size=13)),
            tickfont=dict(color="#111827", size=11),
            showgrid=True,
            gridcolor="rgba(156, 163, 175, 0.35)",
            zeroline=False,
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=False,
            tickfont=dict(color="#111827", size=12),
        ),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
        height=430 + len(bars) * 30,
        margin=dict(l=340, r=90, t=105, b=60),
        barmode="overlay",
        font=dict(family="Inter, Arial, sans-serif", size=12, color="#111827"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#111827", size=11),
        ),
    )

    return fig


def _compute_sensitivity_risk_note(
    dcf_result: Dict[str, Any],
    sensitivity_result: Optional[Union[pd.DataFrame, Dict[str, Any]]],
) -> str:
    """Compute exact impact of g -50 bps and WACC +50 bps from sensitivity grid."""
    base_price = float(dcf_result["valuation_summary"]["implied_share_price_gordon"])
    grid = None
    if isinstance(sensitivity_result, pd.DataFrame):
        grid = sensitivity_result
    elif isinstance(sensitivity_result, dict):
        grid = sensitivity_result.get("wacc_g_matrix")

    if grid is not None and not grid.empty and base_price > 0:
        base_row = grid.attrs.get("base_row")
        base_col = grid.attrs.get("base_col")
        if base_row in grid.index and base_col in grid.columns:
            r_idx = list(grid.index).index(base_row)
            c_idx = list(grid.columns).index(base_col)
            parts = []
            if c_idx - 2 >= 0 and pd.notnull(grid.iloc[r_idx, c_idx - 2]):
                g_down = float(grid.iloc[r_idx, c_idx - 2])
                pct = (g_down / base_price - 1.0) * 100.0
                parts.append(f"a 50 bps lower terminal growth rate lowers DCF value to INR {g_down:,.0f} ({pct:+.1f}%)")
            if r_idx + 1 < grid.shape[0] and pd.notnull(grid.iloc[r_idx + 1, c_idx]):
                w_up = float(grid.iloc[r_idx + 1, c_idx])
                pct = (w_up / base_price - 1.0) * 100.0
                parts.append(f"a 50 bps higher WACC lowers it to INR {w_up:,.0f} ({pct:+.1f}%)")
            if parts:
                return "; ".join(parts) + "."

    return "terminal value sensitivity is material relative to small shifts in WACC or terminal growth."


def generate_valuation_summary(
    dcf_result: Dict[str, Any],
    comps_result: Dict[str, Any],
    cleaned_data: Dict[str, Any],
    audit_log: list,
    config: Dict[str, Any],
    sensitivity_result: Optional[Union[pd.DataFrame, Dict[str, Any]]] = None,
) -> str:
    """
    Generate a structured one-page valuation summary as a rich Markdown string.
    """
    market = cleaned_data["latest_market"]
    checks = cleaned_data["accounting_checks"]
    summary_df = cleaned_data["summary_df"]
    macro = config.get("macro", {})

    w = dcf_result["wacc_details"]
    tv = dcf_result["terminal_value"]
    exit_chk = dcf_result["exit_multiple_check"]
    bridge = dcf_result["ev_to_equity_bridge"]
    val = dcf_result["valuation_summary"]
    assumptions = dcf_result.get("assumptions", {})
    implied = comps_result.get("implied_prices", {})

    # Comps range summary (all 3 multiples; EV/Revenue clearly marked reference only)
    comps_ranges = []
    for mult in ["P/E", "EV/EBITDA", "EV/Revenue"]:
        prices = implied.get(mult)
        if not prices:
            continue
        p_min = prices.get("min", prices.get("p25", 0))
        p_max = prices.get("max", prices.get("p75", 0))
        med = prices.get("median", 0)
        n_cnt = prices.get("count", 0)
        if p_max >= p_min > 0:
            ref_tag = " *(reference only; TCS EBIT margin well above peer median)*" if mult == "EV/Revenue" else ""
            comps_ranges.append(
                f"- **{mult}**{ref_tag} ({prices.get('min_max_range', prices.get('multiple_range', ''))}, n={n_cnt}): "
                f"Min INR {p_min:,.0f} | Median **INR {med:,.0f}** | Max INR {p_max:,.0f} "
                f"— *{prices.get('iqr_note', '')}*"
            )

    fx_lines = [
        f"- **{fx['ticker']}** ({fx['company_name']}): `{fx['fx_note']}` (Statements: {fx['statement_currency']})"
        for fx in comps_result.get("fx_conversions", [])
    ]
    plaus_lines = [f"- {w_msg}" for w_msg in comps_result.get("plausibility_warnings", [])]

    peer_names = [e["company_name"] for e in audit_log if e.get("status") == "INCLUDED"]

    latest_rev = float(summary_df["Revenue (Cr)"].iloc[-1])
    latest_ebit_margin = float(summary_df["EBIT Margin (%)"].iloc[-1])
    forecast_df = dcf_result.get("forecast_df")
    forecast_growth = (
        float(forecast_df["YoY Growth (%)"].mean())
        if forecast_df is not None and not forecast_df.empty
        else float(summary_df["Revenue (Cr)"].pct_change().dropna().mean() * 100.0)
    )
    forecast_ebit_margin = (
        float(forecast_df["EBIT Margin (%)"].mean())
        if forecast_df is not None and not forecast_df.empty
        else latest_ebit_margin
    )
    w_inputs = w.get("inputs", {})
    reg_beta = assumptions.get("regression_beta_5y")
    if "beta" in w_inputs:
        if assumptions.get("beta_source") == "assumption":
            beta_str = f"{w_inputs['beta']:.2f} (assumption; 5Y NIFTY regression ref: {reg_beta:.3f})" if reg_beta else f"{w_inputs['beta']:.2f} (assumption)"
        else:
            beta_str = f"{w_inputs['beta']:.3f} (computed 5Y NIFTY 50 regression)"
    else:
        beta_str = "N/A (WACC Overridden)"

    mkt_cap_cr = market.get("market_cap_cr") or 0.0
    net_cash_str = (
        f"net cash of **INR {-checks['net_debt_cr']:,.0f} Cr**"
        if checks.get("is_net_cash_positive")
        else f"net debt of **INR {checks.get('net_debt_cr', 0):,.0f} Cr**"
    )

    dcf_low, dcf_high, dcf_range_label = _dcf_range_from_sensitivity(val["implied_share_price_gordon"], sensitivity_result)
    exit_low, exit_base, exit_high = _exit_multiple_price_range(dcf_result, delta_mult=1.5)
    sens_risk_note = _compute_sensitivity_risk_note(dcf_result, sensitivity_result)

    g_imp_mult = tv.get("gordon_implied_exit_ebitda")
    e_imp_g = exit_chk.get("exit_implied_perpetual_g")
    tcs_curr_mult = exit_chk.get("target_current_ev_ebitda")

    md = f"""
# ValuLens Valuation Tear Sheet
## {market.get('company_name', market['ticker'])} ({market['ticker']})
**Sector:** {market.get('sector', 'N/A')} | **Industry:** {market.get('industry', 'N/A')} | **Market Cap:** INR {mkt_cap_cr:,.0f} Cr

---

## Business Snapshot
{market.get('company_name', market['ticker'])} operates in the **{market.get('industry', 'N/A')}** industry
({market.get('sector', 'N/A')} sector). Latest fiscal year revenue stands at **INR {latest_rev:,.0f} Cr**
with an operating (EBIT) margin of **{latest_ebit_margin:.1f}%** and {net_cash_str}.

---

## Key Assumptions

| Parameter | Value | Rationale |
|:---|:---:|:---|
| Risk-Free Rate (Rf) | {macro.get('risk_free_rate', 0)*100:.2f}% | 10-Year India G-Sec benchmark (RBI) |
| Equity Risk Premium | {macro.get('equity_risk_premium', 0)*100:.2f}% | Damodaran India ERP (Jan 2026) |
| Market Beta (NIFTY 50) | {beta_str} | Domestic market risk vs `^NSEI` |
| Cost of Equity (Ke) | {w['cost_of_equity']*100:.2f}% | Rf + Beta × ERP |
| After-tax Cost of Debt | {w['cost_of_debt_aftertax']*100:.2f}% | {w.get('kd_source_note', 'Interest/Debt × (1–t)')} |
| **WACC** | **{w['wacc']*100:.2f}%** | **We×Ke + Wd×Kd(1–t)** |
| Revenue Growth ({assumptions.get('growth_path', 'flat')}) | ~{forecast_growth:.1f}% avg | DCF 5-year revenue growth path |
| Target EBIT Margin | {forecast_ebit_margin:.1f}% | DCF operating margin assumption |
| NWC Method ({assumptions.get('nwc_method', 'incremental_historic')}) | {assumptions.get('incremental_nwc_ratio', 0)*100:.2f}% | {assumptions.get('nwc_formula_note', '')} |
| Terminal Capex / D&A | {assumptions.get('terminal_capex_to_da', 1.0):.2f}x | Normalised terminal year replacement |
| Terminal Growth Rate (g) | {macro.get('terminal_growth_rate', 0)*100:.2f}% | Below India long-run nominal GDP growth |
| Marginal Tax Rate | {macro.get('marginal_tax_rate', 0)*100:.2f}% | Section 115BAA corporate tax rate |

---

## DCF Valuation

| Line Item | INR Crores |
|:---|---:|
| Sum of PV(FCFF), Years 1–5 | {dcf_result['sum_pv_fcff_cr']:,.0f} |
| Normalised Terminal Year FCFF | {tv.get('terminal_fcff_cr', 0):,.0f} |
| PV of Terminal Value | {tv['pv_tv_cr']:,.0f} |
| **Enterprise Value (EV)** | **{bridge['enterprise_value_cr']:,.0f}** |
| Less: Total Debt (Lease Liabilities) | ({bridge['total_debt_cr']:,.0f}) |
| Plus: Cash & Short-Term Investments | {bridge['cash_investments_cr']:,.0f} |
| Less: Minority Interest | ({bridge['minority_interest_cr']:,.0f}) |
| **Equity Value** | **{bridge['equity_value_cr']:,.0f}** |
| Diluted Shares (Cr) | {bridge['shares_outstanding_cr']:.2f} |
| **DCF Implied Price (Gordon)** | **INR {val['implied_share_price_gordon']:,.0f}** |
| DCF Implied Price (Exit Mult: {exit_chk['multiple_value']:.2f}x) | INR {val['implied_share_price_exit']:,.0f} |
| Gordon-Implied Terminal EV/EBITDA | {f"{g_imp_mult:.2f}x" if g_imp_mult is not None else "N/A"} |
| Exit-Implied Perpetual Growth (g) | {f"{e_imp_g*100:.2f}%" if e_imp_g is not None else "N/A"} |
| Target Current EV/EBITDA | {f"{tcs_curr_mult:.2f}x" if tcs_curr_mult is not None else "N/A"} |
| **Reverse DCF Implied WACC** | **{f"{val['implied_wacc']*100:.2f}%" if val.get('implied_wacc') else 'N/A'}** |
| **Model Assessment** | **{val.get('verdict_detail', val.get('verdict', 'N/A'))}** |

> Terminal Value = **{tv['tv_pct_of_ev']:.1f}% of EV**{'  ⚠️ Exceeds 75% threshold — high sensitivity to terminal assumptions.' if tv['tv_warning'] else ' — within acceptable range.'}
{('> ' + exit_chk['dcf_divergence_message']) if exit_chk.get('dcf_divergence_warning') else ''}

---

## Comparable Companies Valuation

**Selected Peers ({len(peer_names)}):** {', '.join(peer_names)}

{chr(10).join(comps_ranges) if comps_ranges else 'No valid comps ranges derived.'}

{('**FX Conversions Applied:**' + chr(10) + chr(10).join(fx_lines) + chr(10)) if fx_lines else ''}
{('**Plausibility Warnings:**' + chr(10) + chr(10).join(plaus_lines) + chr(10)) if plaus_lines else ''}
---

## Valuation Summary (Headline Excludes EV/Revenue Reference)

| Method | Min / Bear | Base / Median | Max / Bull |
|:---|---:|---:|---:|
| DCF — Gordon Growth ({dcf_range_label}) | INR {dcf_low:,.0f} | **INR {val['implied_share_price_gordon']:,.0f}** | INR {dcf_high:,.0f} |
| DCF — Exit Multiple ({exit_chk['multiple_value']:.1f}x ±1.5x) | INR {exit_low:,.0f} | **INR {exit_base:,.0f}** | INR {exit_high:,.0f} |
{''.join([f"| Comps — {k} (n={v.get('count', 0)}) | INR {v.get('min', v['p25']):,.0f} | **INR {v['median']:,.0f}** | INR {v.get('max', v['p75']):,.0f} |{chr(10)}" for k, v in implied.items() if k in ('P/E', 'EV/EBITDA') and v.get('min', v['p25']) > 0])}
| **Current Market Price** | | **INR {val['current_market_price']:,.0f}** | |
| **DCF vs. Market** | | **{val['upside_downside_pct']:+.1f}% ({val.get('verdict', '')})** | |
| **Reverse DCF Implied WACC** | | **{f"{val['implied_wacc']*100:.2f}%" if val.get('implied_wacc') else 'N/A'} (Model: {w['wacc']*100:.2f}%)** | |

---

## Key Investment Risks
1. **Macro & Client Spending:** A global slowdown or reduction in enterprise discretionary IT budgets directly impacts order intake.
2. **Currency Risk (Qualitative Assumption):** Export-oriented Indian IT firms carry significant USD/EUR revenue exposure; INR appreciation compresses realised rupee margins.
3. **AI & Pricing Model Shift:** Generative AI may compress traditional time-and-materials application development and testing revenue.
4. **Attrition & Wage Inflation:** Sustaining operating margins near {latest_ebit_margin:.1f}% requires continuous pyramid and utilisation discipline.
5. **Terminal Value Sensitivity:** PV(TV) represents {tv['tv_pct_of_ev']:.1f}% of EV — {sens_risk_note}
6. **Peer Multiple Dispersion:** Comps reflect current market sentiment across the selected peer set ({', '.join(peer_names)}).

---
*Generated by ValuLens | Data Source: Yahoo Finance (yfinance) | Methodology: FCFF DCF + Trading Comps*
"""
    return md


if __name__ == "__main__":
    import yaml
    from src.clean import clean_financials
    from src.comps import compute_comps_valuation
    from src.dcf import run_dcf_valuation
    from src.fetch import fetch_financial_data
    from src.peers import select_peers
    from src.sensitivity import generate_wacc_terminal_growth_matrix

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw = fetch_financial_data("TCS.NS")
    cleaned = clean_financials(raw)
    peers_df, audit = select_peers(
        target_ticker="TCS.NS",
        config=config,
        n_peers=config["comps"].get("max_peers", 7),
    )
    comps_res = compute_comps_valuation(peers_df, "TCS.NS", cleaned)
    peer_median_ev_ebitda = comps_res["multiples_stats"]["EV/EBITDA"]["median"]

    dcf_res = run_dcf_valuation(
        cleaned,
        config,
        beta_override=0.80,
        exit_multiple_override=peer_median_ev_ebitda,
    )
    wacc_g_matrix = generate_wacc_terminal_growth_matrix(cleaned, config, dcf_res)

    fig = build_football_field(dcf_res, comps_res, cleaned, sensitivity_result=wacc_g_matrix)
    out_path = "data/football_field_TCS.html"
    fig.write_html(out_path)
    print(f"\n[+] Football field chart saved -> {out_path}")

    tear_sheet = generate_valuation_summary(
        dcf_res, comps_res, cleaned, audit, config, sensitivity_result=wacc_g_matrix
    )
    ts_path = "data/tearsheet_TCS.md"
    with open(ts_path, "w", encoding="utf-8") as f:
        f.write(tear_sheet)
    print(f"[+] Valuation tear sheet saved -> {ts_path}")
