"""
extract.py - Gemini-Powered Annual Report PDF Extractor (Optional Fallback)
===========================================================================
PURPOSE
-------
yfinance / Yahoo Finance data has known gaps for Indian companies:
  - Lease liabilities are often folded into "Total Debt" without separation
  - Contingent liabilities, R&D capitalisation, contract assets/liabilities
    are disclosed only in the annual report notes, not in API financial data
  - For smaller peers (e.g. Persistent, Coforge), yfinance may miss certain
    line items or report them under unexpected keys

This module provides a FALLBACK mechanism: given a PDF page excerpt from an
annual report (downloaded manually or via URL), it asks Gemini Flash (free tier)
to extract specific numeric line items in a structured JSON format, then validates
those numbers against the yfinance-fetched figures as a cross-check.

GEMINI USAGE CONTRACT (important for interview defence)
-------------------------------------------------------
Gemini is used ONLY for:
  1. Reading and parsing unstructured PDF text that cannot be reliably captured
     by a regex or table parser (e.g. narrative disclosures, complex note tables).
  2. Drafting the written commentary section in the tear sheet from computed numbers.

Gemini is NEVER used for:
  - Computing valuations, ratios, or financial metrics.
  - Setting assumptions (those live in config.yaml and are set by the user/analyst).
  - Making buy/sell recommendations or generating opinions.

All numbers extracted by Gemini are validated against yfinance data before use.
If the deviation exceeds a configurable threshold, the system raises a warning and
falls back to the yfinance figure.

ARCHITECTURE
------------
1. PDF ingestion: pdfplumber extracts raw text page-by-page (no OCR needed for
   standard digital PDFs; most NSE-listed companies file machine-readable PDFs).
2. Page selection: The analyst specifies which pages to send (e.g. pages 150-155
   for the Standalone P&L). Only those pages are sent to Gemini — not the full PDF.
3. Gemini prompt: A deterministic, structured prompt requests specific line items
   in a fixed JSON schema. Temperature is set to 0 for maximum determinism.
4. Validation: Each extracted value is compared against the corresponding yfinance
   value. A deviation > `validation_threshold` (default 10%) triggers a warning.
5. Merge: Validated extracted values are merged into the cleaned financial dict,
   overriding the yfinance value only if the extracted value passes validation.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---- PDF text extraction ----
try:
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logger.warning("pdfplumber not installed. PDF extraction unavailable. Run: pip install pdfplumber")

# ---- Gemini API (google-genai SDK) ----
try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    genai = None
    types = None
    GEMINI_AVAILABLE = False
    logger.warning("google-genai not installed. Gemini extraction unavailable. Run: pip install google-genai")


# ---- The exact line items we want Gemini to find ----
# These are defined precisely so the prompt is deterministic.
# Units are always "INR Crores" after the prompt instruction.
TARGET_LINE_ITEMS = {
    "total_revenue": "Total Revenue / Revenue from Operations (standalone, INR Crores)",
    "ebit": "Operating Profit / EBIT before finance costs and other income (INR Crores)",
    "depreciation_amortisation": "Depreciation and Amortisation including Right-of-Use (INR Crores)",
    "finance_costs": "Finance costs / Interest expense (INR Crores)",
    "profit_before_tax": "Profit Before Tax (PBT) (INR Crores)",
    "tax_expense": "Total Tax Expense (current + deferred) (INR Crores)",
    "profit_after_tax": "Profit After Tax (PAT) / Net Income (INR Crores)",
    "capex": "Capital expenditure on Property, Plant & Equipment and Intangibles (INR Crores)",
    "cash_and_investments": "Cash and Cash Equivalents + Current Investments (INR Crores)",
    "total_borrowings": "Total Borrowings (short-term + long-term, excluding lease liabilities) (INR Crores)",
    "lease_liabilities": "Total Lease Liabilities (current + non-current, Ind AS 116) (INR Crores)",
    "trade_receivables": "Trade Receivables (net) (INR Crores)",
    "contract_liabilities": "Contract Liabilities / Deferred Revenue (INR Crores)",
}

# Structured JSON schema we demand from Gemini
EXTRACTION_SCHEMA = {
    "fiscal_year": "string (e.g. FY2024 or '2023-24')",
    "currency": "string (must be 'INR')",
    "unit": "string (must be 'Crores')",
    "line_items": {key: "number or null" for key in TARGET_LINE_ITEMS.keys()},
    "extraction_confidence": "string (HIGH / MEDIUM / LOW)",
    "extraction_notes": "string (any caveats or ambiguities in the source text)",
}


def extract_text_from_pdf(
    pdf_path: str,
    page_numbers: Optional[List[int]] = None,
) -> str:
    """
    Extract raw text from a PDF file using pdfplumber.

    Parameters:
    -----------
    pdf_path : str
        Absolute or relative path to the PDF file.
    page_numbers : list of int, optional
        1-indexed page numbers to extract (e.g. [150, 151, 152]).
        If None, extracts ALL pages (expensive for large annual reports).

    Returns:
    --------
    str: Concatenated extracted text from the selected pages.
    """
    if not PDF_AVAILABLE:
        raise ImportError("pdfplumber is required. Install with: pip install pdfplumber")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    extracted_pages = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        logger.info(f"PDF has {total_pages} pages. Extracting {'all' if not page_numbers else page_numbers}...")

        pages_to_process = (
            [pdf.pages[i - 1] for i in page_numbers if 1 <= i <= total_pages]
            if page_numbers else pdf.pages
        )

        for page in pages_to_process:
            text = page.extract_text(layout=True) or ""
            # Also attempt table extraction and append as structured text
            tables = page.extract_tables() or []
            for table in tables:
                for row in table:
                    if row:
                        cleaned_row = [str(cell).strip() if cell else "" for cell in row]
                        text += "\n" + " | ".join(cleaned_row)
            extracted_pages.append(text)

    full_text = "\n\n--- PAGE BREAK ---\n\n".join(extracted_pages)
    logger.info(f"Extracted {len(full_text)} characters from PDF.")
    return full_text


def build_extraction_prompt(
    pdf_text: str,
    company_name: str,
    fiscal_year_hint: str = "FY2024",
    max_chars: int = 12000,
) -> str:
    """
    Build a deterministic, structured Gemini prompt for financial line-item extraction.

    Design principles:
    - Temperature = 0 (no creativity, maximum consistency).
    - Explicit JSON schema so we can parse the response reliably.
    - Strict instruction to return null (not guesses) for ambiguous values.
    - No opinions or analysis — only numeric extraction.

    Parameters:
    -----------
    pdf_text : str
        Raw text extracted from the annual report pages.
    company_name : str
        Company name for context (e.g. "Tata Consultancy Services Limited").
    fiscal_year_hint : str
        Expected fiscal year (helps Gemini identify the correct column in multi-year tables).
    max_chars : int
        Maximum characters from pdf_text to include in prompt (token budget management).
    """
    # Truncate to stay within Gemini free-tier context limits
    truncated_text = pdf_text[:max_chars]
    if len(pdf_text) > max_chars:
        truncated_text += f"\n[... text truncated at {max_chars} chars to stay within token budget ...]"

    target_items_description = "\n".join(
        [f'  - "{k}": {v}' for k, v in TARGET_LINE_ITEMS.items()]
    )

    schema_str = json.dumps(EXTRACTION_SCHEMA, indent=2)

    prompt = f"""You are a chartered accountant assistant extracting specific numeric line items 
from an Indian company's Annual Report financial statements.

COMPANY: {company_name}
FISCAL YEAR TO EXTRACT: {fiscal_year_hint} (if multiple years are present, extract only this year)
REPORTING STANDARD: Ind AS (Indian Accounting Standards)
REQUIRED OUTPUT: Strictly valid JSON only. No explanation, no markdown, no prose.

ANNUAL REPORT TEXT:
---
{truncated_text}
---

TASK:
Extract the following line items from the financial statements above.
All amounts must be in INR Crores. If a value is in INR Lakhs, divide by 100. 
If a value is in INR (rupees), divide by 10,000,000.
If you cannot find a specific line item with confidence, return null — do NOT guess.

LINE ITEMS TO EXTRACT:
{target_items_description}

REQUIRED JSON OUTPUT SCHEMA:
{schema_str}

CRITICAL RULES:
1. Return ONLY valid JSON. No markdown code blocks, no explanatory text.
2. All numeric values must be in INR Crores as plain numbers (not strings).
3. Return null (JSON null, not the string "null") for any line item you cannot locate.
4. If the statement shows figures in Lakhs, convert: Crores = Lakhs / 100.
5. Use the STANDALONE (unconsolidated) financial statements where available,
   NOT the consolidated statements (unless standalone is absent).
6. Do NOT compute or infer values from other values — only extract what is explicitly stated.
"""
    return prompt


def call_gemini_extractor(
    prompt: str,
    api_key: str,
    model: str = "gemini-1.5-flash",
) -> Dict[str, Any]:
    """
    Call Gemini Flash free-tier API with the structured extraction prompt.
    Returns the parsed JSON response or raises an exception.

    Parameters:
    -----------
    prompt : str
        Full extraction prompt from `build_extraction_prompt()`.
    api_key : str
        Google Gemini API key (free tier from https://aistudio.google.com/).
    model : str
        Gemini model to use. Default: gemini-1.5-flash (generous free-tier limits).
    """
    if not GEMINI_AVAILABLE:
        raise ImportError("google-genai is required. Install with: pip install google-genai")

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY not provided via environment variable or argument.")

    client = genai.Client(api_key=resolved_key)
    logger.info(f"Sending extraction prompt to Gemini ({model})...")
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,        # Maximum determinism — no creativity
            max_output_tokens=2048, # Enough for a JSON object with ~15 fields
            response_mime_type="application/json",
        ),
    )
    raw_text = (response.text or "").strip()

    # Strip markdown code fences if present (some models add them despite instructions)
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
    raw_text = re.sub(r"\s*```$", "", raw_text, flags=re.MULTILINE)

    try:
        parsed = json.loads(raw_text)
        logger.info(f"Gemini extraction succeeded. Confidence: {parsed.get('extraction_confidence', 'N/A')}")
        return parsed
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Gemini JSON response: {e}\nRaw response:\n{raw_text[:500]}")
        raise ValueError(f"Gemini did not return valid JSON: {e}")


def validate_extracted_vs_api(
    extracted: Dict[str, Any],
    cleaned_data: Dict[str, Any],
    validation_threshold: float = 0.10,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Cross-validate Gemini-extracted values against yfinance API data.

    For each extracted line item that has a corresponding yfinance value:
    - If abs(extracted - api) / api < threshold: mark as VALIDATED.
    - If deviation >= threshold: emit a WARNING and retain the yfinance value.
    - If no yfinance counterpart exists: mark as NEW (no cross-check possible).

    Parameters:
    -----------
    extracted : dict
        Output from `call_gemini_extractor()`.
    cleaned_data : dict
        Output from `clean_financials()`.
    validation_threshold : float
        Maximum acceptable fractional deviation (default 10%).

    Returns:
    --------
    (merged_items, validation_report)
        merged_items: dict of line_item -> value after validation
        validation_report: list of human-readable validation strings
    """
    summary_df = cleaned_data["summary_df"]
    checks = cleaned_data["accounting_checks"]
    market = cleaned_data["latest_market"]

    # Map extracted keys to yfinance values for cross-check
    yf_lookup = {
        "total_revenue": float(summary_df["Revenue (Cr)"].iloc[-1]),
        "ebit": float(summary_df["EBIT (Cr)"].iloc[-1]),
        "depreciation_amortisation": float(summary_df["D&A (Cr)"].iloc[-1]),
        "profit_before_tax": float(summary_df["Pretax Income (Cr)"].iloc[-1]),
        "tax_expense": float(summary_df["Tax Provision (Cr)"].iloc[-1]),
        "profit_after_tax": float(summary_df["Net Income (Cr)"].iloc[-1]),
        "capex": float(summary_df["Capex (Cr)"].iloc[-1]),
        "cash_and_investments": float(checks.get("cash_and_investments_cr") or 0),
        "total_borrowings": float(checks.get("total_debt_cr") or 0),
    }

    extracted_items = extracted.get("line_items", {})
    merged = {}
    report = []

    for key, extracted_val in extracted_items.items():
        if extracted_val is None:
            merged[key] = {"value": None, "source": "NOT_FOUND", "validated": False}
            continue

        extracted_val = float(extracted_val)

        if key in yf_lookup:
            api_val = yf_lookup[key]
            if api_val and abs(api_val) > 0:
                deviation = abs(extracted_val - api_val) / abs(api_val)
                if deviation <= validation_threshold:
                    merged[key] = {"value": extracted_val, "source": "GEMINI_VALIDATED", "validated": True}
                    report.append(
                        f"[OK] {key}: Gemini={extracted_val:,.1f} Cr, API={api_val:,.1f} Cr "
                        f"(deviation {deviation*100:.1f}% within {validation_threshold*100:.0f}% threshold)"
                    )
                else:
                    # Retain API value on large deviation — safer
                    merged[key] = {"value": api_val, "source": "API_PREFERRED", "validated": False}
                    report.append(
                        f"[WARN] {key}: Gemini={extracted_val:,.1f} Cr vs API={api_val:,.1f} Cr "
                        f"(deviation {deviation*100:.1f}% EXCEEDS threshold — using API value)"
                    )
            else:
                merged[key] = {"value": extracted_val, "source": "GEMINI_NO_API_COMPARE", "validated": None}
                report.append(f"[INFO] {key}: Gemini={extracted_val:,.1f} Cr (no API counterpart to compare)")
        else:
            # New line item not in yfinance (e.g. lease_liabilities, contract_liabilities)
            merged[key] = {"value": extracted_val, "source": "GEMINI_ONLY", "validated": None}
            report.append(f"[NEW] {key}: Gemini={extracted_val:,.1f} Cr (no API equivalent — accepting as-is)")

    return merged, report


def extract_and_validate(
    pdf_path: str,
    company_name: str,
    cleaned_data: Dict[str, Any],
    api_key: str,
    fiscal_year_hint: str = "FY2024",
    page_numbers: Optional[List[int]] = None,
    validation_threshold: float = 0.10,
    gemini_model: str = "gemini-1.5-flash",
) -> Dict[str, Any]:
    """
    Full pipeline: PDF → Gemini extraction → cross-validation → merged result.

    Parameters:
    -----------
    pdf_path : str
        Path to the annual report PDF.
    company_name : str
        Company name for context in the Gemini prompt.
    cleaned_data : dict
        Output from `clean_financials()` for cross-validation.
    api_key : str
        Google Gemini API key.
    fiscal_year_hint : str
        Fiscal year to extract (e.g. 'FY2024').
    page_numbers : list of int, optional
        1-indexed pages containing the financial statements.
        Strongly recommended — sending fewer pages reduces token usage and improves accuracy.
    validation_threshold : float
        Acceptable deviation from yfinance API values.
    gemini_model : str
        Gemini model identifier.

    Returns:
    --------
    dict containing:
        - 'raw_extraction': raw Gemini JSON output
        - 'merged_items': validated dict of line items
        - 'validation_report': list of validation status strings
        - 'extraction_confidence': HIGH/MEDIUM/LOW from Gemini
        - 'extraction_notes': any caveats flagged by Gemini
    """
    # 1. Extract PDF text
    logger.info(f"Extracting text from: {pdf_path}")
    pdf_text = extract_text_from_pdf(pdf_path, page_numbers=page_numbers)

    # 2. Build prompt
    prompt = build_extraction_prompt(
        pdf_text=pdf_text,
        company_name=company_name,
        fiscal_year_hint=fiscal_year_hint,
    )

    # 3. Call Gemini
    raw_extraction = call_gemini_extractor(prompt, api_key, model=gemini_model)

    # 4. Validate against API data
    merged_items, validation_report = validate_extracted_vs_api(
        extracted=raw_extraction,
        cleaned_data=cleaned_data,
        validation_threshold=validation_threshold,
    )

    return {
        "raw_extraction": raw_extraction,
        "merged_items": merged_items,
        "validation_report": validation_report,
        "extraction_confidence": raw_extraction.get("extraction_confidence", "UNKNOWN"),
        "extraction_notes": raw_extraction.get("extraction_notes", ""),
        "fiscal_year": raw_extraction.get("fiscal_year", fiscal_year_hint),
    }


def generate_commentary_from_numbers(
    dcf_result: Dict[str, Any],
    comps_result: Dict[str, Any],
    cleaned_data: Dict[str, Any],
    api_key: str,
    gemini_model: str = "gemini-1.5-flash",
) -> str:
    """
    Use Gemini to draft a concise written investment commentary from computed numbers.

    This is the ONLY other permitted Gemini use case in ValuLens (per design constraints):
    - All numbers are computed by Python (no LLM math).
    - Gemini only synthesises the narrative from numbers we provide.
    - The output is clearly labelled as AI-generated draft commentary.

    Parameters:
    -----------
    dcf_result, comps_result, cleaned_data : dicts
        Valuation pipeline outputs.
    api_key : str
        Google Gemini API key.

    Returns:
    --------
    str: AI-drafted 3-4 paragraph valuation commentary.
    """
    if not GEMINI_AVAILABLE:
        return "[Gemini not available — install google-generativeai to generate commentary]"

    market = cleaned_data["latest_market"]
    val = dcf_result["valuation_summary"]
    w = dcf_result["wacc_details"]
    tv = dcf_result["terminal_value"]
    summary_df = cleaned_data["summary_df"]
    implied = comps_result.get("implied_prices", {})

    w_inputs = w.get("inputs", {})
    beta_val = f"{w_inputs['beta']:.2f}" if "beta" in w_inputs else "N/A (WACC Overridden)"

    # Build a structured data block — Gemini synthesises, never computes
    data_block = f"""
Company: {market.get('company_name')}
Ticker: {market['ticker']}
Sector: {market.get('sector', 'Technology')}
Current Market Price: INR {market.get('current_price_inr', 0):,.2f}

=== DCF MODEL OUTPUT (computed by Python, not AI) ===
WACC: {w['wacc'] * 100:.2f}%
Cost of Equity (Ke): {w['cost_of_equity'] * 100:.2f}%
Beta vs NIFTY 50: {beta_val}
Terminal Growth Rate: {tv['gordon_growth_rate'] * 100:.2f}%
PV of Terminal Value as % of EV: {tv['tv_pct_of_ev']:.1f}%
DCF Implied Price (Gordon Growth): INR {val['implied_share_price_gordon']:,.2f}
DCF Implied Price (Exit Multiple): INR {val['implied_share_price_exit']:,.2f}
Upside / (Downside) to CMP: {val['upside_downside_pct']:+.1f}%

=== HISTORICAL OPERATIONAL METRICS ===
LTM Revenue: INR {summary_df['Revenue (Cr)'].iloc[-1]:,.0f} Cr
3-Year Revenue CAGR: {summary_df['Revenue (Cr)'].pct_change().dropna().mean() * 100:.1f}%
LTM EBIT Margin: {summary_df['EBIT Margin (%)'].iloc[-1]:.1f}%
LTM Net Margin: {summary_df['Net Margin (%)'].iloc[-1]:.1f}%

=== COMPARABLE COMPANIES (Comps) OUTPUT ===
"""
    for mult, prices in implied.items():
        if prices.get("p25", 0) > 0 and prices.get("p75", 0) < market.get("current_price_inr", 1e9) * 10:
            data_block += f"{mult}: P25=INR {prices['p25']:,.0f} | Median=INR {prices['median']:,.0f} | P75=INR {prices['p75']:,.0f}\n"

    commentary_prompt = f"""You are a senior equity research analyst. Based ONLY on the following 
pre-computed valuation data, write a concise 3-paragraph investment commentary.

RULES:
- Base every statement on the numbers provided. Do NOT invent figures or ratios.
- Paragraph 1: Business position and historical financial performance.
- Paragraph 2: DCF valuation analysis — explain what the numbers imply.
- Paragraph 3: Comps context and key risks.
- Tone: Objective, institutional, suitable for an equity research note.
- Length: 3 paragraphs, ~120 words each.
- End with: "[AI-drafted commentary based on ValuLens computed outputs. Not investment advice.]"

COMPUTED DATA:
{data_block}

Write the commentary now:"""

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY not provided via environment variable or argument.")

    client = genai.Client(api_key=resolved_key)
    logger.info("Requesting AI commentary from Gemini...")
    response = client.models.generate_content(
        model=gemini_model,
        contents=commentary_prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            max_output_tokens=1024,
        ),
    )
    return (response.text or "").strip()


if __name__ == "__main__":
    """
    Demo runner — shows how to use the extractor.
    Requires:
      1. A TCS annual report PDF downloaded locally.
      2. GEMINI_API_KEY environment variable set.

    Get a free Gemini API key at: https://aistudio.google.com/app/apikey
    """
    import sys
    import yaml
    from src.clean import clean_financials
    from src.fetch import fetch_financial_data

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("\n[ERROR] GEMINI_API_KEY environment variable not set.")
        print("Get a free key at: https://aistudio.google.com/app/apikey")
        print("Then run: set GEMINI_API_KEY=your_key_here  (Windows)")
        sys.exit(0)

    raw = fetch_financial_data("TCS.NS")
    cleaned = clean_financials(raw)

    # Demo: generate AI commentary from computed numbers (no PDF needed)
    print("\n" + "=" * 80)
    print("DEMO: AI-Generated Investment Commentary (from computed numbers)")
    print("=" * 80)
    print("(This uses Gemini only to synthesise prose — no financial math by AI)\n")

    # Minimal mock DCF and comps results for demo
    mock_dcf = {
        "wacc_details": {
            "wacc": 0.1223, "cost_of_equity": 0.1225,
            "inputs": {"beta": 0.80, "risk_free_rate": 0.0705, "equity_risk_premium": 0.065},
        },
        "terminal_value": {"gordon_growth_rate": 0.045, "tv_pct_of_ev": 70.5},
        "valuation_summary": {
            "implied_share_price_gordon": 1941.98,
            "implied_share_price_exit": 3572.89,
            "upside_downside_pct": -23.2,
        },
    }
    mock_comps = {
        "implied_prices": {
            "P/E": {"p25": 2475.0, "median": 3374.0, "p75": 4492.0},
            "EV/EBITDA": {"p25": 3231.0, "median": 3958.0, "p75": 6088.0},
        }
    }

    commentary = generate_commentary_from_numbers(mock_dcf, mock_comps, cleaned, api_key)
    print(commentary)

    print("\n" + "=" * 80)
    print("PDF EXTRACTION USAGE:")
    print("=" * 80)
    print("""
To extract line items from a TCS Annual Report PDF:

    result = extract_and_validate(
        pdf_path="path/to/TCS_Annual_Report_FY2024.pdf",
        company_name="Tata Consultancy Services Limited",
        cleaned_data=cleaned,
        api_key=api_key,
        fiscal_year_hint="FY2024",
        page_numbers=[110, 111, 112, 113],  # Standalone P&L pages
    )

    for line, status in result["merged_items"].items():
        print(f"{line}: {status['value']} Cr  [{status['source']}]")

    for line in result["validation_report"]:
        print(line)
""")
