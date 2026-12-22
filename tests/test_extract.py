"""
test_extract.py - Unit Tests for PDF Extraction & Validation Module
====================================================================
Tests the non-Gemini components (PDF parsing, validation logic, prompt construction)
using synthetic data. Gemini API calls are not tested (no free-tier key required).
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from src.extract import (
    TARGET_LINE_ITEMS,
    build_extraction_prompt,
    validate_extracted_vs_api,
)


@pytest.fixture
def mock_cleaned_data():
    """Synthetic cleaned data for cross-validation testing."""
    summary_df = pd.DataFrame({
        "Revenue (Cr)": [225458.0, 240893.0, 267021.0],
        "EBIT (Cr)": [54377.0, 59425.0, 67022.0],
        "EBIT Margin (%)": [24.12, 24.67, 25.10],
        "Pretax Income (Cr)": [56907.0, 61997.0, 65487.0],
        "Tax Provision (Cr)": [14604.0, 15898.0, 16033.0],
        "Net Income (Cr)": [42147.0, 45908.0, 49210.0],
        "D&A (Cr)": [5022.0, 4985.0, 5560.0],
        "Capex (Cr)": [3100.0, 2674.0, 4146.0],
        "Delta NWC (Cr)": [4217.0, 1387.0, 5141.0],
        "Net Margin (%)": [18.69, 19.06, 18.43],
        "NOPAT (Cr)": [40422.0, 44187.0, 50613.0],
        "Historical FCFF (Cr)": [38127.0, 45111.0, 46886.0],
    }, index=["FY2023", "FY2024", "FY2026"])

    return {
        "summary_df": summary_df,
        "accounting_checks": {
            "total_debt_cr": 11283.0,
            "cash_and_investments_cr": 41373.0,
        },
        "latest_market": {
            "current_price_inr": 2530.0,
            "shares_outstanding_cr": 361.8088,
        },
    }


def test_validate_matching_values_pass(mock_cleaned_data):
    """If Gemini extracts values within 10% of API, all should be VALIDATED."""
    extracted = {
        "fiscal_year": "FY2026",
        "currency": "INR",
        "unit": "Crores",
        "extraction_confidence": "HIGH",
        "extraction_notes": "",
        "line_items": {
            "total_revenue": 265000.0,      # 267021 - within 1%
            "ebit": 66500.0,                 # 67022 - within 1%
            "profit_before_tax": 65000.0,    # 65487 - within 1%
            "tax_expense": 16100.0,          # 16033 - within 1%
            "profit_after_tax": 49000.0,     # 49210 - within 1%
            "depreciation_amortisation": 5600.0,  # 5560 - within 1%
            "capex": 4200.0,                 # 4146 - within 2%
            "cash_and_investments": 42000.0, # 41373 - within 2%
            "total_borrowings": 11000.0,     # 11283 - within 3%
        },
    }

    merged, report = validate_extracted_vs_api(extracted, mock_cleaned_data)

    # All matched items should be validated
    validated_count = sum(1 for v in merged.values() if v.get("validated") is True)
    assert validated_count >= 7, f"Expected >= 7 validated items, got {validated_count}"

    # Report should have [OK] entries
    ok_lines = [r for r in report if "[OK]" in r]
    assert len(ok_lines) >= 7


def test_validate_divergent_values_warn(mock_cleaned_data):
    """If Gemini extracts values > 10% off API, should prefer API and warn."""
    extracted = {
        "fiscal_year": "FY2026",
        "currency": "INR",
        "unit": "Crores",
        "extraction_confidence": "MEDIUM",
        "extraction_notes": "Uncertain about some figures",
        "line_items": {
            "total_revenue": 300000.0,      # 267021 - 12% off -> should WARN
            "ebit": 67022.0,                 # exact match -> should VALIDATE
            "profit_after_tax": 55000.0,     # 49210 - 12% off -> should WARN
        },
    }

    merged, report = validate_extracted_vs_api(extracted, mock_cleaned_data)

    # Revenue should be API_PREFERRED (too divergent)
    assert merged["total_revenue"]["source"] == "API_PREFERRED"
    assert merged["total_revenue"]["value"] == 267021.0  # falls back to API

    # EBIT should be validated
    assert merged["ebit"]["source"] == "GEMINI_VALIDATED"

    # PAT should warn
    assert merged["profit_after_tax"]["source"] == "API_PREFERRED"

    warn_lines = [r for r in report if "[WARN]" in r]
    assert len(warn_lines) >= 2


def test_validate_new_items_accepted(mock_cleaned_data):
    """Items with no yfinance counterpart (e.g. lease liabilities) should be accepted as-is."""
    extracted = {
        "fiscal_year": "FY2026",
        "currency": "INR",
        "unit": "Crores",
        "extraction_confidence": "HIGH",
        "extraction_notes": "",
        "line_items": {
            "lease_liabilities": 8500.0,        # No yfinance equivalent
            "contract_liabilities": 3200.0,      # No yfinance equivalent
            "trade_receivables": 52000.0,         # No yfinance equivalent
        },
    }

    merged, report = validate_extracted_vs_api(extracted, mock_cleaned_data)

    assert merged["lease_liabilities"]["source"] == "GEMINI_ONLY"
    assert merged["lease_liabilities"]["value"] == 8500.0
    assert merged["contract_liabilities"]["source"] == "GEMINI_ONLY"

    new_lines = [r for r in report if "[NEW]" in r]
    assert len(new_lines) >= 2


def test_validate_null_items_handled(mock_cleaned_data):
    """Null values from Gemini (item not found) should be marked NOT_FOUND."""
    extracted = {
        "fiscal_year": "FY2026",
        "currency": "INR",
        "unit": "Crores",
        "extraction_confidence": "LOW",
        "extraction_notes": "Could not locate several items",
        "line_items": {
            "total_revenue": None,
            "lease_liabilities": None,
            "finance_costs": None,
        },
    }

    merged, report = validate_extracted_vs_api(extracted, mock_cleaned_data)

    assert merged["total_revenue"]["source"] == "NOT_FOUND"
    assert merged["total_revenue"]["value"] is None
    assert merged["lease_liabilities"]["source"] == "NOT_FOUND"


def test_prompt_construction():
    """Build prompt should produce a valid, deterministic prompt string."""
    sample_text = "Revenue from Operations: 2,67,021 Crores\nProfit After Tax: 49,210 Crores"
    prompt = build_extraction_prompt(
        pdf_text=sample_text,
        company_name="Tata Consultancy Services Limited",
        fiscal_year_hint="FY2026",
    )

    # Must contain key structural elements
    assert "Tata Consultancy Services Limited" in prompt
    assert "FY2026" in prompt
    assert "total_revenue" in prompt
    assert "lease_liabilities" in prompt
    assert "JSON" in prompt
    assert "null" in prompt  # null instruction
    assert "Ind AS" in prompt  # Indian accounting standard reference
    assert len(prompt) > 500  # non-trivial prompt


def test_target_line_items_complete():
    """All critical DCF input items must be defined in the extraction schema."""
    required_for_dcf = [
        "total_revenue", "ebit", "depreciation_amortisation",
        "profit_before_tax", "tax_expense", "profit_after_tax",
        "capex", "cash_and_investments", "total_borrowings",
    ]
    for item in required_for_dcf:
        assert item in TARGET_LINE_ITEMS, f"Missing critical DCF item: {item}"

    # Bonus items that fill yfinance gaps
    bonus_items = ["lease_liabilities", "contract_liabilities", "trade_receivables"]
    for item in bonus_items:
        assert item in TARGET_LINE_ITEMS, f"Missing bonus item: {item}"


def test_google_genai_sdk_migration_and_env_key(monkeypatch):
    """Round 2 #16: extract.py uses google.genai (not deprecated google.generativeai) and reads GEMINI_API_KEY."""
    import sys
    from types import SimpleNamespace
    from src import extract

    assert "google.generativeai" not in sys.modules
    assert extract.GEMINI_AVAILABLE is True

    # Mock genai.Client to verify call_gemini_extractor without network/key
    class _FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text='{"fiscal_year":"FY2026","currency":"INR","unit":"Crores","line_items":{"total_revenue":267021},"extraction_confidence":"HIGH","extraction_notes":""}')

    class _FakeClient:
        def __init__(self, api_key):
            self.api_key = api_key
            self.models = _FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
    monkeypatch.setattr(extract.genai, "Client", _FakeClient)
    parsed = extract.call_gemini_extractor("test prompt", api_key="")
    assert parsed["line_items"]["total_revenue"] == 267021
