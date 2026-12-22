# ValuLens — Automated Equity Valuation for Indian Listed Companies

**ValuLens** is a transparent, interview-defensible equity valuation tool (FCFF DCF + Comparable Companies) for Indian NSE-listed equities. Every assumption lives in `config.yaml`, all math is plain `pandas`/`numpy` Python, and Gemini (`google-genai`) is restricted to optional PDF line-item extraction and prose commentary drafting.

## Setup
```bash
git clone <your-repo-url>
cd valulens
pip install -r requirements.txt

# Optional: set Gemini API key in environment (never commit secrets)
export GEMINI_API_KEY="your_key_here"   # Linux/macOS
set GEMINI_API_KEY=your_key_here        # Windows CMD

# Run Streamlit dashboard
python -m streamlit run app.py

# Run CLI report & full test suite
python src/report.py
python -m pytest -v
```

## How WACC and Terminal Growth (`g`) Are Set
- **Risk-Free Rate (`R_f = 7.05%`)**: India 10-Year G-Sec yield benchmark (RBI / CCIL).
- **Equity Risk Premium (`ERP = 6.50%`)**: Prof. Aswath Damodaran (NYU Stern), India Country Risk Premium update (January 2026).
- **Beta (`β`)**: Either computed via a 5-year weekly return regression against NIFTY 50 (`^NSEI`, `0.851` for TCS.NS) or explicitly set as an assumption (`0.80`, with the 5Y regression beta shown as a reference).
- **Cost of Debt (`K_d`)**: `Interest Expense / Total Debt × (1 - t)` from the Income Statement and Balance Sheet, where `t = 25.17%` (Section 115BAA). For net-cash IT firms like TCS where Total Debt consists of Capital Lease Obligations (`₹11,283 Cr`), this reflects implied lease finance cost (`10.87%` pre-tax, `8.14%` after-tax).
- **Terminal Growth (`g = 4.50%`)**: Anchored below long-run Indian nominal GDP growth and aligned with the RBI medium-term inflation target band (`4% ± 2%`).
- **Normalised Terminal Year**: Gordon Growth Terminal Value is computed from an explicit Terminal Year (`Revenue = Year 5 × (1 + g)`, `Capex = D&A × terminal_capex_to_da`, `ΔNWC = incremental_nwc_ratio × (Rev_T - Rev_5)`).

## Known Limits
1. **yfinance Data Quality**: Yahoo Finance occasionally misclassifies operating expenses into non-operating lines (e.g., `HCLTECH.NS` Operating Income vs. `EBIT`) or mixes `financialCurrency = "USD"` with INR market caps (`INFY.NS`, `HCLTECH.NS`), and `LTIM.NS` returns HTTP 404. ValuLens includes automated detection, FX normalisation, and plausibility warnings (`EV/EBITDA` outside `3–60x`, `EV/Revenue > 15x`), but figures should still be cross-checked against BSE/NSE annual reports.
2. **Single USD/INR Spot Rate**: A single latest `USDINR=X` spot rate (`~92.15`) is applied when converting USD-reported statements and LTM `info` fields, rather than period-average historical FX rates for each fiscal year.
3. **4 Years of Historical Statements**: Yahoo Finance typically returns 4 annual income statement periods (e.g., FY2023–FY2026 for TCS.NS) rather than 5–10 years, limiting long-cycle averaging.
4. **No Secrets in Repo**: API keys are read from `GEMINI_API_KEY` (never written to disk or logs), and `.gitignore` excludes `data/` caches, `.env`, and `__pycache__/`.
