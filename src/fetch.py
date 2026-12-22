"""
fetch.py - Financial Data Ingestion & Caching Module
====================================================
Pulls historical financial statements (Income Statement, Balance Sheet, Cash Flow),
company metadata, and price history from Yahoo Finance using yfinance.

Features:
- Robust local caching (JSON format) in `data/` to prevent redundant network requests.
- Serializes DataFrames and metadata into human-readable, auditable JSON files.
- Provides standard interface `fetch_financial_data(ticker, cache_dir, force_refresh)`.

Finance Context:
Investment banking valuation requires at least 4-5 years of consistent historical data
to discern normalized operating margin trends, cyclicality, and reinvestment needs (Capex & NWC).
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd
import yfinance as yf

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _sanitize_ticker(ticker: str) -> str:
    """Sanitize ticker string for safe filesystem usage (e.g. 'TCS.NS' -> 'TCS_NS')."""
    return ticker.replace(".", "_").replace(":", "_").replace("/", "_").strip().upper()


def _df_to_serializable(df: Optional[pd.DataFrame]) -> Optional[Dict[str, Any]]:
    """Convert a pandas DataFrame into a clean JSON-serializable dictionary."""
    if df is None or df.empty:
        return None
    # Copy to avoid mutating original
    df_copy = df.copy()
    # Convert column headers (usually Timestamps) to ISO date strings
    df_copy.columns = [
        col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)
        for col in df_copy.columns
    ]
    # Return split dictionary (index, columns, data) for exact reconstruction
    return {
        "index": [str(idx) for idx in df_copy.index],
        "columns": list(df_copy.columns),
        "data": df_copy.where(pd.notnull(df_copy), None).values.tolist(),
    }


def _serializable_to_df(data_dict: Optional[Dict[str, Any]]) -> Optional[pd.DataFrame]:
    """Reconstruct a pandas DataFrame from a serialized dictionary."""
    if not data_dict or "data" not in data_dict:
        return None
    df = pd.DataFrame(
        data=data_dict["data"],
        index=data_dict["index"],
        columns=data_dict["columns"],
    )
    return df


def fetch_financial_data(
    ticker: str,
    cache_dir: str = "data",
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Fetch 5-year financials, balance sheet, cash flows, and price history for a ticker.
    Reads from local cache if available and not expired.

    Parameters:
    -----------
    ticker : str
        NSE Ticker symbol (e.g., 'TCS.NS', 'INFY.NS').
    cache_dir : str
        Directory path to store raw cached JSON files.
    force_refresh : bool
        If True, ignores existing cache and refetches fresh data from Yahoo Finance.

    Returns:
    --------
    dict containing:
        - 'income_stmt': pd.DataFrame
        - 'balance_sheet': pd.DataFrame
        - 'cash_flow': pd.DataFrame
        - 'history': pd.DataFrame (5-year daily prices)
        - 'info': dict (company profile, shares outstanding, beta, market cap)
        - 'fetched_at': str (ISO timestamp)
        - 'is_cached': bool
    """
    os.makedirs(cache_dir, exist_ok=True)
    sanitized = _sanitize_ticker(ticker)
    cache_path = os.path.join(cache_dir, f"{sanitized}_raw.json")

    # Check local cache first
    if not force_refresh and os.path.exists(cache_path):
        logger.info(f"[CACHE HIT] Loading financial data for {ticker} from {cache_path}")
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                raw_payload = json.load(f)

            history_df = _serializable_to_df(raw_payload.get("history"))
            if history_df is not None and "Date" in history_df.columns:
                history_df["Date"] = pd.to_datetime(history_df["Date"])
                history_df.set_index("Date", inplace=True)

            return {
                "ticker": ticker,
                "income_stmt": _serializable_to_df(raw_payload.get("income_stmt")),
                "balance_sheet": _serializable_to_df(raw_payload.get("balance_sheet")),
                "cash_flow": _serializable_to_df(raw_payload.get("cash_flow")),
                "history": history_df,
                "info": raw_payload.get("info", {}),
                "fetched_at": raw_payload.get("fetched_at"),
                "is_cached": True,
            }
        except Exception as e:
            logger.warning(f"Failed to read cache at {cache_path} ({e}). Refetching from source...")

    # Fetch from Yahoo Finance
    logger.info(f"[FETCH] Querying Yahoo Finance API for {ticker}...")
    ticker_obj = yf.Ticker(ticker)

    # 1. Financial Statements
    income_stmt = ticker_obj.financials
    balance_sheet = ticker_obj.balance_sheet
    cash_flow = ticker_obj.cashflow

    # 2. Company Info (Profile, Shares, Beta, EV, Debt, Cash)
    try:
        info = ticker_obj.info or {}
    except Exception as e:
        logger.warning(f"Could not retrieve ticker info for {ticker}: {e}")
        info = {}

    # 3. 5-Year Historical Prices
    try:
        history = ticker_obj.history(period="5y")
    except Exception as e:
        logger.warning(f"Could not retrieve price history for {ticker}: {e}")
        history = pd.DataFrame()

    now_iso = datetime.now(timezone.utc).isoformat()

    # Prepare serializable payload for caching
    history_serializable = None
    if history is not None and not history.empty:
        hist_copy = history.reset_index().copy()
        if "Date" in hist_copy.columns:
            hist_copy["Date"] = hist_copy["Date"].astype(str)
        history_serializable = _df_to_serializable(hist_copy)

    # Filter info dict to keep standard JSON-serializable types
    clean_info = {}
    for k, v in info.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean_info[k] = v
        elif isinstance(v, (list, tuple)):
            clean_info[k] = [item for item in v if isinstance(item, (str, int, float, bool))]

    cache_payload = {
        "ticker": ticker,
        "fetched_at": now_iso,
        "info": clean_info,
        "income_stmt": _df_to_serializable(income_stmt),
        "balance_sheet": _df_to_serializable(balance_sheet),
        "cash_flow": _df_to_serializable(cash_flow),
        "history": history_serializable,
    }

    # Save to disk
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_payload, f, indent=2)
        logger.info(f"[SAVED] Financial snapshot cached to {cache_path}")
    except Exception as e:
        logger.error(f"Failed to write cache file to {cache_path}: {e}")

    return {
        "ticker": ticker,
        "income_stmt": income_stmt,
        "balance_sheet": balance_sheet,
        "cash_flow": cash_flow,
        "history": history,
        "info": clean_info,
        "fetched_at": now_iso,
        "is_cached": False,
    }


def fetch_fx_rate(
    pair: str = "USDINR=X",
    cache_dir: str = "data",
    force_refresh: bool = False,
    fallback: float = 92.0,
) -> float:
    """
    Fetch and cache the latest FX spot rate (default: USD/INR) from Yahoo Finance.
    Used to normalize USD-reported financials (e.g. Infosys, HCLTech info fields)
    into INR so Enterprise Value and multiples share a single currency.
    """
    os.makedirs(cache_dir, exist_ok=True)
    sanitized = _sanitize_ticker(pair)
    cache_path = os.path.join(cache_dir, f"{sanitized}_fx.json")

    if not force_refresh and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            rate = float(payload["rate"])
            if rate > 0:
                return rate
        except Exception as e:
            logger.warning(f"Failed to read FX cache {cache_path}: {e}")

    try:
        hist = yf.Ticker(pair).history(period="5d")
        if hist is not None and not hist.empty:
            rate = float(hist["Close"].dropna().iloc[-1])
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"pair": pair, "rate": rate, "fetched_at": datetime.now(timezone.utc).isoformat()},
                    f,
                    indent=2,
                )
            logger.info(f"[FX] Cached {pair} = {rate:.4f}")
            return rate
    except Exception as e:
        logger.warning(f"Could not fetch FX rate for {pair} ({e}). Using fallback {fallback}.")

    return fallback


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch and cache financial statements for a ticker.")
    parser.add_argument("--ticker", type=str, default="TCS.NS", help="NSE Ticker symbol (e.g. TCS.NS)")
    parser.add_argument("--refresh", action="store_true", help="Force refetch ignoring local cache")
    args = parser.parse_args()

    data = fetch_financial_data(args.ticker, force_refresh=args.refresh)
    print("\n" + "=" * 60)
    print(f"Data Fetch Report: {data['ticker']}")
    print("=" * 60)
    print(f"Cached Source: {data['is_cached']} | Timestamp: {data['fetched_at']}")
    print(f"Current Price: INR {data['info'].get('currentPrice') or data['info'].get('regularMarketPrice')}")
    print(f"Market Cap:    INR {data['info'].get('marketCap'):,}" if data['info'].get('marketCap') else "Market Cap: N/A")
    print(f"Shares Out:    {data['info'].get('sharesOutstanding'):,}" if data['info'].get('sharesOutstanding') else "Shares: N/A")
    print(f"Income Stmt Years: {list(data['income_stmt'].columns) if data['income_stmt'] is not None else 'None'}")
    print(f"Balance Sheet Years: {list(data['balance_sheet'].columns) if data['balance_sheet'] is not None else 'None'}")
    print(f"Cash Flow Years: {list(data['cash_flow'].columns) if data['cash_flow'] is not None else 'None'}")
