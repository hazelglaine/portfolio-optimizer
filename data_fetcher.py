"""
data_fetcher.py — Portfolio Data Retrieval
==========================================
Fetches historical price data and fundamental info for a basket of tickers.
Builds the returns matrix needed by the MVO and ML modules.

Dependencies: yfinance, pandas, numpy

Usage:
    from data_fetcher import fetch_portfolio_data
    data = fetch_portfolio_data(["AAPL", "MSFT", "GOOGL"], period="3y")
"""

import math
import numpy as np
import pandas as pd
import yfinance as yf


# ── Main entry point ──────────────────────────────────────────────────────────

def fetch_portfolio_data(
    tickers: list[str],
    period: str = "3y",
    interval: str = "1d",
    risk_free_rate: float = 0.043,       # ~current 3-month T-bill (update as needed)
) -> dict:
    """
    Download historical prices and compute return statistics for a ticker basket.

    Parameters
    ----------
    tickers         : list of ticker symbols, e.g. ["AAPL", "MSFT"]
    period          : yfinance period string, e.g. "1y", "3y", "5y"
    interval        : bar size, default "1d" (daily)
    risk_free_rate  : annualised risk-free rate for Sharpe calculations

    Returns
    -------
    dict with keys:
        tickers         — cleaned list of valid tickers
        prices          — pd.DataFrame of adjusted close prices (date × ticker)
        returns         — pd.DataFrame of daily log-returns
        annual_returns  — pd.Series of annualised mean returns per ticker
        cov_matrix      — pd.DataFrame annualised covariance matrix
        corr_matrix     — pd.DataFrame correlation matrix
        individual      — dict of per-ticker metadata (current price, info, etc.)
        risk_free_rate  — float, passed through
        period          — str, passed through
    """

    tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not tickers:
        raise ValueError("No tickers provided.")

    # ── Download price history ────────────────────────────────────────────────
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
    )

    # yfinance returns multi-level columns when >1 ticker
    if len(tickers) == 1:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        prices = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw

    # Drop tickers with all-NaN (delisted / bad symbols)
    prices = prices.dropna(axis=1, how="all")
    valid_tickers = list(prices.columns)

    if not valid_tickers:
        raise ValueError("No valid price data returned for any of the provided tickers.")

    prices.index = pd.to_datetime(prices.index)
    prices = prices.ffill().dropna()

    # ── Returns ───────────────────────────────────────────────────────────────
    log_returns  = np.log(prices / prices.shift(1)).dropna()
    pct_returns  = prices.pct_change().dropna()

    trading_days = 252
    annual_returns = log_returns.mean() * trading_days
    cov_matrix     = log_returns.cov() * trading_days
    corr_matrix    = log_returns.corr()

    # ── Per-ticker metadata ───────────────────────────────────────────────────
    individual = {}
    for tkr in valid_tickers:
        try:
            info = yf.Ticker(tkr).info
        except Exception:
            info = {}

        s = log_returns[tkr]
        ann_ret = float(annual_returns[tkr])
        ann_vol = float(s.std() * math.sqrt(trading_days))
        sharpe  = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 0 else None

        individual[tkr] = {
            "name":            info.get("longName", tkr),
            "sector":          info.get("sector", "N/A"),
            "current_price":   info.get("currentPrice") or info.get("regularMarketPrice"),
            "market_cap":      info.get("marketCap"),
            "beta":            info.get("beta"),
            "pe_ratio":        info.get("trailingPE"),
            "dividend_yield":  info.get("dividendYield"),
            # Computed stats
            "annual_return":   round(ann_ret, 6),
            "annual_vol":      round(ann_vol, 6),
            "sharpe_ratio":    round(sharpe, 4) if sharpe else None,
            "max_drawdown":    _max_drawdown(prices[tkr]),
            "skewness":        float(s.skew()),
            "kurtosis":        float(s.kurt()),
        }

    return {
        "tickers":        valid_tickers,
        "prices":         prices,
        "returns":        log_returns,
        "pct_returns":    pct_returns,
        "annual_returns": annual_returns,
        "cov_matrix":     cov_matrix,
        "corr_matrix":    corr_matrix,
        "individual":     individual,
        "risk_free_rate": risk_free_rate,
        "period":         period,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _max_drawdown(price_series: pd.Series) -> float:
    """Compute the maximum drawdown of a price series."""
    roll_max = price_series.cummax()
    drawdown = (price_series - roll_max) / roll_max
    return float(drawdown.min())


def get_benchmark_returns(symbol: str = "SPY", period: str = "3y") -> pd.Series:
    """Fetch a single benchmark return series (e.g. SPY) for comparison."""
    raw = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    prices = raw["Close"].squeeze()
    returns = np.log(prices / prices.shift(1)).dropna()
    returns.name = symbol
    return returns


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    tickers = ["AAPL", "MSFT", "GOOGL", "JPM", "JNJ"]
    data = fetch_portfolio_data(tickers, period="3y")

    print(f"Tickers: {data['tickers']}")
    print(f"Price history shape: {data['prices'].shape}")
    print(f"\nAnnualised Returns:\n{data['annual_returns'].round(4)}")
    print(f"\nCorrelation Matrix:\n{data['corr_matrix'].round(3)}")

    print("\nPer-ticker stats:")
    for tkr, meta in data["individual"].items():
        print(f"  {tkr}: return={meta['annual_return']:.2%}  vol={meta['annual_vol']:.2%}  sharpe={meta['sharpe_ratio']}")
