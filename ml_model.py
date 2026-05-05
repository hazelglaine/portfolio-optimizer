"""
ml_model.py — ML-Based Return & Volatility Forecasting
=======================================================
Uses scikit-learn models to forecast:
  • Expected annualised returns per ticker (used as μ in MVO)
  • Expected annualised volatility per ticker (used as σ diagonal)

Feature engineering:
  • Momentum (5d, 21d, 63d log-returns)
  • Moving average ratios (price / MA20, price / MA60)
  • Realised volatility (rolling 21d)
  • Autocorrelation of returns
  • Calendar features (month-of-year, day-of-week)

Models available:
  • GradientBoostingRegressor (default — best accuracy)
  • RandomForestRegressor      (robust, interpretable)
  • Ridge                      (fast baseline)

Usage:
    from ml_model import forecast_returns
    ml_out = forecast_returns(data)     # data from data_fetcher
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from typing import Optional

warnings.filterwarnings("ignore")


# ── Constants ─────────────────────────────────────────────────────────────────
TRADING_DAYS = 252
MODEL_REGISTRY = {
    "gradient_boosting": GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=42
    ),
    "random_forest": RandomForestRegressor(
        n_estimators=200, max_depth=5, min_samples_leaf=5,
        random_state=42, n_jobs=-1
    ),
    "ridge": Ridge(alpha=10.0),
}


# ── Main entry point ──────────────────────────────────────────────────────────

def forecast_returns(
    data: dict,
    model_name: str = "gradient_boosting",
    forecast_horizon: int = TRADING_DAYS,    # 1-year ahead
    n_splits: int = 5,
    vol_lookback: int = 21,
) -> dict:
    """
    Forecast annualised expected returns and volatility for each ticker.

    Parameters
    ----------
    data             : dict from data_fetcher.fetch_portfolio_data()
    model_name       : one of "gradient_boosting", "random_forest", "ridge"
    forecast_horizon : days ahead to forecast (default 252 = 1 year)
    n_splits         : number of time-series cross-val folds
    vol_lookback     : rolling window for realised volatility features

    Returns
    -------
    dict with keys:
        expected_returns   — pd.Series of annualised ML-forecasted returns
        expected_vols      — pd.Series of annualised ML-forecasted volatilities
        per_ticker         — dict of per-ticker model diagnostics
        model_name         — str, model used
        feature_names      — list of feature names
    """
    prices   = data["prices"]
    returns  = data["returns"]
    tickers  = data["tickers"]

    model_cls = MODEL_REGISTRY.get(model_name, MODEL_REGISTRY["gradient_boosting"])

    expected_returns = {}
    expected_vols    = {}
    per_ticker       = {}

    for tkr in tickers:
        try:
            result = _fit_predict_ticker(
                ticker=tkr,
                price_series=prices[tkr],
                return_series=returns[tkr],
                model_template=model_cls,
                horizon=forecast_horizon,
                n_splits=n_splits,
                vol_lookback=vol_lookback,
            )
            expected_returns[tkr] = result["forecast_return"]
            expected_vols[tkr]    = result["forecast_vol"]
            per_ticker[tkr]       = result
        except Exception as e:
            # Fall back to historical if ML fails
            expected_returns[tkr] = float(data["annual_returns"][tkr])
            expected_vols[tkr]    = float(data["cov_matrix"].loc[tkr, tkr] ** 0.5)
            per_ticker[tkr]       = {"error": str(e)}

    er_series  = pd.Series(expected_returns, name="ML Expected Return")
    vol_series = pd.Series(expected_vols,    name="ML Expected Vol")

    # Also build an ML-adjusted covariance matrix:
    # Keep historical correlations but scale variances by ML-predicted vols
    adj_cov = _adjust_cov_matrix(data["cov_matrix"], vol_series)

    return {
        "expected_returns":  er_series,
        "expected_vols":     vol_series,
        "adjusted_cov":      adj_cov,
        "per_ticker":        per_ticker,
        "model_name":        model_name,
        "feature_names":     _FEATURE_NAMES,
    }


# ── Feature engineering ───────────────────────────────────────────────────────

_FEATURE_NAMES = [
    "mom_5d", "mom_21d", "mom_63d",
    "ma_ratio_20", "ma_ratio_60",
    "realised_vol_21",
    "vol_trend",       # short / long vol ratio
    "autocorr_10",
    "month_sin", "month_cos",
    "dow_sin", "dow_cos",
]


def _build_features(
    price: pd.Series,
    ret: pd.Series,
    vol_lookback: int = 21,
) -> pd.DataFrame:
    """Construct the feature matrix for a single ticker."""
    df = pd.DataFrame(index=ret.index)

    # Momentum
    df["mom_5d"]  = ret.rolling(5).sum()
    df["mom_21d"] = ret.rolling(21).sum()
    df["mom_63d"] = ret.rolling(63).sum()

    # MA ratios (price / moving average)
    log_p = np.log(price)
    df["ma_ratio_20"] = log_p - log_p.rolling(20).mean()
    df["ma_ratio_60"] = log_p - log_p.rolling(60).mean()

    # Realised vol
    rv = ret.rolling(vol_lookback).std() * np.sqrt(TRADING_DAYS)
    df["realised_vol_21"] = rv
    df["vol_trend"]       = rv / (ret.rolling(63).std() * np.sqrt(TRADING_DAYS) + 1e-8)

    # Autocorrelation
    df["autocorr_10"] = ret.rolling(21).apply(
        lambda x: pd.Series(x).autocorr(lag=min(10, len(x) - 1)) if len(x) > 10 else 0.0,
        raw=False
    )

    # Calendar features (cyclically encoded)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    df["dow_sin"]   = np.sin(2 * np.pi * df.index.dayofweek / 5)
    df["dow_cos"]   = np.cos(2 * np.pi * df.index.dayofweek / 5)

    return df[_FEATURE_NAMES]


def _build_targets(
    ret: pd.Series,
    horizon: int,
    vol_lookback: int = 21,
) -> tuple[pd.Series, pd.Series]:
    """
    Target: forward horizon-day cumulative return & realised vol.
    Both annualised.
    """
    # Forward return: sum of next `horizon` daily log-returns
    fwd_ret = ret.shift(-horizon).rolling(horizon).sum() * (TRADING_DAYS / horizon)
    # Forward realised vol
    fwd_vol = ret.shift(-vol_lookback).rolling(vol_lookback).std() * np.sqrt(TRADING_DAYS)
    return fwd_ret, fwd_vol


# ── Per-ticker fit/predict ────────────────────────────────────────────────────

def _fit_predict_ticker(
    ticker: str,
    price_series: pd.Series,
    return_series: pd.Series,
    model_template,
    horizon: int,
    n_splits: int,
    vol_lookback: int,
) -> dict:
    """Fit two models (return + vol) per ticker and predict on the last window."""
    from sklearn.base import clone

    X = _build_features(price_series, return_series, vol_lookback)
    y_ret, y_vol = _build_targets(return_series, horizon, vol_lookback)

    # Align and drop NaNs
    all_df = pd.concat([X, y_ret.rename("y_ret"), y_vol.rename("y_vol")], axis=1).dropna()
    if len(all_df) < 100:
        raise ValueError(f"Insufficient data for {ticker}: {len(all_df)} rows after cleaning")

    X_clean = all_df[_FEATURE_NAMES].values
    y_r     = all_df["y_ret"].values
    y_v     = all_df["y_vol"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    # Time-series cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv_scores_ret = []
    cv_scores_vol = []

    for train_idx, val_idx in tscv.split(X_scaled):
        m_ret = clone(model_template)
        m_vol = clone(model_template)
        m_ret.fit(X_scaled[train_idx], y_r[train_idx])
        m_vol.fit(X_scaled[train_idx], y_v[train_idx])
        cv_scores_ret.append(mean_squared_error(y_r[val_idx], m_ret.predict(X_scaled[val_idx])))
        cv_scores_vol.append(mean_squared_error(y_v[val_idx], m_vol.predict(X_scaled[val_idx])))

    # Final fit on all data
    m_ret_final = clone(model_template)
    m_vol_final = clone(model_template)
    m_ret_final.fit(X_scaled, y_r)
    m_vol_final.fit(X_scaled, y_v)

    # Predict on latest feature row
    latest = X_clean[-1:].copy()
    latest_scaled = scaler.transform(latest)

    forecast_ret = float(m_ret_final.predict(latest_scaled)[0])
    forecast_vol = float(np.abs(m_vol_final.predict(latest_scaled)[0]))

    # Feature importances (if available)
    importances = None
    if hasattr(m_ret_final, "feature_importances_"):
        importances = dict(zip(_FEATURE_NAMES, m_ret_final.feature_importances_.tolist()))

    return {
        "ticker":          ticker,
        "forecast_return": round(forecast_ret, 6),
        "forecast_vol":    round(forecast_vol, 6),
        "cv_rmse_return":  round(float(np.sqrt(np.mean(cv_scores_ret))), 6),
        "cv_rmse_vol":     round(float(np.sqrt(np.mean(cv_scores_vol))), 6),
        "n_samples":       len(all_df),
        "feature_importance": importances,
        "historical_return": round(float(return_series.mean() * TRADING_DAYS), 6),
        "historical_vol":    round(float(return_series.std() * np.sqrt(TRADING_DAYS)), 6),
    }


# ── Adjust covariance ─────────────────────────────────────────────────────────

def _adjust_cov_matrix(
    hist_cov: pd.DataFrame,
    ml_vols: pd.Series,
) -> pd.DataFrame:
    """
    Scale historical covariance matrix with ML-predicted volatilities.
    Preserves historical correlations but replaces diagonal variances.
    """
    tickers = hist_cov.columns.tolist()
    corr = hist_cov.copy()

    # Convert to correlation matrix
    std_hist = np.sqrt(np.diag(hist_cov.values))
    D_inv = np.diag(1.0 / (std_hist + 1e-8))
    corr_matrix = D_inv @ hist_cov.values @ D_inv

    # Scale by ML vols
    ml_std = ml_vols[tickers].values
    D_ml = np.diag(ml_std)
    adj_cov = D_ml @ corr_matrix @ D_ml

    # Ensure positive semi-definite via eigenvalue clipping
    eigvals, eigvecs = np.linalg.eigh(adj_cov)
    eigvals = np.maximum(eigvals, 1e-8)
    adj_cov_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T

    return pd.DataFrame(adj_cov_psd, index=tickers, columns=tickers)


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # Generate synthetic price/return series for testing
    np.random.seed(42)
    n_days = 800
    tickers = ["AAPL", "MSFT", "GOOGL"]
    dates = pd.date_range("2021-01-01", periods=n_days, freq="B")

    prices_dict = {}
    for tkr in tickers:
        drift = np.random.uniform(0.0003, 0.0008)
        noise = np.random.uniform(0.010, 0.020)
        r = np.random.normal(drift, noise, n_days)
        prices_dict[tkr] = 100 * np.exp(np.cumsum(r))

    prices  = pd.DataFrame(prices_dict, index=dates)
    returns = np.log(prices / prices.shift(1)).dropna()
    cov     = returns.cov() * 252
    ar      = returns.mean() * 252

    mock_data = {
        "tickers":        tickers,
        "prices":         prices,
        "returns":        returns,
        "annual_returns": ar,
        "cov_matrix":     cov,
        "risk_free_rate": 0.043,
    }

    print("Running ML forecast (gradient_boosting)...")
    out = forecast_returns(mock_data, model_name="gradient_boosting")
    print("\nML Expected Returns:")
    print(out["expected_returns"].round(4))
    print("\nML Expected Vols:")
    print(out["expected_vols"].round(4))
    print("\nPer-ticker diagnostics:")
    for tkr, d in out["per_ticker"].items():
        if "error" not in d:
            print(f"  {tkr}: ret_forecast={d['forecast_return']:.2%}  "
                  f"cv_rmse={d['cv_rmse_return']:.4f}  n={d['n_samples']}")
