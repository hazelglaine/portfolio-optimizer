"""
mvo.py — Mean-Variance Optimisation (Markowitz)
================================================
Pure NumPy / SciPy implementation — no external portfolio library required.

Computes:
  • Efficient frontier (risk-return curve)
  • Minimum-variance portfolio
  • Maximum-Sharpe-ratio portfolio
  • Risk-parity portfolio
  • Equal-weight portfolio (benchmark)
  • Custom target-return portfolio

Usage:
    from mvo import run_mvo
    results = run_mvo(data)        # data from data_fetcher.fetch_portfolio_data()
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Optional


# ── Constants ─────────────────────────────────────────────────────────────────
EPSILON = 1e-8


# ── Main entry point ──────────────────────────────────────────────────────────

def run_mvo(
    data: dict,
    n_frontier_points: int = 100,
    allow_short: bool = False,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    expected_returns_override: Optional[pd.Series] = None,
) -> dict:
    """
    Run full MVO analysis on portfolio data.

    Parameters
    ----------
    data                      : output dict from data_fetcher.fetch_portfolio_data()
    n_frontier_points         : number of points on the efficient frontier
    allow_short               : allow negative weights (short selling)
    max_weight                : maximum weight per asset (default 1.0 = no cap)
    min_weight                : minimum weight per asset (can be negative if allow_short)
    expected_returns_override : optional pd.Series to replace historical returns
                                (e.g. ML-forecasted returns)

    Returns
    -------
    dict with keys:
        portfolios      — dict of named optimal portfolios
        frontier        — list of (risk, return, weights) dicts for efficient frontier
        tickers         — list of ticker symbols
        constraints     — dict of constraints used
    """

    tickers  = data["tickers"]
    n        = len(tickers)
    mu       = (expected_returns_override
                if expected_returns_override is not None
                else data["annual_returns"]).values.astype(float)
    sigma    = data["cov_matrix"].values.astype(float)
    rf       = data["risk_free_rate"]

    # ── Bounds & constraints ──────────────────────────────────────────────────
    lb = -max_weight if allow_short else min_weight
    ub = max_weight
    bounds = [(lb, ub)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def portfolio_return(w): return float(w @ mu)
    def portfolio_vol(w):    return float(np.sqrt(w @ sigma @ w))
    def portfolio_sharpe(w): return -(portfolio_return(w) - rf) / (portfolio_vol(w) + EPSILON)

    w0 = np.ones(n) / n      # equal-weight starting point

    # ── Named portfolios ──────────────────────────────────────────────────────
    portfolios = {}

    # 1. Equal weight
    portfolios["equal_weight"] = _build_portfolio(
        "Equal Weight", w0, tickers, mu, sigma, rf,
        note="Baseline equal allocation"
    )

    # 2. Minimum variance
    res_mv = minimize(portfolio_vol, w0, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 1000})
    if res_mv.success:
        portfolios["min_variance"] = _build_portfolio(
            "Minimum Variance", res_mv.x, tickers, mu, sigma, rf,
            note="Lowest possible portfolio volatility"
        )

    # 3. Maximum Sharpe (Tangency portfolio)
    res_sr = minimize(portfolio_sharpe, w0, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 1000})
    if res_sr.success:
        portfolios["max_sharpe"] = _build_portfolio(
            "Maximum Sharpe", res_sr.x, tickers, mu, sigma, rf,
            note="Highest risk-adjusted return (tangency portfolio)"
        )

    # 4. Maximum return (fully in highest-return asset)
    res_mr = minimize(lambda w: -portfolio_return(w), w0, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 1000})
    if res_mr.success:
        portfolios["max_return"] = _build_portfolio(
            "Maximum Return", res_mr.x, tickers, mu, sigma, rf,
            note="Highest expected return (concentrated)"
        )

    # 5. Risk-parity
    rp_weights = _risk_parity(sigma, n)
    portfolios["risk_parity"] = _build_portfolio(
        "Risk Parity", rp_weights, tickers, mu, sigma, rf,
        note="Equal risk contribution per asset"
    )

    # ── Efficient frontier ────────────────────────────────────────────────────
    frontier = _compute_frontier(mu, sigma, rf, tickers, bounds, n_frontier_points)

    return {
        "portfolios":  portfolios,
        "frontier":    frontier,
        "tickers":     tickers,
        "constraints": {
            "allow_short": allow_short,
            "max_weight":  max_weight,
            "min_weight":  min_weight,
        },
    }


# ── Portfolio builder ─────────────────────────────────────────────────────────

def _build_portfolio(
    name: str,
    weights: np.ndarray,
    tickers: list,
    mu: np.ndarray,
    sigma: np.ndarray,
    rf: float,
    note: str = "",
) -> dict:
    """Package a weight vector into a full portfolio metrics dict."""
    weights = np.clip(weights, -1, 1)
    weights /= weights.sum()            # renormalise

    ret = float(weights @ mu)
    vol = float(np.sqrt(weights @ sigma @ weights))
    sr  = (ret - rf) / (vol + EPSILON)

    # Component contribution to variance
    marginal = sigma @ weights
    contrib  = weights * marginal / (vol ** 2 + EPSILON)

    return {
        "name":        name,
        "note":        note,
        "weights":     dict(zip(tickers, [round(float(w), 6) for w in weights])),
        "return":      round(ret, 6),
        "volatility":  round(vol, 6),
        "sharpe":      round(sr, 4),
        "variance":    round(vol ** 2, 8),
        "risk_contributions": dict(zip(tickers, [round(float(c), 6) for c in contrib])),
    }


# ── Efficient frontier ────────────────────────────────────────────────────────

def _compute_frontier(
    mu: np.ndarray,
    sigma: np.ndarray,
    rf: float,
    tickers: list,
    bounds: list,
    n_points: int,
) -> list[dict]:
    """Sweep target returns and find minimum-variance portfolio at each level."""
    n = len(mu)
    w0 = np.ones(n) / n
    base_constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    ret_min = float(mu.min()) * 0.8
    ret_max = float(mu.max()) * 1.1
    target_returns = np.linspace(ret_min, ret_max, n_points)

    frontier = []
    for target in target_returns:
        constraints = base_constraints + [
            {"type": "eq", "fun": lambda w, t=target: w @ mu - t}
        ]
        res = minimize(
            lambda w: float(np.sqrt(w @ sigma @ w)),
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 500},
        )
        if res.success and res.fun > 0:
            w = res.x / res.x.sum()
            vol = float(res.fun)
            ret = float(w @ mu)
            sr  = (ret - rf) / (vol + EPSILON)
            frontier.append({
                "volatility": round(vol, 6),
                "return":     round(ret, 6),
                "sharpe":     round(sr, 4),
                "weights":    dict(zip(tickers, [round(float(x), 4) for x in w])),
            })

    # Sort by volatility for a clean curve
    frontier.sort(key=lambda x: x["volatility"])
    return frontier


# ── Risk parity ───────────────────────────────────────────────────────────────

def _risk_parity(sigma: np.ndarray, n: int) -> np.ndarray:
    """Find weights that equalise each asset's risk contribution."""
    target_risk = np.ones(n) / n

    def objective(w):
        w = np.maximum(w, EPSILON)
        vol = np.sqrt(w @ sigma @ w)
        rc  = (w * (sigma @ w)) / (vol + EPSILON)
        rc_norm = rc / rc.sum()
        return float(np.sum((rc_norm - target_risk) ** 2))

    bounds = [(EPSILON, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    w0 = np.ones(n) / n
    res = minimize(objective, w0, method="SLSQP",
                   bounds=bounds, constraints=constraints,
                   options={"ftol": 1e-12, "maxiter": 2000})
    w = res.x if res.success else w0
    return w / w.sum()


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Synthetic test — avoids needing live data
    np.random.seed(42)
    n = 4
    tickers = ["AAPL", "MSFT", "GOOGL", "JPM"]
    mu = np.array([0.12, 0.15, 0.11, 0.09])
    # Build a positive semi-definite covariance matrix
    A = np.random.randn(n, n)
    sigma = (A @ A.T) / (n * 10)

    mock_data = {
        "tickers":        tickers,
        "annual_returns": pd.Series(mu, index=tickers),
        "cov_matrix":     pd.DataFrame(sigma, index=tickers, columns=tickers),
        "risk_free_rate": 0.043,
    }

    result = run_mvo(mock_data, n_frontier_points=30)

    for name, p in result["portfolios"].items():
        print(f"{p['name']}: return={p['return']:.2%}  vol={p['volatility']:.2%}  sharpe={p['sharpe']:.2f}")
    print(f"\nFrontier points: {len(result['frontier'])}")
