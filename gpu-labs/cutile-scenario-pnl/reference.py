"""Synthetic factor shocks and an FP64 reference for linear scenario P&L."""

import json

import numpy as np


def make_case(scenarios, factors, portfolios, seed):
    """Return shocks [bp], exposures [USD/bp] and population factor covariance [bp²].

    Each exposure is a signed first-order sensitivity to a one-basis-point
    *increase*. Asset prices, higher-order sensitivities and a historical fit
    are outside this synthetic fixture.
    """
    if min(scenarios, factors, portfolios) < 1:
        raise ValueError("scenarios, factors and portfolios must be positive")

    # Independent streams keep the same exposures when scenario count changes.
    shocks_seed, exposures_seed = np.random.SeedSequence(seed).spawn(2)
    shocks_rng = np.random.default_rng(shocks_seed)
    exposures_rng = np.random.default_rng(exposures_seed)

    indices = np.arange(factors)
    vol_bp = np.linspace(10.0, 30.0, factors)
    correlation = 0.55 ** np.abs(indices[:, None] - indices[None, :])
    covariance = np.outer(vol_bp, vol_bp) * correlation
    lower = np.linalg.cholesky(covariance)
    shocks = shocks_rng.standard_normal((scenarios, factors)) @ lower.T
    weights = exposures_rng.uniform(100.0, 1000.0, (factors, portfolios))
    weights *= exposures_rng.choice([-1.0, 1.0], size=weights.shape)
    return (np.ascontiguousarray(shocks, dtype=np.float32),
            np.ascontiguousarray(weights, dtype=np.float32), covariance)


def portfolio_covariance(weights, factor_covariance):
    """Map population factor covariance through signed exposures into USD²."""
    weights = np.asarray(weights, dtype=np.float64)
    return weights.T @ factor_covariance @ weights


def covariance_check(scenarios=65536, factors=16, portfolios=8, seed=616):
    """Measure finite-sample deviation from the analytic portfolio covariance."""
    if scenarios < 2:
        raise ValueError("sample covariance requires at least two scenarios")
    shocks, weights, covariance = make_case(scenarios, factors, portfolios, seed)
    pnl = shocks.astype(np.float64) @ weights.astype(np.float64)
    observed = np.atleast_2d(np.cov(pnl, rowvar=False, ddof=1))
    expected = portfolio_covariance(weights, covariance)
    error = np.linalg.norm(observed - expected, ord="fro") / np.linalg.norm(expected, ord="fro")
    return {"scenarios": scenarios, "factors": factors, "portfolios": portfolios,
            "seed": seed, "relative_frobenius_error": float(error)}


if __name__ == "__main__":
    print(json.dumps(covariance_check(), indent=2))
