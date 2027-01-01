"""Insurance scoring metrics: deviance, calibration, Lorenz curve, Gini."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_tweedie_deviance


def poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-12, None)
    # d = 2 * (y log(y/mu) - (y-mu)), with 0*log(0) = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(y_true > 0, y_true * np.log(y_true / y_pred), 0.0)
    dev = 2.0 * (log_term - (y_true - y_pred))
    return float(np.mean(dev))


def gamma_deviance(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray | None = None) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-12, None)
    dev = 2.0 * (np.log(y_pred / y_true) + y_true / y_pred - 1.0)
    if weights is None:
        return float(np.mean(dev))
    weights = np.asarray(weights, dtype=float)
    return float(np.average(dev, weights=weights))


def tweedie_deviance(y_true: np.ndarray, y_pred: np.ndarray, power: float = 1.5, weights=None) -> float:
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-12, None)
    return float(
        mean_tweedie_deviance(
            y_true,
            y_pred,
            sample_weight=weights,
            power=power,
        )
    )


def lorenz_curve(
    losses: np.ndarray,
    scores: np.ndarray,
    exposure: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exposure-weighted ordered Lorenz curve and Gini.

    Policies are sorted from lowest to highest predicted score. A useful
    tariff puts a smaller share of losses on the left of the curve, so the
    curve bows below the diagonal and the Gini coefficient is positive.
    """
    losses = np.asarray(losses, dtype=float)
    scores = np.asarray(scores, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    losses = losses[order]
    exposure = exposure[order]
    cum_exp = np.concatenate([[0.0], np.cumsum(exposure) / exposure.sum()])
    total_loss = losses.sum()
    if total_loss <= 0:
        cum_loss = np.linspace(0.0, 1.0, len(cum_exp))
        return cum_exp, cum_loss, 0.0
    cum_loss = np.concatenate([[0.0], np.cumsum(losses) / total_loss])
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    area = trapz(cum_loss, cum_exp)
    gini = 1.0 - 2.0 * area
    return cum_exp, cum_loss, float(gini)


def calibration_table(
    observed_total: np.ndarray,
    predicted_total: np.ndarray,
    exposure: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "observed": np.asarray(observed_total, dtype=float),
            "predicted": np.asarray(predicted_total, dtype=float),
            "exposure": np.asarray(exposure, dtype=float),
        }
    )
    frame["score"] = frame["predicted"] / frame["exposure"].clip(lower=1e-12)
    frame["bin"] = pd.qcut(frame["score"].rank(method="first"), q=n_bins, labels=False) + 1
    rows = []
    for bin_id, grp in frame.groupby("bin"):
        exp = grp["exposure"].sum()
        rows.append(
            {
                "bin": int(bin_id),
                "n": int(len(grp)),
                "exposure": float(exp),
                "observed_rate": float(grp["observed"].sum() / exp),
                "predicted_rate": float(grp["predicted"].sum() / exp),
            }
        )
    out = pd.DataFrame(rows)
    out["obs_pred_ratio"] = out["observed_rate"] / out["predicted_rate"]
    return out


def lift_table(
    losses: np.ndarray,
    scores: np.ndarray,
    exposure: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "losses": np.asarray(losses, dtype=float),
            "scores": np.asarray(scores, dtype=float),
            "exposure": np.asarray(exposure, dtype=float),
        }
    )
    frame["bin"] = pd.qcut(frame["scores"].rank(method="first"), q=n_bins, labels=False) + 1
    portfolio_rate = frame["losses"].sum() / frame["exposure"].sum()
    rows = []
    for bin_id, grp in frame.groupby("bin"):
        exp = grp["exposure"].sum()
        rate = grp["losses"].sum() / exp
        rows.append(
            {
                "bin": int(bin_id),
                "exposure": float(exp),
                "observed_rate": float(rate),
                "lift": float(rate / portfolio_rate),
            }
        )
    return pd.DataFrame(rows)
