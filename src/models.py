"""GLM, overdispersion, and gradient-boosting estimators."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lightgbm import LGBMRegressor
from scipy.stats import norm
from statsmodels.discrete.discrete_model import NegativeBinomial

from src.config import TWEEDIE_POWER
from src.features import tariff_formula


def _as_float(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = out[col].astype(float)
    return out


def fit_poisson_frequency(train: pd.DataFrame):
    formula = tariff_formula("ClaimNb")
    model = smf.glm(
        formula=formula,
        data=train,
        family=sm.families.Poisson(link=sm.families.links.Log()),
        offset=np.log(train["Exposure"].to_numpy()),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(maxiter=100, disp=0)
    return result


def predict_poisson_counts(result, data: pd.DataFrame) -> np.ndarray:
    mu_rate = result.predict(data, offset=np.zeros(len(data)))
    # formula predict without offset returns the rate; multiply by exposure.
    # statsmodels GLMResults.predict uses offset 0 if not supplied.
    return np.asarray(mu_rate, dtype=float) * data["Exposure"].to_numpy()


def pearson_dispersion(result) -> float:
    return float(result.pearson_chi2 / result.df_resid)


def cameron_trivedi_test(y: np.ndarray, mu: np.ndarray) -> dict:
    """Cameron-Trivedi NB2 auxiliary regression.

    Under equidispersion, E[(Y-mu)^2 - Y] = 0. Under NB2, that quantity
    equals alpha * mu^2. The slope from regressing (Y-mu)^2 - Y on mu^2
    is therefore an estimate of alpha; a positive significant slope
    rejects the Poisson variance assumption.
    """
    y = np.asarray(y, dtype=float)
    mu = np.clip(np.asarray(mu, dtype=float), 1e-12, None)
    z = (y - mu) ** 2 - y
    ols = sm.OLS(z, mu ** 2).fit()
    return {
        "alpha_hat": float(ols.params[0]),
        "alpha_se": float(ols.bse[0]),
        "alpha_pvalue": float(ols.pvalues[0]),
    }


def fit_negative_binomial(train: pd.DataFrame, poisson_result) -> dict:
    """NB2 MLE with the same tariff design and exposure offset."""
    y, X = _nb_design(train, poisson_result)
    offset = np.log(train["Exposure"].to_numpy())
    model = NegativeBinomial(y, X, offset=offset, loglike_method="nb2")
    start = np.append(np.asarray(poisson_result.params, dtype=float), 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(start_params=start, maxiter=200, disp=0, method="newton")
    alpha = float(result.params[-1])
    return {
        "result": result,
        "alpha": alpha,
        "aic": float(result.aic),
        "llf": float(result.llf),
        "converged": bool(result.mle_retvals.get("converged", False)),
    }


def _nb_design(data: pd.DataFrame, poisson_result):
    from patsy import build_design_matrices, dmatrix

    formula = tariff_formula("ClaimNb").split("~", 1)[1]
    # Rebuild the same treatment-coded design used by the Poisson GLM.
    X_train = dmatrix(formula, poisson_result.model.data.frame, return_type="dataframe")
    X = build_design_matrices([X_train.design_info], data, return_type="dataframe")[0]
    y = data["ClaimNb"].to_numpy()
    return y, np.asarray(X, dtype=float)


def predict_nb_counts(nb_bundle: dict, data: pd.DataFrame, poisson_result) -> np.ndarray:
    result = nb_bundle["result"]
    _, X = _nb_design(data, poisson_result)
    mu = result.predict(X, offset=np.log(data["Exposure"].to_numpy()))
    return np.asarray(mu, dtype=float)


def fit_gamma_severity(train_sev: pd.DataFrame):
    formula = tariff_formula("AvgSeverityCapped")
    model = smf.glm(
        formula=formula,
        data=train_sev,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        var_weights=train_sev["n_sev"].to_numpy(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(maxiter=100, disp=0)
    return result


def fit_tweedie_pure_premium(train: pd.DataFrame, power: float = TWEEDIE_POWER):
    formula = tariff_formula("PurePremiumModel")
    model = smf.glm(
        formula=formula,
        data=train,
        family=sm.families.Tweedie(var_power=power, link=sm.families.links.Log()),
        var_weights=train["Exposure"].to_numpy(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(maxiter=100, disp=0)
    return result


def relativities_table(result, quasi_scale: float | None = None) -> pd.DataFrame:
    """Exponentiated GLM coefficients with Wald intervals.

    If quasi_scale is given, standard errors are multiplied by sqrt(scale),
    which is the usual quasi-Poisson / quasi-likelihood correction.
    """
    params = result.params
    bse = result.bse.copy()
    if quasi_scale is not None:
        bse = bse * np.sqrt(quasi_scale)
    rows = []
    for name, beta in params.items():
        if name == "Intercept":
            continue
        se = float(bse[name])
        rel = float(np.exp(beta))
        rows.append(
            {
                "term": name,
                "coef": float(beta),
                "se": se,
                "relativity": rel,
                "ci_low": float(np.exp(beta - 1.96 * se)),
                "ci_high": float(np.exp(beta + 1.96 * se)),
                "pvalue": float(2 * (1 - norm.cdf(abs(beta / se)))) if se > 0 else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    parsed = out["term"].str.extract(r"C\((?P<factor>[^,]+).*?\[T\.(?P<level>[^\]]+)\]")
    out["factor"] = parsed["factor"]
    out["level"] = parsed["level"]
    return out


def add_base_rows(rel: pd.DataFrame, bases: dict[str, str]) -> pd.DataFrame:
    extra = []
    for factor, level in bases.items():
        extra.append(
            {
                "term": f"{factor}[{level}]",
                "coef": 0.0,
                "se": 0.0,
                "relativity": 1.0,
                "ci_low": 1.0,
                "ci_high": 1.0,
                "pvalue": np.nan,
                "factor": factor,
                "level": level,
            }
        )
    return pd.concat([pd.DataFrame(extra), rel], ignore_index=True)


def fit_frequency_gbm(X_train: pd.DataFrame, y_rate: np.ndarray, exposure: np.ndarray, seed: int):
    model = LGBMRegressor(
        objective="poisson",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_rate, sample_weight=exposure)
    return model


def fit_severity_gbm(X_train: pd.DataFrame, y: np.ndarray, weights: np.ndarray, seed: int):
    model = LGBMRegressor(
        objective="gamma",
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return model


def fit_tweedie_gbm(X_train: pd.DataFrame, y_rate: np.ndarray, exposure: np.ndarray, seed: int, power: float):
    model = LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=power,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_rate, sample_weight=exposure)
    return model
