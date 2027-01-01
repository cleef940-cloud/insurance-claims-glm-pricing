"""End-to-end pricing analysis used by the notebook and the Makefile."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import LARGE_CLAIM_CAP, RANDOM_STATE, TARIFF_BASE, TEST_SIZE, TWEEDIE_POWER
from src.data import load_raw_tables, prepare_portfolio
from src.features import add_rating_factors, density_quintile_cuts, predictive_design
from src.metrics import (
    calibration_table,
    gamma_deviance,
    lorenz_curve,
    poisson_deviance,
    tweedie_deviance,
)
from src.models import (
    add_base_rows,
    cameron_trivedi_test,
    fit_frequency_gbm,
    fit_gamma_severity,
    fit_negative_binomial,
    fit_poisson_frequency,
    fit_severity_gbm,
    fit_tweedie_gbm,
    fit_tweedie_pure_premium,
    pearson_dispersion,
    predict_nb_counts,
    predict_poisson_counts,
    relativities_table,
)
from src.plots import (
    plot_calibration,
    plot_frequency_diagnostics,
    plot_lorenz,
    plot_model_comparison,
    plot_portfolio_overview,
    plot_relativities,
    plot_severity_distribution,
)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def impute_missing_amounts(df: pd.DataFrame, mean_severity: float) -> pd.DataFrame:
    """Assign the observed mean capped severity to claims with no amount record."""
    out = df.copy()
    missing_claims = (out["ClaimNb"] - out["n_sev"]).clip(lower=0)
    # After capping ClaimNb, missing claims cannot exceed the capped count.
    missing_claims = np.minimum(missing_claims, out["ClaimNb"])
    out["ClaimAmountModel"] = out["ClaimAmountCapped"] + missing_claims * mean_severity
    out["PurePremiumModel"] = out["ClaimAmountModel"] / out["Exposure"]
    return out


def run_analysis(
    root: Path | str,
    data_dir: Path | str | None = None,
) -> dict:
    root = Path(root)
    figures = root / "figures"
    outputs = root / "outputs"
    figures.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir) if data_dir is not None else root / "data"

    freq, sev = load_raw_tables(data_dir)
    portfolio, audit = prepare_portfolio(freq, sev)
    portfolio = add_rating_factors(portfolio)

    train, test = train_test_split(
        portfolio,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=portfolio["HasClaim"],
    )
    train = train.copy()
    test = test.copy()
    density_cuts = density_quintile_cuts(train["Density"])
    train = add_rating_factors(train, density_cuts=density_cuts)
    test = add_rating_factors(test, density_cuts=density_cuts)

    # Mean severity used only for the missing-amount sensitivity, estimated on train.
    train_sev_claims = train.loc[train["n_sev"] > 0, "ClaimAmountCapped"].sum()
    train_n_sev = train.loc[train["n_sev"] > 0, "n_sev"].sum()
    train_mean_sev = float(train_sev_claims / train_n_sev)
    train = impute_missing_amounts(train, train_mean_sev)
    test = impute_missing_amounts(test, train_mean_sev)

    # --- Frequency ---
    poisson = fit_poisson_frequency(train)
    train_mu = predict_poisson_counts(poisson, train)
    test_mu = predict_poisson_counts(poisson, test)
    dispersion = pearson_dispersion(poisson)
    ct_test = cameron_trivedi_test(train["ClaimNb"].to_numpy(), train_mu)

    nb = fit_negative_binomial(train, poisson)
    test_mu_nb = predict_nb_counts(nb, test, poisson)

    freq_rel = add_base_rows(
        relativities_table(poisson, quasi_scale=dispersion),
        TARIFF_BASE,
    )

    # --- Severity on policies with a recorded amount ---
    train_sev = train.loc[train["n_sev"] > 0].copy()
    test_sev = test.loc[test["n_sev"] > 0].copy()
    gamma = fit_gamma_severity(train_sev)
    test_sev_hat = np.asarray(gamma.predict(test_sev), dtype=float)
    gamma_disp = float(gamma.pearson_chi2 / gamma.df_resid)

    # --- Frequency-severity pure premium ---
    # Use predicted annual frequency * predicted severity.
    test_freq_rate = test_mu / test["Exposure"].to_numpy()
    test_sev_all = np.asarray(gamma.predict(test), dtype=float)
    glm_pp = test_freq_rate * test_sev_all

    # --- Tweedie pure premium on the imputed capped loss cost ---
    tweedie = fit_tweedie_pure_premium(train, power=TWEEDIE_POWER)
    tweedie_pp = np.asarray(tweedie.predict(test), dtype=float)

    # --- Gradient boosting benchmark ---
    X_train = predictive_design(train)
    X_test = predictive_design(test)
    # Align columns in case a rare dummy is missing.
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    freq_gbm = fit_frequency_gbm(
        X_train,
        train["ClaimNb"].to_numpy() / train["Exposure"].to_numpy(),
        train["Exposure"].to_numpy(),
        RANDOM_STATE,
    )
    sev_gbm = fit_severity_gbm(
        predictive_design(train_sev).reindex(columns=X_train.columns, fill_value=0.0),
        train_sev["AvgSeverityCapped"].to_numpy(),
        train_sev["n_sev"].to_numpy(),
        RANDOM_STATE,
    )
    # LightGBM log-link boosters can understate the portfolio mean on heavy-tailed
    # insurance losses. A train-set balance correction restores the observed level
    # without changing the ranking used for the Gini coefficient.
    train_freq_rate_hat = np.clip(freq_gbm.predict(X_train), 1e-8, None)
    freq_balance = (train["ClaimNb"].sum() / train["Exposure"].sum()) / np.average(
        train_freq_rate_hat, weights=train["Exposure"]
    )
    X_train_sev = predictive_design(train_sev).reindex(columns=X_train.columns, fill_value=0.0)
    train_sev_hat = np.clip(sev_gbm.predict(X_train_sev), 1e-8, None)
    sev_balance = np.average(train_sev["AvgSeverityCapped"], weights=train_sev["n_sev"]) / np.average(
        train_sev_hat, weights=train_sev["n_sev"]
    )
    gbm_freq_rate = np.clip(freq_gbm.predict(X_test), 1e-8, None) * freq_balance
    gbm_sev = np.clip(sev_gbm.predict(X_test), 1e-8, None) * sev_balance
    gbm_pp = gbm_freq_rate * gbm_sev

    tweedie_gbm = fit_tweedie_gbm(
        X_train,
        train["PurePremiumModel"].to_numpy(),
        train["Exposure"].to_numpy(),
        RANDOM_STATE,
        TWEEDIE_POWER,
    )
    train_tweedie_hat = np.clip(tweedie_gbm.predict(X_train), 1e-8, None)
    tweedie_balance = np.average(train["PurePremiumModel"], weights=train["Exposure"]) / np.average(
        train_tweedie_hat, weights=train["Exposure"]
    )
    gbm_tweedie_pp = np.clip(tweedie_gbm.predict(X_test), 1e-8, None) * tweedie_balance

    # Intercept-only baselines
    base_freq = train["ClaimNb"].sum() / train["Exposure"].sum()
    base_pp = train["ClaimAmountModel"].sum() / train["Exposure"].sum()
    intercept_counts = np.full(len(test), base_freq) * test["Exposure"].to_numpy()
    intercept_pp = np.full(len(test), base_pp)

    # Holdout metrics
    y_counts = test["ClaimNb"].to_numpy()
    y_loss = test["ClaimAmountModel"].to_numpy()
    exposure = test["Exposure"].to_numpy()
    y_pp = test["PurePremiumModel"].to_numpy()

    metrics = {
        "frequency": {
            "intercept_poisson_deviance": poisson_deviance(y_counts, intercept_counts),
            "glm_poisson_deviance": poisson_deviance(y_counts, test_mu),
            "nb_poisson_deviance": poisson_deviance(y_counts, test_mu_nb),
            "gbm_poisson_deviance": poisson_deviance(y_counts, gbm_freq_rate * exposure),
            "gbm_frequency_balance": float(freq_balance),
            "glm_mean_claim": float(test_mu.mean()),
            "observed_mean_claim": float(y_counts.mean()),
        },
        "severity": {
            "n_test_policies": int(len(test_sev)),
            "gamma_deviance": gamma_deviance(
                test_sev["AvgSeverityCapped"].to_numpy(),
                test_sev_hat,
                weights=test_sev["n_sev"].to_numpy(),
            ),
            "gbm_gamma_deviance": gamma_deviance(
                test_sev["AvgSeverityCapped"].to_numpy(),
                np.clip(
                    sev_gbm.predict(
                        predictive_design(test_sev).reindex(columns=X_train.columns, fill_value=0.0)
                    ),
                    1e-8,
                    None,
                )
                * sev_balance,
                weights=test_sev["n_sev"].to_numpy(),
            ),
            "gbm_severity_balance": float(sev_balance),
            "gbm_frequency_balance": float(freq_balance),
            "gbm_tweedie_balance": float(tweedie_balance),
            "observed_mean": float(
                np.average(test_sev["AvgSeverityCapped"], weights=test_sev["n_sev"])
            ),
            "glm_mean": float(np.average(test_sev_hat, weights=test_sev["n_sev"])),
        },
        "pure_premium": {},
    }

    models_pp = {
        "Intercept only": intercept_pp,
        "GLM frequency-severity": glm_pp,
        "Tweedie GLM": tweedie_pp,
        "Gradient boosting": gbm_pp,
        "Tweedie GBM": gbm_tweedie_pp,
    }
    comparison_rows = []
    lorenz_curves = {}
    calib_tables = {}
    for name, pred in models_pp.items():
        pred = np.clip(np.asarray(pred, dtype=float), 1e-8, None)
        pred_total = pred * exposure
        dev = tweedie_deviance(y_pp, pred, power=TWEEDIE_POWER, weights=exposure)
        mae = float(np.average(np.abs(y_pp - pred), weights=exposure))
        x, y, gini = lorenz_curve(y_loss, pred, exposure)
        comparison_rows.append(
            {
                "model": name,
                "tweedie_deviance": dev,
                "mae": mae,
                "gini": gini,
                "mean_predicted": float(np.average(pred, weights=exposure)),
                "mean_observed": float(np.average(y_pp, weights=exposure)),
            }
        )
        if name in {"GLM frequency-severity", "Tweedie GLM", "Tweedie GBM"}:
            label = "Gradient boosting" if name == "Tweedie GBM" else name
            calib_tables[label] = calibration_table(y_loss, pred_total, exposure)
            lorenz_curves[label] = (x, y, gini)

    comparison = pd.DataFrame(comparison_rows)
    metrics["pure_premium"] = comparison.to_dict(orient="records")

    # Relativities for the tariff memo
    freq_rel.to_csv(outputs / "frequency_relativities.csv", index=False)
    sev_rel = add_base_rows(relativities_table(gamma, quasi_scale=gamma_disp), TARIFF_BASE)
    sev_rel.to_csv(outputs / "severity_relativities.csv", index=False)
    comparison.to_csv(outputs / "model_comparison.csv", index=False)
    for name, table in calib_tables.items():
        slug = name.lower().replace(" ", "_").replace("-", "_")
        table.to_csv(outputs / f"calibration_{slug}.csv", index=False)

    # Figures
    plot_portfolio_overview(portfolio, figures / "01_portfolio_overview.png")
    plot_severity_distribution(
        sev.loc[sev["IDpol"].isin(set(portfolio["IDpol"])), "ClaimAmount"],
        figures / "02_severity_distribution.png",
        LARGE_CLAIM_CAP,
    )
    plot_relativities(
        freq_rel,
        figures / "03_frequency_relativities.png",
        "Frequency relativities with quasi-Poisson 95% CIs",
    )
    plot_frequency_diagnostics(
        train_mu,
        train["ClaimNb"].to_numpy(),
        train["Exposure"].to_numpy(),
        figures / "04_frequency_diagnostics.png",
    )
    plot_lorenz(lorenz_curves, figures / "05_lorenz_gini.png")
    plot_calibration(calib_tables, figures / "06_calibration.png")
    plot_model_comparison(
        comparison.loc[comparison["model"] != "Intercept only"],
        figures / "07_model_comparison.png",
    )

    # Key tariff extracts for the memo
    def _rel(frame, factor, level):
        hit = frame.loc[(frame["factor"] == factor) & (frame["level"] == level)]
        if hit.empty:
            return None
        row = hit.iloc[0]
        return {
            "relativity": float(row["relativity"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
        }

    results = {
        "audit": audit,
        "split": {
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_mean_capped_severity": train_mean_sev,
        },
        "frequency_fit": {
            "nobs": int(poisson.nobs),
            "df_resid": float(poisson.df_resid),
            "aic": float(poisson.aic),
            "deviance": float(poisson.deviance),
            "pearson_chi2": float(poisson.pearson_chi2),
            "pearson_dispersion": dispersion,
            "cameron_trivedi": ct_test,
            "nb_alpha": nb["alpha"],
            "nb_aic": nb["aic"],
            "nb_converged": nb["converged"],
            "poisson_aic": float(poisson.aic),
            "base_annual_frequency": float(np.exp(poisson.params["Intercept"])),
        },
        "severity_fit": {
            "nobs": int(gamma.nobs),
            "aic": float(gamma.aic),
            "pearson_dispersion": gamma_disp,
            "base_severity": float(np.exp(gamma.params["Intercept"])),
        },
        "tweedie_fit": {
            "nobs": int(tweedie.nobs),
            "aic": float(tweedie.aic),
            "power": TWEEDIE_POWER,
            "base_pure_premium": float(np.exp(tweedie.params["Intercept"])),
        },
        "metrics": metrics,
        "key_relativities": {
            "young_18_20": _rel(freq_rel, "DrivAgeBand", "18-20"),
            "age_66_plus": _rel(freq_rel, "DrivAgeBand", "66+"),
            "bonus_101_plus": _rel(freq_rel, "BonusMalusBand", "101+"),
            "area_f": _rel(freq_rel, "Area", "F"),
            "veh_age_0": _rel(freq_rel, "VehAgeBand", "0"),
        },
        "comparison": comparison.to_dict(orient="records"),
    }
    with open(outputs / "results.json", "w", encoding="utf-8") as fh:
        json.dump(_jsonable(results), fh, indent=2)
    return results
