"""Rating-factor engineering for tariff and predictive models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    BONUS_BINS,
    BONUS_LABELS,
    DRIV_AGE_BINS,
    DRIV_AGE_LABELS,
    POWER_BINS,
    POWER_LABELS,
    TARIFF_BASE,
    VEH_AGE_BINS,
    VEH_AGE_LABELS,
)

TARIFF_FACTORS = [
    "DrivAgeBand",
    "VehAgeBand",
    "BonusMalusBand",
    "VehPowerBand",
    "DensityBand",
    "Area",
    "VehBrand",
    "VehGas",
    "Region",
]

PREDICTIVE_NUMERIC = [
    "DrivAge",
    "DrivAgeSq",
    "VehAge",
    "BonusMalus",
    "VehPower",
    "LogDensity",
]
PREDICTIVE_CATEG = ["Area", "VehBrand", "VehGas", "Region"]


def density_quintile_cuts(density: pd.Series) -> np.ndarray:
    _, bins = pd.qcut(density, q=5, retbins=True, duplicates="drop")
    bins = np.asarray(bins, dtype=float)
    bins[0] = -np.inf
    bins[-1] = np.inf
    return bins


def add_rating_factors(df: pd.DataFrame, density_cuts: np.ndarray | None = None) -> pd.DataFrame:
    out = df.copy()
    out["DrivAgeBand"] = pd.cut(
        out["DrivAge"], bins=DRIV_AGE_BINS, labels=DRIV_AGE_LABELS, right=True
    ).astype(str)
    out["VehAgeBand"] = pd.cut(
        out["VehAge"], bins=VEH_AGE_BINS, labels=VEH_AGE_LABELS, right=True
    ).astype(str)
    out["BonusMalusBand"] = pd.cut(
        out["BonusMalus"], bins=BONUS_BINS, labels=BONUS_LABELS, right=True
    ).astype(str)
    out["VehPowerBand"] = pd.cut(
        out["VehPower"], bins=POWER_BINS, labels=POWER_LABELS, right=True
    ).astype(str)
    out["LogDensity"] = np.log(out["Density"].clip(lower=1.0))
    if density_cuts is None:
        density_cuts = density_quintile_cuts(out["Density"])
    out["DensityBand"] = pd.cut(
        out["Density"], bins=density_cuts, labels=["Q1", "Q2", "Q3", "Q4", "Q5"]
    ).astype(str)
    out["DrivAgeSq"] = (out["DrivAge"] / 10.0) ** 2
    out["BonusMalus"] = out["BonusMalus"].clip(upper=150)
    out["VehAge"] = out["VehAge"].clip(upper=20)
    for col in TARIFF_FACTORS + PREDICTIVE_CATEG:
        out[col] = out[col].astype(str)
    return out


def tariff_formula(response: str, extra: str = "") -> str:
    terms = []
    for factor in TARIFF_FACTORS:
        base = TARIFF_BASE[factor]
        terms.append(f"C({factor}, Treatment(reference='{base}'))")
    rhs = " + ".join(terms)
    if extra:
        rhs = f"{rhs} + {extra}"
    return f"{response} ~ {rhs}"


def predictive_design(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot design matrix for sklearn / LightGBM models."""
    numeric = df[PREDICTIVE_NUMERIC].astype(float)
    dummies = pd.get_dummies(df[PREDICTIVE_CATEG], drop_first=True, dtype=float)
    return pd.concat([numeric.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
