#!/usr/bin/env python3
"""Build the self-contained analysis notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "analysis.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


cells = []

cells.append(md("""
# French motor third-party liability: GLM pricing

This notebook builds a technical premium for a French motor third-party liability book. The pricing team needs three things:

1. An exposure-adjusted claim-frequency tariff.
2. A severity model for the cost of a claim.
3. A pure-premium view that can be compared with a gradient-boosting benchmark.

The data are the public `freMTPL2freq` and `freMTPL2sev` tables. Every figure and table below is produced from those files. Nothing in this notebook is simulated.
"""))

cells.append(md("""
## 0. Setup

The next cell installs any missing packages so the notebook can run on Kaggle with internet enabled. Data are read from the public OpenML parquet URLs. If the Kaggle dataset [freMTPL2 - French Motor TPL Insurance Claims Data](https://www.kaggle.com/datasets/karansarpal/fremtpl2-french-motor-tpl-insurance-claims) is attached, those CSVs are used instead.
"""))

cells.append(code("""
import importlib.util
import subprocess
import sys

REQUIRED = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "sklearn": "scikit-learn",
    "statsmodels": "statsmodels",
    "lightgbm": "lightgbm",
    "pyarrow": "pyarrow",
}

missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    print("Installed:", ", ".join(missing))
else:
    print("All required packages are already available.")
"""))

cells.append(code("""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lightgbm import LGBMRegressor
from scipy.stats import norm
from sklearn.metrics import mean_tweedie_deviance
from sklearn.model_selection import train_test_split
from statsmodels.discrete.discrete_model import NegativeBinomial

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CLAIM_NB_CAP = 4
EXPOSURE_CAP = 1.0
LARGE_CLAIM_CAP = 100_000.0
TWEEDIE_POWER = 1.5

TARIFF_BASE = {
    "DrivAgeBand": "41-50",
    "VehAgeBand": "6-10",
    "BonusMalusBand": "50",
    "VehPowerBand": "6",
    "Area": "C",
    "VehBrand": "B12",
    "VehGas": "Regular",
    "Region": "R24",
    "DensityBand": "Q3",
}
TARIFF_FACTORS = list(TARIFF_BASE)
PREDICTIVE_NUMERIC = ["DrivAge", "DrivAgeSq", "VehAge", "BonusMalus", "VehPower", "LogDensity"]
PREDICTIVE_CATEG = ["Area", "VehBrand", "VehGas", "Region"]

FREQ_PARQUET_URL = "https://data.openml.org/datasets/0004/41214/dataset_41214.pq"
SEV_PARQUET_URL = "https://data.openml.org/datasets/0004/41215/dataset_41215.pq"
KAGGLE_FREQ = Path("/kaggle/input/fremtpl2-french-motor-tpl-insurance-claims/freMTPL2freq.csv")
KAGGLE_SEV = Path("/kaggle/input/fremtpl2-french-motor-tpl-insurance-claims/freMTPL2sev.csv")

NOTEBOOK_DIR = Path.cwd()
ROOT = NOTEBOOK_DIR if (NOTEBOOK_DIR / "data").exists() or (NOTEBOOK_DIR / "figures").exists() else NOTEBOOK_DIR.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
})
NAVY, TEAL, RUST, SLATE = "#1f4e79", "#2a9d8f", "#c44536", "#4a5568"
print("Figure directory:", FIG_DIR)
"""))

cells.append(md("""
## 1. Load and audit the portfolio

`freMTPL2freq` has one row per policy: exposure in years, claim count, and rating factors. `freMTPL2sev` has one row per claim amount. The two tables join on `IDpol`.

Cleaning follows the published case study of Noll, Salzmann and Wuthrich (2018):

- Cap `ClaimNb` at 4. A few policies report implausible counts.
- Cap `Exposure` at 1 year. A few records exceed one year.
- Cap each claim at 100,000 before aggregation. The excess is treated as a large-claim loading, not as attritional severity.

Two data-quality issues are material for pricing:

- 195 severity rows do not match a frequency policy and are dropped.
- Several thousand policies report a claim but have no matching amount. Frequency uses the reported count. Severity uses policies with a recorded amount. Pure premium imputes the training-set mean capped severity for missing amounts, so those claims are not treated as zero-cost.
"""))

cells.append(code("""
def read_source(kaggle_path, parquet_url, local_names):
    if kaggle_path.exists():
        return pd.read_csv(kaggle_path)
    for folder in [ROOT / "data", Path("data"), Path("../data")]:
        for name in local_names:
            path = folder / name
            if path.exists():
                return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return pd.read_parquet(parquet_url)

freq = read_source(KAGGLE_FREQ, FREQ_PARQUET_URL, ["fremtpl2freq.parquet", "freMTPL2freq.csv"])
sev = read_source(KAGGLE_SEV, SEV_PARQUET_URL, ["fremtpl2sev.parquet", "freMTPL2sev.csv"])

for frame in (freq, sev):
    for col in frame.columns:
        if frame[col].dtype == object or str(frame[col].dtype) == "string":
            frame[col] = frame[col].astype(str).str.strip("'").str.strip('"')
    frame["IDpol"] = frame["IDpol"].astype(np.int64)

print("Frequency table:", freq.shape)
print("Severity table:", sev.shape)
freq.head()
"""))

cells.append(code("""
unmatched = sev.loc[~sev["IDpol"].isin(set(freq["IDpol"]))]
sev_matched = sev.loc[sev["IDpol"].isin(set(freq["IDpol"]))].copy()
sev_matched["ClaimAmountCapped"] = sev_matched["ClaimAmount"].clip(upper=LARGE_CLAIM_CAP)
sev_agg = sev_matched.groupby("IDpol", as_index=False).agg(
    n_sev=("ClaimAmount", "size"),
    ClaimAmount=("ClaimAmount", "sum"),
    ClaimAmountCapped=("ClaimAmountCapped", "sum"),
)

df = freq.merge(sev_agg, on="IDpol", how="left")
df["n_sev"] = df["n_sev"].fillna(0).astype(int)
df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0)
df["ClaimAmountCapped"] = df["ClaimAmountCapped"].fillna(0.0)
df["ClaimNbRaw"] = df["ClaimNb"].astype(int)
df["ExposureRaw"] = df["Exposure"].astype(float)
df["ClaimNb"] = df["ClaimNbRaw"].clip(upper=CLAIM_NB_CAP)
df["Exposure"] = df["ExposureRaw"].clip(upper=EXPOSURE_CAP)
df["HasClaim"] = (df["ClaimNb"] > 0).astype(int)
df["MissingAmount"] = ((df["ClaimNb"] > 0) & (df["n_sev"] == 0)).astype(int)
df["AvgSeverityCapped"] = np.where(df["n_sev"] > 0, df["ClaimAmountCapped"] / df["n_sev"], np.nan)

audit = pd.Series({
    "Policies": len(df),
    "Exposure-years": df["Exposure"].sum(),
    "Claims after cap": df["ClaimNb"].sum(),
    "Claim frequency": df["ClaimNb"].sum() / df["Exposure"].sum(),
    "Policies with a claim": df["HasClaim"].mean(),
    "Policies with claim but no amount": int(df["MissingAmount"].sum()),
    "Unmatched severity rows": len(unmatched),
    "Unmatched severity amount": unmatched["ClaimAmount"].sum(),
    "Claims above 100,000": int((sev_matched["ClaimAmount"] > LARGE_CLAIM_CAP).sum()),
    "Share of claim cost above 100,000": sev_matched.loc[sev_matched["ClaimAmount"] > LARGE_CLAIM_CAP, "ClaimAmount"].sum() / sev_matched["ClaimAmount"].sum(),
    "Observed pure premium": df["ClaimAmount"].sum() / df["Exposure"].sum(),
    "Capped pure premium": df["ClaimAmountCapped"].sum() / df["Exposure"].sum(),
    "Excess loading per exposure-year": (sev_matched["ClaimAmount"] - sev_matched["ClaimAmountCapped"]).sum() / df["Exposure"].sum(),
})
audit.to_frame("value")
"""))

cells.append(md("""
## 2. Rating factors and exploratory views

Driver age, vehicle age, bonus-malus and vehicle power are banded so the GLM can be read as a multiplicative tariff. Density enters as a quintile. Area, brand, fuel and region stay categorical.

The reference cell is a driver aged 41-50, vehicle aged 6-10, bonus-malus 50, power 6, area C, brand B12, regular fuel, region R24, and density quintile Q3.
"""))

cells.append(code("""
def density_quintile_cuts(density):
    _, bins = pd.qcut(density, q=5, retbins=True, duplicates="drop")
    bins = np.asarray(bins, dtype=float)
    bins[0], bins[-1] = -np.inf, np.inf
    return bins

def add_rating_factors(frame, density_cuts=None):
    out = frame.copy()
    out["DrivAgeBand"] = pd.cut(out["DrivAge"], [17, 20, 25, 30, 40, 50, 65, 120],
                               labels=["18-20", "21-25", "26-30", "31-40", "41-50", "51-65", "66+"]).astype(str)
    out["VehAgeBand"] = pd.cut(out["VehAge"], [-0.1, 0, 2, 5, 10, 200],
                              labels=["0", "1-2", "3-5", "6-10", "11+"]).astype(str)
    out["BonusMalusBand"] = pd.cut(out["BonusMalus"], [49, 50, 60, 80, 100, 400],
                                 labels=["50", "51-60", "61-80", "81-100", "101+"]).astype(str)
    out["VehPowerBand"] = pd.cut(out["VehPower"], [3, 5, 6, 7, 9, 20],
                                labels=["4-5", "6", "7", "8-9", "10+"]).astype(str)
    out["LogDensity"] = np.log(out["Density"].clip(lower=1.0))
    if density_cuts is None:
        density_cuts = density_quintile_cuts(out["Density"])
    out["DensityBand"] = pd.cut(out["Density"], bins=density_cuts, labels=["Q1", "Q2", "Q3", "Q4", "Q5"]).astype(str)
    out["DrivAgeSq"] = (out["DrivAge"] / 10.0) ** 2
    out["BonusMalus"] = out["BonusMalus"].clip(upper=150)
    out["VehAge"] = out["VehAge"].clip(upper=20)
    for col in TARIFF_FACTORS + PREDICTIVE_CATEG:
        out[col] = out[col].astype(str)
    return out

df = add_rating_factors(df)

one_way = []
for factor, order in {
    "DrivAgeBand": ["18-20", "21-25", "26-30", "31-40", "41-50", "51-65", "66+"],
    "BonusMalusBand": ["50", "51-60", "61-80", "81-100", "101+"],
    "VehAgeBand": ["0", "1-2", "3-5", "6-10", "11+"],
}.items():
    g = df.groupby(factor)[["ClaimNb", "Exposure"]].sum().reindex(order)
    g["frequency"] = g["ClaimNb"] / g["Exposure"]
    g["factor"] = factor
    one_way.append(g.reset_index().rename(columns={factor: "level"}))
one_way = pd.concat(one_way, ignore_index=True)
one_way
"""))

cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
age = df.groupby("DrivAgeBand")[["ClaimNb", "Exposure"]].sum().reindex(["18-20", "21-25", "26-30", "31-40", "41-50", "51-65", "66+"])
age["frequency"] = age["ClaimNb"] / age["Exposure"]
axes[0].bar(age.index.astype(str), age["frequency"], color=NAVY, width=0.75)
axes[0].axhline(df["ClaimNb"].sum() / df["Exposure"].sum(), color=RUST, ls="--", lw=1.2, label="Portfolio")
axes[0].set_title("Claim frequency by driver age")
axes[0].set_xlabel("Driver age")
axes[0].set_ylabel("Claims per exposure-year")
axes[0].legend()

bm = df.groupby("BonusMalusBand")[["ClaimNb", "Exposure"]].sum().reindex(["50", "51-60", "61-80", "81-100", "101+"])
bm["frequency"] = bm["ClaimNb"] / bm["Exposure"]
axes[1].bar(bm.index.astype(str), bm["frequency"], color=TEAL, width=0.7)
axes[1].axhline(df["ClaimNb"].sum() / df["Exposure"].sum(), color=RUST, ls="--", lw=1.2, label="Portfolio")
axes[1].set_title("Claim frequency by bonus-malus")
axes[1].set_xlabel("Bonus-malus band")
axes[1].set_ylabel("Claims per exposure-year")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "01_portfolio_overview.png", bbox_inches="tight")
plt.show()
"""))

cells.append(code("""
amounts = sev_matched["ClaimAmount"]
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
axes[0].hist(amounts[amounts <= 8000], bins=50, color=NAVY, edgecolor="white")
axes[0].axvline(1204, color=RUST, ls="--", lw=1.2, label="Modal amount 1,204")
axes[0].set_title("Claim severity up to 8,000")
axes[0].set_xlabel("Claim amount")
axes[0].set_ylabel("Number of claims")
axes[0].legend()
axes[1].hist(np.log10(amounts[amounts > 0]), bins=50, color=TEAL, edgecolor="white")
axes[1].axvline(np.log10(LARGE_CLAIM_CAP), color=RUST, ls="--", lw=1.2, label="Large-claim cap 100,000")
axes[1].set_title("Claim severity on a log scale")
axes[1].set_xlabel("log10(claim amount)")
axes[1].set_ylabel("Number of claims")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "02_severity_distribution.png", bbox_inches="tight")
plt.show()
print("Modal claim amount:", float(amounts.mode().iloc[0]), "count:", int((amounts == amounts.mode().iloc[0]).sum()))
"""))

cells.append(md("""
Raw frequency is highest for drivers aged 18-20, for bonus-malus 101+, and for vehicles aged 0. The severity histogram has a spike near 1,204. That pile-up is consistent with French IRSA-IDA convention amounts, which are fixed settlements rather than individually assessed repair costs. The right tail is long: a small number of claims above 100,000 account for about a quarter of recorded claim cost.
"""))

cells.append(md("""
## 3. Holdout split

Models are fit on 80% of policies and scored on the remaining 20%. The split is stratified by whether the policy had a claim. Density quintiles are cut on the training book only.
"""))

cells.append(code("""
train, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["HasClaim"])
train, test = train.copy(), test.copy()
cuts = density_quintile_cuts(train["Density"])
train = add_rating_factors(train, density_cuts=cuts)
test = add_rating_factors(test, density_cuts=cuts)

train_mean_sev = train.loc[train["n_sev"] > 0, "ClaimAmountCapped"].sum() / train.loc[train["n_sev"] > 0, "n_sev"].sum()

def impute_missing_amounts(frame, mean_severity):
    out = frame.copy()
    missing_claims = np.minimum((out["ClaimNb"] - out["n_sev"]).clip(lower=0), out["ClaimNb"])
    out["ClaimAmountModel"] = out["ClaimAmountCapped"] + missing_claims * mean_severity
    out["PurePremiumModel"] = out["ClaimAmountModel"] / out["Exposure"]
    return out

train = impute_missing_amounts(train, train_mean_sev)
test = impute_missing_amounts(test, train_mean_sev)
print(f"Train policies: {len(train):,}   Test policies: {len(test):,}")
print(f"Train mean capped severity used for imputation: {train_mean_sev:,.2f}")
"""))

cells.append(md("""
## 4. Poisson frequency GLM

The frequency model is a Poisson GLM with log link and offset `log(Exposure)`:

\\[
\\log E[N_i] = \\log e_i + x_i^\\top \\beta
\\]

That specification models the annual claim rate and lets a six-month policy contribute half a year of exposure. Coefficients are multiplicative relativities against the reference cell.
"""))

cells.append(code("""
def tariff_formula(response):
    terms = [f"C({factor}, Treatment(reference='{TARIFF_BASE[factor]}'))" for factor in TARIFF_FACTORS]
    return response + " ~ " + " + ".join(terms)

poisson = smf.glm(
    formula=tariff_formula("ClaimNb"),
    data=train,
    family=sm.families.Poisson(link=sm.families.links.Log()),
    offset=np.log(train["Exposure"].to_numpy()),
).fit(maxiter=100, disp=0)

def predict_counts(result, data):
    return np.asarray(result.predict(data, offset=np.zeros(len(data))), dtype=float) * data["Exposure"].to_numpy()

train_mu = predict_counts(poisson, train)
test_mu = predict_counts(poisson, test)
dispersion = float(poisson.pearson_chi2 / poisson.df_resid)

print(poisson.summary().tables[0])
print(f"Pearson dispersion: {dispersion:.3f}")
print(f"Base annual frequency, reference cell: {np.exp(poisson.params['Intercept']):.4f}")
print(f"Train observed mean count: {train['ClaimNb'].mean():.4f}   fitted: {train_mu.mean():.4f}")
"""))

cells.append(md("""
## 5. Overdispersion and a negative binomial alternative

A Poisson GLM assumes the variance equals the mean. Motor claim counts are usually overdispersed: some drivers are persistently riskier than the rating factors capture. I check that assumption in three ways:

- Pearson dispersion, `sum of squared Pearson residuals / residual degrees of freedom`. Values well above 1 mean the Poisson standard errors are too small.
- A Cameron-Trivedi auxiliary regression of `(Y - mu)^2 - Y` on `mu^2`. Under NB2, the slope estimates the extra-Poisson parameter `alpha`.
- A negative binomial NB2 model with the same tariff and offset. If AIC falls, the extra variance parameter is earning its keep.

Because the tariff is used for pricing, frequency confidence intervals below use the quasi-Poisson correction: standard errors are multiplied by `sqrt(dispersion)`. Point relativities stay the same.
"""))

cells.append(code("""
y = train["ClaimNb"].to_numpy(dtype=float)
mu = np.clip(train_mu, 1e-12, None)
z = (y - mu) ** 2 - y
ct = sm.OLS(z, mu ** 2).fit()
print(f"Cameron-Trivedi alpha: {float(np.asarray(ct.params)[0]):.3f}  SE {float(np.asarray(ct.bse)[0]):.3f}  p {float(np.asarray(ct.pvalues)[0]):.3e}")

rhs = tariff_formula("ClaimNb").split("~", 1)[1]
from patsy import dmatrix, build_design_matrices
X_nb = dmatrix(rhs, train, return_type="dataframe")
nb_model = NegativeBinomial(train["ClaimNb"].to_numpy(), np.asarray(X_nb, dtype=float),
                            offset=np.log(train["Exposure"].to_numpy()), loglike_method="nb2")
start = np.append(np.asarray(poisson.params, dtype=float), 0.5)
nb_res = nb_model.fit(start_params=start, maxiter=200, disp=0, method="newton")
print(f"NB2 alpha: {nb_res.params[-1]:.3f}")
print(f"Poisson AIC: {poisson.aic:,.1f}")
print(f"NB2 AIC: {nb_res.aic:,.1f}")
print(f"NB converged: {nb_res.mle_retvals.get('converged')}")

X_test_nb = build_design_matrices([X_nb.design_info], test, return_type="dataframe")[0]
test_mu_nb = np.asarray(nb_res.predict(np.asarray(X_test_nb, dtype=float), offset=np.log(test["Exposure"].to_numpy())))
print(f"Holdout mean count, observed {test['ClaimNb'].mean():.4f}, Poisson {test_mu.mean():.4f}, NB {test_mu_nb.mean():.4f}")
"""))

cells.append(code("""
pearson = (train["ClaimNb"].to_numpy() - train_mu) / np.sqrt(np.clip(train_mu, 1e-12, None))
rng = np.random.default_rng(42)
idx = rng.choice(len(train), size=min(8000, len(train)), replace=False)
clip = np.nanpercentile(np.abs(pearson), 99.5)

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
axes[0].scatter(train_mu[idx], pearson[idx], s=8, alpha=0.25, color=NAVY, linewidths=0)
axes[0].axhline(0, color=RUST, lw=1)
axes[0].set_ylim(-clip, clip)
axes[0].set_xlabel("Fitted claim count")
axes[0].set_ylabel("Pearson residual")
axes[0].set_title("Poisson GLM: residuals vs fitted")

rate = train_mu / train["Exposure"].to_numpy()
tmp = pd.DataFrame({"mu": train_mu, "y": train["ClaimNb"], "exposure": train["Exposure"],
                    "bin": pd.qcut(rate, q=10, duplicates="drop")})
agg = tmp.groupby("bin", observed=True)[["mu", "y", "exposure"]].sum()
fitted = agg["mu"] / agg["exposure"]
observed = agg["y"] / agg["exposure"]
axes[1].plot(fitted, observed, "o-", color=TEAL)
lims = [min(fitted.min(), observed.min()), max(fitted.max(), observed.max())]
axes[1].plot(lims, lims, ls="--", color=RUST, lw=1)
axes[1].set_xlabel("Fitted claims per exposure-year")
axes[1].set_ylabel("Observed claims per exposure-year")
axes[1].set_title("Poisson GLM: train calibration by fitted-rate decile")
fig.tight_layout()
fig.savefig(FIG_DIR / "04_frequency_diagnostics.png", bbox_inches="tight")
plt.show()
"""))

cells.append(md("""
The residual plot has the usual fan for count data: most policies have a fitted count well below 1, and a claim produces a large positive residual. The decile calibration on the training book sits close to the diagonal, so the GLM is recovering the frequency gradient. Dispersion and the NB fit, not the mean function, are the main Poisson concerns.
"""))

cells.append(md("""
## 6. Frequency relativities for the tariff

A relativity of 1.20 means the annual claim rate is 20% above the reference cell, holding the other factors fixed. Intervals are quasi-Poisson 95% Wald intervals.
"""))

cells.append(code("""
def relativities_table(result, quasi_scale=None):
    bse = result.bse.copy()
    if quasi_scale is not None:
        bse = bse * np.sqrt(quasi_scale)
    rows = []
    for name, beta in result.params.items():
        if name == "Intercept":
            continue
        se = float(bse[name])
        rows.append({
            "term": name,
            "relativity": float(np.exp(beta)),
            "ci_low": float(np.exp(beta - 1.96 * se)),
            "ci_high": float(np.exp(beta + 1.96 * se)),
            "pvalue": float(2 * (1 - norm.cdf(abs(beta / se)))) if se > 0 else np.nan,
        })
    out = pd.DataFrame(rows)
    parsed = out["term"].str.extract(r"C\\((?P<factor>[^,]+).*?\\[T\\.(?P<level>[^\\]]+)\\]")
    out["factor"] = parsed["factor"]
    out["level"] = parsed["level"]
    base_rows = [{
        "term": f"{factor}[{level}]", "relativity": 1.0, "ci_low": 1.0, "ci_high": 1.0,
        "pvalue": np.nan, "factor": factor, "level": level,
    } for factor, level in TARIFF_BASE.items()]
    return pd.concat([pd.DataFrame(base_rows), out], ignore_index=True)

freq_rel = relativities_table(poisson, quasi_scale=dispersion)
freq_rel.loc[freq_rel["factor"].isin(["DrivAgeBand", "VehAgeBand", "BonusMalusBand", "Area", "VehGas"]),
             ["factor", "level", "relativity", "ci_low", "ci_high"]]
"""))

cells.append(code("""
order = {
    "DrivAgeBand": ["18-20", "21-25", "26-30", "31-40", "41-50", "51-65", "66+"],
    "VehAgeBand": ["0", "1-2", "3-5", "6-10", "11+"],
    "BonusMalusBand": ["50", "51-60", "61-80", "81-100", "101+"],
    "Area": ["A", "B", "C", "D", "E", "F"],
}
frames = []
for factor, levels in order.items():
    part = freq_rel.loc[freq_rel["factor"] == factor].copy()
    part["level"] = pd.Categorical(part["level"], levels, ordered=True)
    frames.append(part.sort_values("level"))
show = pd.concat(frames, ignore_index=True)
show["label"] = show["factor"].str.replace("Band", "") + ": " + show["level"].astype(str)

fig, ax = plt.subplots(figsize=(8.8, 7.2))
y = np.arange(len(show))
ax.errorbar(show["relativity"], y,
            xerr=[show["relativity"] - show["ci_low"], show["ci_high"] - show["relativity"]],
            fmt="o", color=NAVY, ecolor=SLATE, capsize=3, ms=5)
ax.axvline(1.0, color=RUST, ls="--", lw=1.1)
ax.set_yticks(y)
ax.set_yticklabels(show["label"])
ax.invert_yaxis()
ax.set_xlabel("Multiplicative relativity (base = 1)")
ax.set_title("Frequency relativities with quasi-Poisson 95% CIs")
fig.tight_layout()
fig.savefig(FIG_DIR / "03_frequency_relativities.png", bbox_inches="tight")
plt.show()
"""))

cells.append(md("""
Two tariff points need a plain-language reading.

- Bonus-malus is the strongest frequency factor. After other adjustments, bonus-malus 101+ still has a relativity around 5.6 versus the 50 base. That is the French no-claims scale doing the job it was designed to do.
- Raw frequency is high for ages 21-25, but the GLM relativity for that band is below 1 once bonus-malus is in the model. Young drivers carry worse bonus-malus scores, so a one-way age chart and a multivariable tariff answer different questions. Ages 18-20 remain above the 41-50 base even after adjustment.
- Vehicle age 0 has a frequency relativity around 3. Those policies also have shorter average exposure. The effect is large enough that a pricing committee should review it before loading it unchanged into a commercial tariff.
"""))

cells.append(md("""
## 7. Gamma severity GLM

Severity is the average capped claim amount on policies with a recorded amount. The model is a Gamma GLM with log link, weighted by the number of recorded claims. Gamma is the usual choice because severity is positive and right-skewed, with variance that grows with the mean.

The same tariff factors are used. Intervals use a quasi-Gamma correction because severity is more dispersed than a plain Gamma model allows.
"""))

cells.append(code("""
train_sev = train.loc[train["n_sev"] > 0].copy()
test_sev = test.loc[test["n_sev"] > 0].copy()
gamma = smf.glm(
    formula=tariff_formula("AvgSeverityCapped"),
    data=train_sev,
    family=sm.families.Gamma(link=sm.families.links.Log()),
    var_weights=train_sev["n_sev"].to_numpy(),
).fit(maxiter=100, disp=0)
gamma_disp = float(gamma.pearson_chi2 / gamma.df_resid)
test_sev_hat = np.asarray(gamma.predict(test_sev), dtype=float)

print(gamma.summary().tables[0])
print(f"Gamma Pearson dispersion: {gamma_disp:.2f}")
print(f"Reference-cell severity: {np.exp(gamma.params['Intercept']):,.1f}")
print(f"Holdout weighted mean severity, observed {np.average(test_sev['AvgSeverityCapped'], weights=test_sev['n_sev']):,.1f}, GLM {np.average(test_sev_hat, weights=test_sev['n_sev']):,.1f}")

sev_rel = relativities_table(gamma, quasi_scale=gamma_disp)
sev_rel.loc[sev_rel["factor"].isin(["DrivAgeBand", "BonusMalusBand", "VehAgeBand"]),
            ["factor", "level", "relativity", "ci_low", "ci_high"]]
"""))

cells.append(md("""
Severity relativities sit close to 1, and the quasi-Gamma intervals are wide. In this book, rating factors separate claim frequency much more clearly than they separate the cost of a claim. A practical tariff can therefore put most of its differentiation in the frequency GLM and keep severity closer to a portfolio or large-segment average, with a separate large-claim loading.
"""))

cells.append(md("""
## 8. Pure premium: frequency-severity and Tweedie

Pure premium is expected claim cost per exposure-year. Two GLM constructions are standard:

- **Frequency-severity**: predicted annual frequency times predicted severity.
- **Tweedie GLM**: model the loss cost directly. With power `p = 1.5`, the Tweedie variance sits between Poisson and Gamma and is the usual compound Poisson-Gamma approximation.

Both models use the imputed capped loss cost. The excess over 100,000 is reported separately as a flat loading, because a handful of large claims should not drive the attritional tariff.
"""))

cells.append(code("""
test_freq_rate = test_mu / test["Exposure"].to_numpy()
test_sev_all = np.asarray(gamma.predict(test), dtype=float)
glm_pp = test_freq_rate * test_sev_all

tweedie = smf.glm(
    formula=tariff_formula("PurePremiumModel"),
    data=train,
    family=sm.families.Tweedie(var_power=TWEEDIE_POWER, link=sm.families.links.Log()),
    var_weights=train["Exposure"].to_numpy(),
).fit(maxiter=100, disp=0)
tweedie_pp = np.asarray(tweedie.predict(test), dtype=float)

print(tweedie.summary().tables[0])
print(f"Reference-cell Tweedie pure premium: {np.exp(tweedie.params['Intercept']):,.1f}")
print(f"Holdout mean pure premium, observed {np.average(test['PurePremiumModel'], weights=test['Exposure']):,.1f}")
print(f"Frequency-severity GLM: {np.average(glm_pp, weights=test['Exposure']):,.1f}")
print(f"Tweedie GLM: {np.average(tweedie_pp, weights=test['Exposure']):,.1f}")
"""))

cells.append(md("""
## 9. Gradient boosting benchmark

The GLM is the tariff. Gradient boosting is the challenger: it can pick up interactions and nonlinearities that a main-effects GLM misses. I fit:

- a Poisson LightGBM for annual frequency,
- a Gamma LightGBM for severity,
- a Tweedie LightGBM for pure premium.

Log-link boosters on this heavy-tailed book can understate the portfolio mean. Each booster is therefore multiplied by a training-set balance factor so the exposure-weighted training mean matches the observed mean. The correction changes the premium level, not the ranking used for the Gini coefficient.
"""))

cells.append(code("""
def predictive_design(frame):
    numeric = frame[PREDICTIVE_NUMERIC].astype(float)
    dummies = pd.get_dummies(frame[PREDICTIVE_CATEG], drop_first=True, dtype=float)
    return pd.concat([numeric.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)

X_train = predictive_design(train)
X_test = predictive_design(test).reindex(columns=X_train.columns, fill_value=0.0)

freq_gbm = LGBMRegressor(objective="poisson", n_estimators=300, learning_rate=0.05, num_leaves=31,
                         min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                         random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
freq_gbm.fit(X_train, train["ClaimNb"] / train["Exposure"], sample_weight=train["Exposure"])

X_train_sev = predictive_design(train_sev).reindex(columns=X_train.columns, fill_value=0.0)
sev_gbm = LGBMRegressor(objective="gamma", n_estimators=250, learning_rate=0.05, num_leaves=31,
                        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
sev_gbm.fit(X_train_sev, train_sev["AvgSeverityCapped"], sample_weight=train_sev["n_sev"])

tweedie_gbm = LGBMRegressor(objective="tweedie", tweedie_variance_power=TWEEDIE_POWER,
                            n_estimators=300, learning_rate=0.05, num_leaves=31,
                            min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
tweedie_gbm.fit(X_train, train["PurePremiumModel"], sample_weight=train["Exposure"])

freq_balance = (train["ClaimNb"].sum() / train["Exposure"].sum()) / np.average(freq_gbm.predict(X_train), weights=train["Exposure"])
sev_balance = np.average(train_sev["AvgSeverityCapped"], weights=train_sev["n_sev"]) / np.average(sev_gbm.predict(X_train_sev), weights=train_sev["n_sev"])
tweedie_balance = np.average(train["PurePremiumModel"], weights=train["Exposure"]) / np.average(tweedie_gbm.predict(X_train), weights=train["Exposure"])

gbm_pp = np.clip(freq_gbm.predict(X_test), 1e-8, None) * freq_balance * np.clip(sev_gbm.predict(X_test), 1e-8, None) * sev_balance
gbm_tweedie_pp = np.clip(tweedie_gbm.predict(X_test), 1e-8, None) * tweedie_balance
print(f"Balance factors  frequency {freq_balance:.3f}  severity {sev_balance:.3f}  Tweedie {tweedie_balance:.3f}")
print(f"Holdout mean predicted pure premium, frequency-severity GBM {np.average(gbm_pp, weights=test['Exposure']):,.1f}")
print(f"Holdout mean predicted pure premium, Tweedie GBM {np.average(gbm_tweedie_pp, weights=test['Exposure']):,.1f}")
"""))

cells.append(md("""
## 10. Holdout comparison, Lorenz curves and Gini

A pricing model has to do two jobs: get the average level right, and sort risks. I report:

- mean Poisson deviance for frequency,
- mean Gamma deviance for severity,
- exposure-weighted Tweedie deviance (`p = 1.5`) for pure premium,
- an ordered Lorenz curve and Gini coefficient.

For the Lorenz curve, policies are sorted from lowest to highest predicted pure premium. Cumulative exposure is on the horizontal axis and cumulative claim cost on the vertical axis. A useful tariff puts less than a proportional share of losses on the left, so the curve bows below the diagonal. The Gini coefficient is `1 - 2 * area` under that curve. A constant premium has Gini near 0.
"""))

cells.append(code("""
def poisson_deviance(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-12, None)
    log_term = np.zeros_like(y_true)
    positive = y_true > 0
    log_term[positive] = y_true[positive] * np.log(y_true[positive] / y_pred[positive])
    return float(np.mean(2.0 * (log_term - (y_true - y_pred))))

def gamma_deviance(y_true, y_pred, weights=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1e-12, None)
    dev = 2.0 * (np.log(y_pred / y_true) + y_true / y_pred - 1.0)
    return float(np.average(dev, weights=weights))

def lorenz_curve(losses, scores, exposure):
    order = np.argsort(scores, kind="mergesort")
    losses = np.asarray(losses, dtype=float)[order]
    exposure = np.asarray(exposure, dtype=float)[order]
    cum_exp = np.concatenate([[0.0], np.cumsum(exposure) / exposure.sum()])
    cum_loss = np.concatenate([[0.0], np.cumsum(losses) / losses.sum()])
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    gini = 1.0 - 2.0 * trapz(cum_loss, cum_exp)
    return cum_exp, cum_loss, float(gini)

def calibration_table(observed_total, predicted_total, exposure, n_bins=10):
    frame = pd.DataFrame({"observed": observed_total, "predicted": predicted_total, "exposure": exposure})
    frame["score"] = frame["predicted"] / frame["exposure"].clip(lower=1e-12)
    frame["bin"] = pd.qcut(frame["score"].rank(method="first"), q=n_bins, labels=False) + 1
    rows = []
    for bin_id, grp in frame.groupby("bin"):
        exp = grp["exposure"].sum()
        rows.append({"bin": int(bin_id), "observed_rate": grp["observed"].sum() / exp,
                     "predicted_rate": grp["predicted"].sum() / exp})
    return pd.DataFrame(rows)

exposure = test["Exposure"].to_numpy()
y_counts = test["ClaimNb"].to_numpy()
y_loss = test["ClaimAmountModel"].to_numpy()
y_pp = test["PurePremiumModel"].to_numpy()
base_freq = train["ClaimNb"].sum() / train["Exposure"].sum()
base_pp = train["ClaimAmountModel"].sum() / train["Exposure"].sum()

freq_scores = pd.DataFrame({
    "model": ["Intercept", "Poisson GLM", "Negative binomial", "Poisson GBM"],
    "holdout_poisson_deviance": [
        poisson_deviance(y_counts, np.full(len(test), base_freq) * exposure),
        poisson_deviance(y_counts, test_mu),
        poisson_deviance(y_counts, test_mu_nb),
        poisson_deviance(y_counts, np.clip(freq_gbm.predict(X_test), 1e-8, None) * freq_balance * exposure),
    ],
})
print(freq_scores.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

sev_scores = pd.DataFrame({
    "model": ["Gamma GLM", "Gamma GBM"],
    "holdout_gamma_deviance": [
        gamma_deviance(test_sev["AvgSeverityCapped"], test_sev_hat, test_sev["n_sev"]),
        gamma_deviance(
            test_sev["AvgSeverityCapped"],
            np.clip(sev_gbm.predict(predictive_design(test_sev).reindex(columns=X_train.columns, fill_value=0.0)), 1e-8, None) * sev_balance,
            test_sev["n_sev"],
        ),
    ],
})
print()
print(sev_scores.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
"""))

cells.append(code("""
models_pp = {
    "Intercept only": np.full(len(test), base_pp),
    "GLM frequency-severity": glm_pp,
    "Tweedie GLM": tweedie_pp,
    "Gradient boosting": gbm_tweedie_pp,
}
rows = []
curves = {}
calib = {}
for name, pred in models_pp.items():
    pred = np.clip(np.asarray(pred, dtype=float), 1e-8, None)
    x, y, gini = lorenz_curve(y_loss, pred, exposure)
    rows.append({
        "model": name,
        "tweedie_deviance": mean_tweedie_deviance(y_pp, pred, sample_weight=exposure, power=TWEEDIE_POWER),
        "mae": np.average(np.abs(y_pp - pred), weights=exposure),
        "gini": gini,
        "mean_predicted": np.average(pred, weights=exposure),
        "mean_observed": np.average(y_pp, weights=exposure),
    })
    if name != "Intercept only":
        curves[name] = (x, y, gini)
        calib[name] = calibration_table(y_loss, pred * exposure, exposure)

comparison = pd.DataFrame(rows)
comparison
"""))

cells.append(code("""
fig, ax = plt.subplots(figsize=(6.6, 5.6))
ax.plot([0, 1], [0, 1], ls="--", color=SLATE, lw=1, label="No segmentation")
colors = {"GLM frequency-severity": NAVY, "Tweedie GLM": TEAL, "Gradient boosting": RUST}
for name, (x, y, gini) in curves.items():
    step = max(1, len(x) // 2000)
    ax.plot(x[::step], y[::step], color=colors[name], lw=2, label=f"{name} (Gini {gini:.3f})")
ax.set_xlabel("Cumulative share of exposure, lowest predicted risk first")
ax.set_ylabel("Cumulative share of claim cost")
ax.set_title("Ordered Lorenz curves on the holdout book")
ax.legend(loc="upper left")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(FIG_DIR / "05_lorenz_gini.png", bbox_inches="tight")
plt.show()
"""))

cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), sharey=True)
colors = {"GLM frequency-severity": NAVY, "Tweedie GLM": TEAL, "Gradient boosting": RUST}
for ax, name in zip(axes, calib):
    table = calib[name]
    ax.plot(table["bin"], table["observed_rate"], "o-", color=colors[name], label="Observed")
    ax.plot(table["bin"], table["predicted_rate"], "s--", color=SLATE, label="Predicted")
    ax.set_title(name)
    ax.set_xlabel("Predicted decile")
    ax.legend(fontsize=8)
axes[0].set_ylabel("Claim cost per exposure-year")
fig.suptitle("Holdout calibration by predicted pure-premium decile", y=1.02, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG_DIR / "06_calibration.png", bbox_inches="tight")
plt.show()
"""))

cells.append(code("""
plot_df = comparison.loc[comparison["model"] != "Intercept only"]
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
axes[0].barh(plot_df["model"], plot_df["tweedie_deviance"], color=NAVY)
axes[0].set_xlabel("Holdout Tweedie deviance (p=1.5)")
axes[0].set_title("Pure-premium accuracy")
axes[0].invert_yaxis()
axes[1].barh(plot_df["model"], plot_df["gini"], color=TEAL)
axes[1].set_xlabel("Holdout Gini")
axes[1].set_title("Risk segmentation")
axes[1].invert_yaxis()
fig.tight_layout()
fig.savefig(FIG_DIR / "07_model_comparison.png", bbox_inches="tight")
plt.show()
"""))

cells.append(md("""
## 11. What a pricing team should take from this

The GLM tariff is usable as a technical premium skeleton. Frequency is where the rating factors work. Bonus-malus and vehicle age 0 dominate the frequency relativities. Severity is close to flat once claim-size noise is acknowledged, so a complicated severity tariff is hard to justify on these data alone.

Gradient boosting ranks holdout risks better than the main-effects GLM. That is expected: the case study literature on this dataset finds interactions, especially between age and bonus-malus, that a simple GLM misses. The boosting model is a challenger and a diagnostic, not a replacement for a filed tariff, unless the insurer is prepared to govern a less transparent model.

A practical filing path is:

1. Use the quasi-Poisson frequency relativities as the starting tariff.
2. Keep severity relativities only where the interval excludes 1, or replace them with a simpler severity load.
3. Add the large-claim excess as a portfolio or coverage loading.
4. Use the boosting Gini and the decile calibration as a check on how much lift is being left on the table.
"""))

cells.append(md("""
## 12. Limitations and assumption checks

- **Poisson variance.** Pearson dispersion is well above 1, the Cameron-Trivedi slope is positive, and NB2 AIC is lower than Poisson AIC. Frequency relativities are therefore reported with quasi-Poisson intervals.
- **Gamma variance.** Severity dispersion is high. Quasi-Gamma intervals are wide, and most severity relativities are not distinguishable from 1.
- **Missing claim amounts.** About 9,000 policies report a claim with no amount. Treating those claims as zero would understate pure premium. The main pure-premium models impute the training mean capped severity. Frequency results do not depend on that imputation.
- **Large claims.** 41 matched claims exceed 100,000 and account for about 25% of recorded claim cost. They are capped in the attritional models. A production tariff still needs an excess layer, reinsurance view, or explicit large-claim load.
- **Unmatched severity rows.** 195 claim rows and about 0.79 million of claim cost do not match a frequency policy and are excluded.
- **IRSA convention amounts.** The spike near 1,204 shows that some severities are convention amounts, not fully assessed losses.
- **No expenses, commission, or demand.** This is a technical pure premium, not a commercial price.
- **Holdout is random, not temporal.** The public extract does not support a true out-of-time validation.
- **Vehicle age 0.** The frequency relativity is large. It should be reviewed against exposure patterns and new-business mix before it is filed.
"""))

cells.append(md("""
## 13. Reproducibility

The same analysis can be rerun from the repository with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make analysis
```

Data sources:

- OpenML 41214, `freMTPL2freq`: https://www.openml.org/d/41214
- OpenML 41215, `freMTPL2sev`: https://www.openml.org/d/41215
- Original compilation: Dutang and Charpentier, CASdatasets (2018)
- Case study: Noll, Salzmann and Wuthrich (2018), https://doi.org/10.2139/ssrn.3164764
"""))

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"Wrote {OUT}")


if __name__ == "__main__":
    main = True
    from pathlib import Path as _P
    # executed as script
    pass
