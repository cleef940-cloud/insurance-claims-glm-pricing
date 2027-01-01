"""Load and clean the French MTPL frequency and severity tables."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLAIM_NB_CAP, EXPOSURE_CAP, LARGE_CLAIM_CAP

FREQ_OPENML_ID = 41214
SEV_OPENML_ID = 41215
FREQ_PARQUET_URL = "https://data.openml.org/datasets/0004/41214/dataset_41214.pq"
SEV_PARQUET_URL = "https://data.openml.org/datasets/0004/41215/dataset_41215.pq"
FREQ_ARFF_URL = "https://openml.org/data/v1/download/20649148/freMTPL2freq.arff"
SEV_ARFF_URL = "https://openml.org/data/v1/download/20649149/freMTPL2sev.arff"

KAGGLE_FREQ_CANDIDATES = [
    Path("/kaggle/input/fremtpl2-french-motor-tpl-insurance-claims/freMTPL2freq.csv"),
    Path("/kaggle/input/french-motor-claims-datasets-fremtpl2freq/freMTPL2freq.csv"),
]
KAGGLE_SEV_CANDIDATES = [
    Path("/kaggle/input/fremtpl2-french-motor-tpl-insurance-claims/freMTPL2sev.csv"),
]


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def _strip_quotes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            out[col] = out[col].astype(str).str.strip("'").str.strip('"')
    return out


def _read_table(local_path: Path | None, parquet_url: str, csv_candidates: list[Path]) -> pd.DataFrame:
    if local_path is not None and local_path.exists():
        if local_path.suffix == ".parquet":
            return pd.read_parquet(local_path)
        return pd.read_csv(local_path)
    for candidate in csv_candidates:
        if candidate.exists():
            return pd.read_csv(candidate)
    try:
        return pd.read_parquet(parquet_url)
    except Exception:
        # Last-resort OpenML helper; slower and depends on the openml package.
        import openml

        data_id = FREQ_OPENML_ID if "41214" in parquet_url else SEV_OPENML_ID
        dataset = openml.datasets.get_dataset(data_id)
        frame, *_ = dataset.get_data(dataset_format="dataframe")
        return frame


def load_raw_tables(
    data_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw frequency and severity tables from local files, Kaggle input, or OpenML."""
    data_dir = Path(data_dir) if data_dir is not None else None
    freq_local = None
    sev_local = None
    if data_dir is not None:
        for name in ("fremtpl2freq.parquet", "freMTPL2freq.csv"):
            path = data_dir / name
            if path.exists():
                freq_local = path
                break
        for name in ("fremtpl2sev.parquet", "freMTPL2sev.csv"):
            path = data_dir / name
            if path.exists():
                sev_local = path
                break

    freq = _strip_quotes(_read_table(freq_local, FREQ_PARQUET_URL, KAGGLE_FREQ_CANDIDATES))
    sev = _strip_quotes(_read_table(sev_local, SEV_PARQUET_URL, KAGGLE_SEV_CANDIDATES))
    freq["IDpol"] = freq["IDpol"].astype(np.int64)
    sev["IDpol"] = sev["IDpol"].astype(np.int64)
    return freq, sev


def prepare_portfolio(
    freq: pd.DataFrame,
    sev: pd.DataFrame,
    large_claim_cap: float = LARGE_CLAIM_CAP,
) -> tuple[pd.DataFrame, dict]:
    """Join claims to policies and apply standard freMTPL2 cleaning rules.

    Cleaning follows Noll, Salzmann and Wuthrich (2018):
    - cap ClaimNb at 4 (a handful of impossible counts)
    - cap Exposure at 1 year
    - cap each claim at 100,000 before aggregation (large-claim / excess layer)
    Unmatched severity rows are dropped. Policies with reported claims but no
    matching amount are flagged; they are kept for frequency and handled
    separately for severity and pure premium.
    """
    freq = freq.copy()
    sev = sev.copy()

    n_policies_raw = len(freq)
    n_claim_rows_raw = len(sev)
    unmatched_sev = sev.loc[~sev["IDpol"].isin(set(freq["IDpol"]))]
    sev = sev.loc[sev["IDpol"].isin(set(freq["IDpol"]))].copy()

    sev["ClaimAmountCapped"] = sev["ClaimAmount"].clip(upper=large_claim_cap)
    sev_agg = sev.groupby("IDpol", as_index=False).agg(
        n_sev=("ClaimAmount", "size"),
        ClaimAmount=("ClaimAmount", "sum"),
        ClaimAmountCapped=("ClaimAmountCapped", "sum"),
        MaxClaim=("ClaimAmount", "max"),
    )

    df = freq.merge(sev_agg, on="IDpol", how="left")
    df["n_sev"] = df["n_sev"].fillna(0).astype(int)
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0.0)
    df["ClaimAmountCapped"] = df["ClaimAmountCapped"].fillna(0.0)
    df["MaxClaim"] = df["MaxClaim"].fillna(0.0)

    df["ClaimNbRaw"] = df["ClaimNb"].astype(int)
    df["ExposureRaw"] = df["Exposure"].astype(float)
    df["ClaimNb"] = df["ClaimNbRaw"].clip(upper=CLAIM_NB_CAP)
    df["Exposure"] = df["ExposureRaw"].clip(upper=EXPOSURE_CAP)
    df["HasClaim"] = (df["ClaimNb"] > 0).astype(int)
    df["HasAmount"] = (df["ClaimAmount"] > 0).astype(int)
    df["MissingAmount"] = ((df["ClaimNb"] > 0) & (df["n_sev"] == 0)).astype(int)
    df["AvgSeverity"] = np.where(df["n_sev"] > 0, df["ClaimAmount"] / df["n_sev"], np.nan)
    df["AvgSeverityCapped"] = np.where(
        df["n_sev"] > 0, df["ClaimAmountCapped"] / df["n_sev"], np.nan
    )
    df["PurePremiumObs"] = df["ClaimAmount"] / df["Exposure"]
    df["PurePremiumCapped"] = df["ClaimAmountCapped"] / df["Exposure"]

    observed_claims = int(df["n_sev"].sum())
    mean_capped_severity = float(sev["ClaimAmountCapped"].mean()) if len(sev) else np.nan
    large_claim_amount = float(sev.loc[sev["ClaimAmount"] > large_claim_cap, "ClaimAmount"].sum())
    excess_amount = float((sev["ClaimAmount"] - sev["ClaimAmountCapped"]).sum())

    audit = {
        "n_policies_raw": n_policies_raw,
        "n_claim_rows_raw": n_claim_rows_raw,
        "n_unmatched_sev_rows": int(len(unmatched_sev)),
        "unmatched_sev_amount": float(unmatched_sev["ClaimAmount"].sum()) if len(unmatched_sev) else 0.0,
        "n_policies": int(len(df)),
        "total_exposure_raw": float(df["ExposureRaw"].sum()),
        "total_exposure": float(df["Exposure"].sum()),
        "n_exposure_capped": int((df["ExposureRaw"] > EXPOSURE_CAP).sum()),
        "total_claims_raw": int(df["ClaimNbRaw"].sum()),
        "total_claims": int(df["ClaimNb"].sum()),
        "n_claimnb_capped": int((df["ClaimNbRaw"] > CLAIM_NB_CAP).sum()),
        "claim_frequency": float(df["ClaimNb"].sum() / df["Exposure"].sum()),
        "pct_policies_with_claim": float(df["HasClaim"].mean()),
        "n_policies_missing_amount": int(df["MissingAmount"].sum()),
        "n_claims_with_amount": observed_claims,
        "mean_capped_severity": mean_capped_severity,
        "total_claim_amount": float(df["ClaimAmount"].sum()),
        "total_claim_amount_capped": float(df["ClaimAmountCapped"].sum()),
        "n_large_claims": int((sev["ClaimAmount"] > large_claim_cap).sum()),
        "large_claim_amount": large_claim_amount,
        "large_claim_share": float(large_claim_amount / sev["ClaimAmount"].sum()) if len(sev) else np.nan,
        "excess_amount": excess_amount,
        "observed_pure_premium": float(df["ClaimAmount"].sum() / df["Exposure"].sum()),
        "capped_pure_premium": float(df["ClaimAmountCapped"].sum() / df["Exposure"].sum()),
        "excess_loading_per_exposure": float(excess_amount / df["Exposure"].sum()),
    }
    return df, audit
