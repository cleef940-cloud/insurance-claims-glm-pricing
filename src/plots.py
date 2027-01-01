"""Publication-quality figures for the pricing memo."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

NAVY = "#1f4e79"
TEAL = "#2a9d8f"
RUST = "#c44536"
GOLD = "#d4a017"
SLATE = "#4a5568"
PALETTE = [NAVY, TEAL, RUST, GOLD, SLATE]


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_portfolio_overview(df: pd.DataFrame, path: Path) -> None:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    age = (
        df.groupby("DrivAgeBand", observed=True)[["ClaimNb", "Exposure"]]
        .sum()
        .assign(frequency=lambda g: g["ClaimNb"] / g["Exposure"])
        .reindex(["18-20", "21-25", "26-30", "31-40", "41-50", "51-65", "66+"])
    )
    axes[0].bar(age.index.astype(str), age["frequency"], color=NAVY, width=0.75)
    axes[0].axhline(df["ClaimNb"].sum() / df["Exposure"].sum(), color=RUST, ls="--", lw=1.2, label="Portfolio")
    axes[0].set_title("Claim frequency by driver age")
    axes[0].set_xlabel("Driver age")
    axes[0].set_ylabel("Claims per exposure-year")
    axes[0].legend()

    bm = (
        df.groupby("BonusMalusBand", observed=True)[["ClaimNb", "Exposure"]]
        .sum()
        .assign(frequency=lambda g: g["ClaimNb"] / g["Exposure"])
        .reindex(["50", "51-60", "61-80", "81-100", "101+"])
    )
    axes[1].bar(bm.index.astype(str), bm["frequency"], color=TEAL, width=0.7)
    axes[1].axhline(df["ClaimNb"].sum() / df["Exposure"].sum(), color=RUST, ls="--", lw=1.2, label="Portfolio")
    axes[1].set_title("Claim frequency by bonus-malus")
    axes[1].set_xlabel("Bonus-malus band")
    axes[1].set_ylabel("Claims per exposure-year")
    axes[1].legend()
    savefig(fig, path)


def plot_severity_distribution(claim_amounts: pd.Series, path: Path, cap: float) -> None:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    amounts = claim_amounts.to_numpy()
    axes[0].hist(amounts[amounts <= 8000], bins=50, color=NAVY, edgecolor="white")
    axes[0].axvline(1204, color=RUST, ls="--", lw=1.2, label="Modal amount 1,204")
    axes[0].set_title("Claim severity up to 8,000")
    axes[0].set_xlabel("Claim amount")
    axes[0].set_ylabel("Number of claims")
    axes[0].legend()

    axes[1].hist(np.log10(amounts[amounts > 0]), bins=50, color=TEAL, edgecolor="white")
    axes[1].axvline(np.log10(cap), color=RUST, ls="--", lw=1.2, label=f"Large-claim cap {cap:,.0f}")
    axes[1].set_title("Claim severity on a log scale")
    axes[1].set_xlabel("log10(claim amount)")
    axes[1].set_ylabel("Number of claims")
    axes[1].legend()
    savefig(fig, path)


def plot_relativities(rel: pd.DataFrame, path: Path, title: str) -> None:
    set_style()
    order = {
        "DrivAgeBand": ["18-20", "21-25", "26-30", "31-40", "41-50", "51-65", "66+"],
        "VehAgeBand": ["0", "1-2", "3-5", "6-10", "11+"],
        "BonusMalusBand": ["50", "51-60", "61-80", "81-100", "101+"],
        "Area": ["A", "B", "C", "D", "E", "F"],
    }
    frames = []
    for factor, levels in order.items():
        part = rel.loc[rel["factor"] == factor].copy()
        part["level"] = pd.Categorical(part["level"], levels, ordered=True)
        frames.append(part.sort_values("level"))
    show = pd.concat(frames, ignore_index=True)
    show["label"] = show["factor"].str.replace("Band", "") + ": " + show["level"].astype(str)
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    y = np.arange(len(show))
    ax.errorbar(
        show["relativity"],
        y,
        xerr=[show["relativity"] - show["ci_low"], show["ci_high"] - show["relativity"]],
        fmt="o",
        color=NAVY,
        ecolor=SLATE,
        capsize=3,
        ms=5,
    )
    ax.axvline(1.0, color=RUST, ls="--", lw=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels(show["label"])
    ax.invert_yaxis()
    ax.set_xlabel("Multiplicative relativity (base = 1)")
    ax.set_title(title)
    savefig(fig, path)


def plot_frequency_diagnostics(
    mu: np.ndarray, y: np.ndarray, exposure: np.ndarray, path: Path
) -> None:
    set_style()
    mu = np.asarray(mu, dtype=float)
    y = np.asarray(y, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    pearson = (y - mu) / np.sqrt(np.clip(mu, 1e-12, None))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y), size=min(8000, len(y)), replace=False)
    clip = np.nanpercentile(np.abs(pearson), 99.5)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    axes[0].scatter(mu[idx], pearson[idx], s=8, alpha=0.25, color=NAVY, linewidths=0)
    axes[0].axhline(0, color=RUST, lw=1)
    axes[0].set_ylim(-clip, clip)
    axes[0].set_xlabel("Fitted claim count")
    axes[0].set_ylabel("Pearson residual")
    axes[0].set_title("Poisson GLM: residuals vs fitted")

    rate = mu / np.clip(exposure, 1e-12, None)
    bins = pd.qcut(rate, q=10, duplicates="drop")
    tmp = pd.DataFrame({"mu": mu, "y": y, "exposure": exposure, "bin": bins})
    agg = tmp.groupby("bin", observed=True)[["mu", "y", "exposure"]].sum()
    binned = pd.DataFrame(
        {
            "fitted": agg["mu"] / agg["exposure"],
            "observed": agg["y"] / agg["exposure"],
        }
    )
    axes[1].plot(binned["fitted"], binned["observed"], "o-", color=TEAL)
    lims = [
        min(binned["fitted"].min(), binned["observed"].min()),
        max(binned["fitted"].max(), binned["observed"].max()),
    ]
    axes[1].plot(lims, lims, ls="--", color=RUST, lw=1)
    axes[1].set_xlabel("Fitted claims per exposure-year")
    axes[1].set_ylabel("Observed claims per exposure-year")
    axes[1].set_title("Poisson GLM: train calibration by fitted-rate decile")
    savefig(fig, path)


def plot_lorenz(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path: Path) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.plot([0, 1], [0, 1], ls="--", color=SLATE, lw=1, label="No segmentation")
    colors = {"GLM frequency-severity": NAVY, "Tweedie GLM": TEAL, "Gradient boosting": RUST}
    for name, (x, y, gini) in curves.items():
        # Downsample for a lighter figure.
        step = max(1, len(x) // 2000)
        ax.plot(x[::step], y[::step], color=colors.get(name, GOLD), lw=2, label=f"{name} (Gini {gini:.3f})")
    ax.set_xlabel("Cumulative share of exposure, lowest predicted risk first")
    ax.set_ylabel("Cumulative share of claim cost")
    ax.set_title("Ordered Lorenz curves on the holdout book")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    savefig(fig, path)


def plot_calibration(tables: dict[str, pd.DataFrame], path: Path) -> None:
    set_style()
    names = list(tables)
    fig, axes = plt.subplots(1, len(names), figsize=(11.4, 4.2), sharey=True)
    if len(names) == 1:
        axes = [axes]
    colors = {"GLM frequency-severity": NAVY, "Tweedie GLM": TEAL, "Gradient boosting": RUST}
    for ax, name in zip(axes, names):
        table = tables[name]
        color = colors.get(name, GOLD)
        ax.plot(table["bin"], table["observed_rate"], "o-", color=color, label="Observed")
        ax.plot(table["bin"], table["predicted_rate"], "s--", color=SLATE, label="Predicted")
        ax.set_title(name)
        ax.set_xlabel("Predicted decile")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Claim cost per exposure-year")
    fig.suptitle("Holdout calibration by predicted pure-premium decile", y=1.02, fontweight="bold")
    savefig(fig, path)


def plot_model_comparison(metrics: pd.DataFrame, path: Path) -> None:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    axes[0].barh(metrics["model"], metrics["tweedie_deviance"], color=NAVY)
    axes[0].set_xlabel("Holdout Tweedie deviance (p=1.5)")
    axes[0].set_title("Pure-premium accuracy")
    axes[0].invert_yaxis()
    axes[1].barh(metrics["model"], metrics["gini"], color=TEAL)
    axes[1].set_xlabel("Holdout Gini")
    axes[1].set_title("Risk segmentation")
    axes[1].invert_yaxis()
    savefig(fig, path)
