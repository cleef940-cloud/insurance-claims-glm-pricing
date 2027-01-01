# Insurance claims pricing with GLMs

A motor pricing team needs a technical pure premium that is exposure-adjusted, auditable, and honest about uncertainty. This project builds that premium on the public French motor third-party liability book: a Poisson frequency GLM, a Gamma severity GLM, a Tweedie pure-premium GLM, and a gradient-boosting challenger. The deliverable a pricing committee can use is a multiplicative relativity table with confidence intervals, plus a holdout check of calibration and risk segmentation.

## Dataset

French Motor Third-Party Liability claims, tables `freMTPL2freq` and `freMTPL2sev`.

- 678,013 policies and 26,639 claim rows, covering roughly 2011-2013
- OpenML: [freMTPL2freq](https://www.openml.org/d/41214) and [freMTPL2sev](https://www.openml.org/d/41215)
- Original compilation: Dutang, C. and Charpentier, A. (2018), *CASdatasets: Insurance datasets*
- Case study: Noll, A., Salzmann, R. and Wuthrich, M. V. (2018), [Case Study: French Motor Third-Party Liability Claims](https://doi.org/10.2139/ssrn.3164764)

The analysis extract is also stored under `data/` (OpenML lists both tables as CC0). The notebook can download the same files from the OpenML parquet URLs.

## Methods

1. Clean the book with the published case-study rules: cap claim counts at 4, cap exposure at 1 year, and cap each claim at 100,000 before aggregation.
2. Fit an exposure-adjusted Poisson GLM for claim frequency (log link, offset `log(Exposure)`).
3. Check overdispersion with Pearson dispersion, a Cameron-Trivedi test, and an NB2 alternative. Report frequency relativities with quasi-Poisson intervals.
4. Fit a Gamma GLM for capped average severity on policies with a recorded claim amount.
5. Build pure premium two ways: frequency times severity, and a Tweedie GLM with power 1.5.
6. Compare those GLMs with LightGBM Poisson, Gamma, and Tweedie benchmarks on a stratified 80/20 holdout.
7. Score segmentation with ordered Lorenz curves and a Gini coefficient, and check calibration by predicted-risk decile.

The reference tariff cell is driver age 41-50, vehicle age 6-10, bonus-malus 50, vehicle power 6, area C, brand B12, regular fuel, region R24, and density quintile Q3.

## Key results

Portfolio, after cleaning: 358,360 exposure-years, claim frequency **0.101** claims per exposure-year, observed pure premium **167.2** per exposure-year. After the 100,000 claim cap, attritional pure premium is **137.6**. The excess over the cap is **29.6** per exposure-year and should be loaded separately. Forty-one matched claims above 100,000 account for **24.5%** of recorded claim cost.

Frequency model, training book of 542,410 policies:

| Check | Result |
| --- | --- |
| Pearson dispersion | 2.30 |
| Cameron-Trivedi alpha | 0.248 (p = 5.4e-140) |
| NB2 alpha | 0.798 |
| Poisson AIC / NB2 AIC | 225,573 / 225,115 |
| Holdout Poisson deviance, intercept | 0.329 |
| Holdout Poisson deviance, Poisson GLM | 0.314 |
| Holdout Poisson deviance, Poisson GBM | 0.302 |

The Poisson mean function is usable. The variance assumption is not: counts are overdispersed, so the tariff intervals below are quasi-Poisson.

Selected frequency relativities versus the reference cell:

| Factor | Relativity | Quasi-Poisson 95% CI |
| --- | --- | --- |
| Driver age 18-20 | 1.17 | 1.02 to 1.35 |
| Driver age 21-25 | 0.76 | 0.70 to 0.83 |
| Vehicle age 0 | 3.08 | 2.89 to 3.28 |
| Bonus-malus 51-60 | 1.34 | 1.26 to 1.42 |
| Bonus-malus 101+ | 5.65 | 5.11 to 6.24 |
| Diesel vs regular | 0.94 | 0.90 to 0.97 |

Raw frequency for ages 21-25 is 0.161, above the portfolio rate of 0.101. After bonus-malus is in the model, that band's relativity falls below 1. The one-way chart and the multivariable tariff are answering different questions.

Severity is a weaker rating story. On 19,945 training policies with a recorded amount, Gamma dispersion is 7.57. Holdout Gamma deviance is 1.326 for the GLM and 1.337 for the Gamma GBM. Most severity relativities have quasi-Gamma intervals that include 1. In this book, rating factors separate how often claims occur more clearly than how much they cost.

Holdout pure premium, 135,603 policies:

| Model | Tweedie deviance | Gini | Mean predicted | Mean observed |
| --- | --- | --- | --- | --- |
| Intercept only | 88.23 | -0.023 | 187.1 | 189.8 |
| GLM frequency-severity | 83.83 | 0.306 | 188.4 | 189.8 |
| Tweedie GLM | 83.71 | 0.312 | 189.0 | 189.8 |
| Tweedie GBM | 81.91 | 0.354 | 187.6 | 189.8 |

The GLMs recover the portfolio level and lift Gini from about 0 to about 0.31. Boosting ranks risks better (Gini 0.354) and is the right challenger, not an automatic replacement for a filed tariff.

![Claim frequency by driver age and bonus-malus](figures/01_portfolio_overview.png)

![Frequency relativities with quasi-Poisson intervals](figures/03_frequency_relativities.png)

![Ordered Lorenz curves on the holdout book](figures/05_lorenz_gini.png)

![Holdout calibration by predicted pure-premium decile](figures/06_calibration.png)

## Limitations and assumption checks

- Poisson equidispersion is rejected. Frequency intervals use the Pearson scale of 2.30.
- Gamma dispersion is high, so severity relativities are estimated with wide intervals.
- 9,116 policies report a claim with no matching amount. Frequency uses the reported count. Pure premium imputes the training mean capped severity (1,860) so those claims are not treated as zero-cost.
- 195 severity rows, with claim cost 788,714, do not match a frequency policy and are dropped.
- Large claims are capped at 100,000 in the attritional models. A production tariff still needs an excess layer or large-claim load.
- The severity histogram has a spike at 1,204, consistent with French IRSA-IDA convention amounts.
- Vehicle age 0 has a frequency relativity of 3.08 and shorter average exposure. That load should be reviewed before filing.
- This is a technical pure premium. Expenses, commission, reinsurance, and demand are outside the model.
- The holdout is a random split. The public extract does not support out-of-time validation.
- The tariff GLM is main-effects only. The boosting gap is evidence that interactions remain.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make analysis
```

`make analysis` downloads the OpenML files if needed and writes `figures/` and `outputs/results.json`. The executed notebook is `notebooks/analysis.ipynb`. It installs missing packages, reads the public OpenML URLs, and runs top to bottom.

On Kaggle, enable internet or attach [freMTPL2 - French Motor TPL Insurance Claims Data](https://www.kaggle.com/datasets/karansarpal/fremtpl2-french-motor-tpl-insurance-claims). Kernel metadata is in `kaggle/kernel-metadata.json`; replace `KAGGLE_USERNAME` before pushing.

## Skills demonstrated

- Exposure-adjusted insurance pricing with Poisson, Gamma, and Tweedie GLMs
- Overdispersion diagnosis, negative binomial comparison, and quasi-likelihood intervals
- Multiplicative relativity tables for a pricing committee
- Holdout deviance, calibration, Lorenz curves, and Gini for risk segmentation
- Gradient boosting as a challenger to an interpretable tariff
- Data-quality handling for missing claim amounts, convention severities, and large claims
- Reproducible analysis on a public actuarial dataset
