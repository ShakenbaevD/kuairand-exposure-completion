# Personalized vs. Random Exposure and Video Completion Rate (KuaiRand-1K)

[![Tests](https://github.com/ShakenbaevD/kuairand-exposure-completion/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ShakenbaevD/kuairand-exposure-completion/actions/workflows/tests.yml)

**Authors:** Azamat Zhumanov, Diyar Shakenbayev
**Repository:** https://github.com/ShakenbaevD/kuairand-exposure-completion

**Final paper:** [`paper/paper_final.pdf`](paper/paper_final.pdf) (4-page IEEE) ·
**Response to reviewers:** [`paper/response_letter.pdf`](paper/response_letter.pdf) ·
**Reproduce everything:** `python run_all.py`

## Research Question

Does personalized (algorithmic) video exposure increase the probability that a user watches a video to completion, compared with randomly exposed videos, after adjusting for video duration, prior user activity, and platform tab?

## Overview

This is a quantitative, quasi-experimental study on the public KuaiRand-1K dataset. Two exposure groups are compared over 2022-04-22 to 2022-05-08:

- **Personalized** (`is_rand = 0`): `log_standard_4_22_to_5_08_1k.csv`
- **Random** (`is_rand = 1`): `log_random_4_22_to_5_08_1k.csv`

A view is *completed* if `play_time_ms >= 0.9 * duration_ms` (robustness check: threshold 1.0).
Prior user activity is the number of interactions in `log_standard_4_08_to_4_21_1k.csv` (no records = 0).

Model (logistic regression, standard errors clustered by `user_id`):

```
logit(completed) ~ exposure + log(duration_s) + log(1 + activity) + C(tab)
```

where `exposure = 1 - is_rand` (1 = personalized, baseline = random).

- **H0:** OR <= 1 (personalized exposure does not increase completion odds)
- **H1:** OR > 1
- **Primary metric:** adjusted odds ratio of `exposure` with 95% CI. Decision rule: one-sided p < 0.05 and all guardrails pass.
- **Secondary metrics:** difference in completion rate (percentage points), difference in mean watch time (seconds).

## Planned Benchmarks

| ID | Metric | Type | Groups compared | Pass condition |
|----|--------|------|-----------------|----------------|
| B1 | Adjusted OR of exposure (95% CI) | Primary | Personalized vs. random | One-sided p < 0.05 and OR > 1 |
| B2 | Completion rate difference (p.p.) | Secondary | Personalized vs. random | Reported only |
| B3 | Mean watch time difference (s) | Secondary | Personalized vs. random | Reported only |
| G1 | Observations per group | Guardrail | Each group | >= 1000 |
| G2 | Share of missing values | Guardrail | Whole dataset | <= 1% |
| G3 | Model convergence | Guardrail | Logit model | Converges, no perfect separation |
| G4 | Sign robustness | Guardrail | Threshold 0.9 vs. 1.0 | Sign of beta_1 unchanged |

## Repository Structure

```
.
├── run_all.py               # ONE command: all numbers, tables and figures of the paper
├── configs/
│   ├── config.yaml          # full study (KuaiRand-1K in data/raw/)
│   └── config_sample.yaml   # smoke test on data/sample/
├── data/
│   ├── raw/                 # KuaiRand-1K logs (NOT tracked by git)
│   ├── sample/              # tiny synthetic sample (tracked)
│   └── processed/           # small result tables (tracked), see "Outputs" below
├── docs/
│   ├── methodology_card.md
│   └── domain_model.md      # formal model, loss, metrics, notation (LaTeX)
├── notebooks/
│   └── 01_data_analysis.ipynb   # Task 3 notebook (executed)
├── outputs/                 # results_full.json, robustness_full.json and their logs (tracked)
├── paper/                   # LaTeX source, figures, paper_final.pdf, paper_review.pdf, response_letter.pdf
├── reports/figures/         # README figures (.pdf + .png, 300 DPI)
├── src/
│   ├── main.py              # main logistic regression + guardrails G1-G4
│   ├── process_data.py      # cleaning, Table II, bootstrap CIs (paired for the difference)
│   ├── robustness.py        # peer-review sensitivity analyses: Table III, AME, E-value
│   ├── visualize.py         # README figures
│   └── make_paper_figs.py   # Fig. 2 of the paper
├── tests/test_analysis.py   # synthetic inputs, model checks and CLI tests
├── .github/workflows/tests.yml
├── requirements-test.txt
├── Dockerfile
├── requirements.txt         # exact version pins
├── requirements-notebook.txt
├── LICENSE
└── README.md
```

## System Requirements

- Python 3.13.9 (or Docker)
- Packages from `requirements.txt` (all versions pinned exactly)
- For the full run: KuaiRand-1K files in `data/raw/` (several hundred MB, free disk space recommended)

## Automated tests

Run the [test suite](tests/test_analysis.py) from the repository root with Python 3.13.9. It uses synthetic examples and the small CSV files already in this repository. No KuaiRand download is required.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q tests
```

With the original study dependencies installed, the same suite also runs with `python -m unittest discover -s tests -v`.

- Check exposure coding, prior activity, invalid rows and the exact 90% and 100% completion boundaries.
- Enumerate all four paired draws for a two-user bootstrap, preserving each user's views in both arms.
- Verify a known odds ratio of 9 and its user-clustered standard error. Compare the custom solver against statsmodels with and without fixed effects.
- Exercise all four guardrails, the one-sided significance cutoff and an end-to-end sample run in a temporary directory.

[GitHub Actions](https://github.com/ShakenbaevD/kuairand-exposure-completion/actions/workflows/tests.yml) runs pytest on pushes and pull requests. These checks cover the analysis logic. Reproducing the published estimates still requires the full logs.

## Quickstart (sample data, ~1 minute)

```bash
git clone https://github.com/ShakenbaevD/kuairand-exposure-completion.git
cd kuairand-exposure-completion
pip install -r requirements.txt && python src/main.py --config configs/config_sample.yaml
```

Results are written to `outputs/` (`results_*.json` and a log file).

> Note: the sample is tiny and synthetic. The model shows perfect separation, so the `model_ok` and `robustness_sign` guardrails are `False` and the decision is "do not reject H0". This is expected and only verifies that the pipeline runs end to end.

### Docker alternative

> The image was build-tested on 15 Dec 2026 (Docker on Linux): it installs `requirements.txt` and runs the
> sample smoke test. The full study needs the raw logs, so it is run with `python run_all.py` (see below).

```bash
docker build -t kuairand-exposure .
docker run --rm -v "$(pwd)/outputs:/app/outputs" kuairand-exposure
```

## Running on the Full Dataset

1. Download KuaiRand-1K from the official dataset site (https://kuairand.com) and unpack it.
2. Copy the three log files (`log_standard_4_08_to_4_21_1k.csv`, `log_standard_4_22_to_5_08_1k.csv`,
   `log_random_4_22_to_5_08_1k.csv`) into `data/raw/`.
3. Run everything with one command (about 10-15 minutes and 8+ GB of free RAM on a laptop):

```bash
pip install -r requirements.txt
python run_all.py
```

`python run_all.py --figures-only` rebuilds all figures from the tracked `data/processed/` files without the raw data.

### Outputs: which file produces which result

| Paper item | Produced by | File |
|---|---|---|
| Main OR, guardrails G1-G4 (§III-B) | `src/main.py` | `outputs/results_full.json`, `outputs/run.log` |
| Table II, ΔCR with paired bootstrap CI | `src/process_data.py` | `data/processed/metrics_summary.csv`, `data_quality.csv` |
| Table III, AME, E-value, duration bands, removed rows, zero play time | `src/robustness.py` | `outputs/robustness_full.json`, `data/processed/robustness_table.csv` |
| Views/users per scenario (R1.M2) | `src/robustness.py` | `data/processed/scenario_overlap.csv` |
| Duration overlap (R2.M4c) | `src/robustness.py` | `data/processed/duration_overlap.csv` |
| Zero play time by scenario | `src/robustness.py` | `data/processed/zero_play_by_scenario.csv` |
| Fig. 2 of the paper | `src/make_paper_figs.py` | `paper/figures/fig_results.pdf` |
| README figures | `src/visualize.py` | `reports/figures/*.pdf`, `*.png` |

Raw data is excluded from git by `.gitignore`. There are no model weights: the "model" is a logistic regression whose
coefficients and covariance are in the JSON outputs above.

## Results & Discussion

Baseline = random exposure, Proposed = personalized exposure (same period, 22.04–08.05.2022).
Values are Mean ± SD or Median (p25–p75); CIs are 95% percentile-bootstrap intervals (seed 42, 1000 replicates,
users resampled for completion rate). The table is generated by `python src/process_data.py --update-readme`.

<!-- RESULTS_TABLE_START -->
| Metric | Baseline: Random exposure | Proposed: Personalized exposure |
|---|---|---|
| Views after cleaning (n) | 41,718 | 6,129,856 |
| Users (n) | 1,000 | 1,000 |
| Completion rate, % [95% bootstrap CI] | 4.08 [3.71, 4.46] | 19.35 [18.41, 20.32] |
| Watch time, s: Mean ± SD | 6.85 ± 18.01 | 15.38 ± 35.26 |
| Watch time, s: Median (p25–p75) | 2.10 (1.33–4.62) | 3.21 (1.08–13.27) |
| Watch time p95, s [95% CI] | 27.53 [26.38, 28.72] | 73.81 [72.79, 77.09] |
| Watch time p99, s [95% CI] | 89.64 [85.62, 93.30] | 173.50 [166.63, 178.56] |
| Guardrail: invalid/missing rows, % | 3.04 | 7.92 |

Difference in completion rate (Personalized − Random): **15.27 p.p.** (95% paired user-cluster bootstrap CI [14.38, 16.25]).

Adjusted odds ratio of completion (logistic regression, cluster-robust SE): **OR = 6.022**, 95% CI [5.200, 6.974], one-sided p = 2.527e-127.
<!-- RESULTS_TABLE_END -->

### Sensitivity analyses (peer review, Table III of the paper)

All models: logistic regression with standard errors clustered by user (`outputs/robustness_full.json`).

| Specification | Views | OR [95% CI] |
|---|---|---|
| Main model, τ = 0.9 | 6,171,574 | 6.02 [5.20, 6.97] |
| Scenario 1 only (common support) | 4,144,030 | 6.05 [5.20, 7.03] |
| Duration deciles | 6,171,574 | 6.16 [5.33, 7.12] |
| Duration B-spline (df = 6) | 6,171,574 | 6.14 [5.30, 7.10] |
| User fixed effects | 6,171,574 | 7.95 [7.40, 8.54] |
| Same videos (random pool), scenario 1 | 49,082 | 6.26 [5.58, 7.01] |
| + video fixed effects | 11,439 | 4.65 [3.98, 5.43] |
| Pre-period video covariates | 6,171,574 | 6.06 [5.27, 6.96] |
| Threshold τ = 0.5 / 0.7 / 1.0 | 6,171,574 | 5.52 / 5.93 / 5.81 |
| Watch ratio, fractional logit | 6,171,574 | 3.76 [3.44, 4.11] |
| Excluding zero play time | 5,016,225 | 6.11 [5.26, 7.09] |
| Hour-of-day control | 6,171,574 | 6.04 [5.20, 7.02] |

Average marginal effect: **+14.9 p.p.** [14.0, 15.7]. E-value: 4.3 (lower CI limit: 4.0).

![Completion rate by scenario](reports/figures/fig1_latency_vs_load.png)

**Figure 1.** Completion rate (% of views) per recommendation scenario (tab). Error bars: 95% bootstrap CI.
Scenarios are categories, so points are not joined by lines; 99.1% of random views are in scenario 1.
The file name follows the course template; "load" here is the recommendation scenario because this study has no request-rate benchmark.

![Watch time and duration by exposure](reports/figures/fig2_distribution_boxplot.png)

**Figure 2.** (a) Watch time of views with watch time > 0 and (b) video duration by exposure type, log scale.
Box = p25–p75, line = median, whiskers = 1.5·IQR. Zero watch times (18.8% of personalized and 0.9% of random views)
cannot be drawn on a log axis and are left out of panel (a). Vector versions (`.pdf`) are in `reports/figures/`.

**Interpretation and limitations.** The study is observational, so any difference is an adjusted association, not a causal effect.
Random exposure draws from a small video pool; comparing the same videos with video fixed effects lowers the OR to 4.65,
so the pool explains part, but not most, of the association. Completion measures engagement, not satisfaction.
See `docs/methodology_card.md` for all threats to validity.

## Domain Model

The formal problem definition (target variable, logistic model, binary cross-entropy loss, metrics, guardrails, notation table
and a data-flow diagram) is in [`docs/domain_model.md`](docs/domain_model.md).

## Reproducing Task 3 (step by step)

`python run_all.py` runs the same steps; the commands below run them one by one.

```bash
pip install -r requirements.txt -r requirements-notebook.txt
python src/main.py --config configs/config.yaml          # logistic regression -> outputs/results_full.json
python src/process_data.py --config configs/config.yaml --update-readme   # data/processed/*.csv + README table
python src/visualize.py --config configs/config.yaml     # reports/figures/*.pdf and *.png (300 DPI)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb
```

The raw logs (about 850 MB) must be in `data/raw/` (see "Running on the Full Dataset" above). Only the small processed files are tracked by git.
`src/visualize.py` needs only `data/processed/`, so the figures can be rebuilt without the raw data.

## Pre-committed analysis plan

The model, the decision rule and guardrails G1-G4 were committed on 12 Oct 2026 (`aca07f1` config, `b2000f0`
`src/main.py`), before the first full-data results were committed on 5 Nov 2026 (`3560dea`). The sensitivity
analyses in `src/robustness.py` were added after peer review (Dec 2026) and are exploratory.

## Design trade-offs

- **Logistic regression, not a causal ML model.** The outcome is binary and the question is one adjusted effect
  size with a pre-committed one-sided test, so a logit with user-clustered errors is the simplest model that answers it.
  Robustness to the model form is checked with splines, fixed effects and a fractional logit (Table III).
- **Regression adjustment, not propensity-score matching.** 99.1% of random views are in one scenario and the groups
  differ in size by a factor of 147, so we compare within scenario 1, within user and within video instead.
- **Compute.** 6.17 M views fit in 8 GB of RAM; a dense design with 1,000 user dummies would need
  about 49 GB, so fixed effects are absorbed in our own Newton solver, which reproduces statsmodels without fixed
  effects (`python src/robustness.py --self-test`). Watch-time quantile CIs are bootstrapped on a seeded sample
  of at most 50,000 views per group, so they are approximate.

## Ethics and data use

KuaiRand-1K is a public research dataset released by Kuaishou; user and video IDs are anonymized, and we neither
use personal data nor try to re-identify anyone. We use the logs under the terms published on kuairand.com and do not
redistribute them (raw data are excluded by `.gitignore`). The study only analyses existing logs: we exposed no user
to any intervention. Completion measures engagement, not wellbeing. A recommender tuned only for completion can
reward compulsive viewing (see Saig and Rosenfeld, ICML 2023, on suggesting breaks), so our effect size must not be
read as evidence that more personalization is better for users.

## Dataset Citation

Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., He, X. (2022). *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos.* CIKM 2022.

## License

Released under the MIT License (see `LICENSE`).
