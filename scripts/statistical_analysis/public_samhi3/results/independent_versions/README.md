# Public SAMHI-3 component-only weighting comparison

This analysis constructs two Public SAMHI-3 versions from prescribing, QOF depression and calibrated DLA/PIP for 2011–2025. It uses the current `load_panel` preparation used by the SAMHI-3 pipeline. The equal-weight and one-factor maximum-likelihood versions use the same complete cases, transformations and pooled 2011–2025 standardisation reference. Depression and DLA/PIP receive a `log1p` transformation before standardisation. The factor score coefficients are normalised to sum to one, giving an index on the same component scale. Weights and reference statistics are fixed across years.

| Component | Equal weight | Factor score coefficient |
|---|---:|---:|
| Antidepressant prescribing | 33.3% | 66.7% |
| QOF depression | 33.3% | 27.7% |
| DLA/PIP | 33.3% | 5.6% |

Official SAMHI is joined after the two scores are constructed, solely for comparison. The component panel uses historical PLDR indicators and a DWP-to-PLDR calibration for later benefits data, so the source data are not independent of PLDR. The factor analysis uses no official SAMHI score as a target. The three equal weights and the single factor are design choices and neither establishes the true shares of mental health need.

## Comparison with official SAMHI, 2011–2022

The table shows mean annual Spearman correlations and top-10% overlap across available 2021 LSOA map areas. Split 2011 LSOAs are represented by multiple 2021 areas with the same parent score. Lincolnshire contains 435 map areas. The comparison is retrospective: the standardisation and factor model were fitted using all available years through 2025. Official SAMHI and Public SAMHI-3 share components, and official SAMHI includes hospital attendances.

| Geography | Equal rank correlation | Factor rank correlation | Equal top-10% overlap | Factor top-10% overlap |
|---|---:|---:|---:|---:|
| England | 0.840 | 0.804 | 59.3% | 50.8% |
| Lincolnshire | 0.760 | 0.714 | 60.0% | 56.4% |

These numbers differ from earlier comparisons because the input source, fixed reference, complete-case sample and/or weights differ. They describe agreement with official SAMHI, rather than independent validity.

## Changes through 2025

The table uses areas with complete scores in every year from 2022–2025: 33,264 England map areas, including 434 in Lincolnshire. These are means on each version's fixed score scale; the two versions' levels should be interpreted separately.

| Year | England equal mean | England factor mean | Lincolnshire equal mean | Lincolnshire factor mean |
|---|---:|---:|---:|---:|
| 2022 | 0.596 | 0.617 | 0.882 | 1.058 |
| 2023 | 0.611 | 0.705 | 0.905 | 1.168 |
| 2024 | 0.688 | 0.781 | 0.987 | 1.267 |
| 2025 | 0.810 | 0.883 | 1.121 | 1.389 |

The input definitions and sources change over time. In particular, the panel carries the 2022–23 QOF depression prevalence forward into panel year 2024, rather than using the 2023–24 incidence measure. Post-2022 DLA/PIP values use calibrated DWP data rather than the historical PLDR series, and later QOF values are allocated from practice data. These changes and the differing available samples affect interpretation of temporal changes; the increases are not independently validated estimates of changes in population mental health.

In 2025, the two versions shared 37 of Lincolnshire's highest-scoring 44 areas. This comparison uses all 435 areas with complete data that year. Annual results, source counts, coverage, weights and per-LSOA scores are saved as CSV files in this folder.

Run from the project root:

```bash
OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/public_samhi3/evaluate_independent_versions.py
```

The output is an exploratory retrospective calculation and does not change the dashboard's existing proxy or forecasts. To apply the model to later years on the same scale, reuse the saved 2011–2025 means, standard deviations, transformations and factor weights. Re-fitting changes the scale and requires versioning and review.
