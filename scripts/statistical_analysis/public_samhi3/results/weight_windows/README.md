# Fixed, annual and rolling Public SAMHI-3 factor weights

This retrospective comparison fits one-factor maximum-likelihood models to all available England LSOAs, including Lincolnshire, using the current 2011–2025 Public SAMHI-3 component panel. Scores use the same frozen 2011–2025 standardisation reference. Depression and calibrated DLA/PIP are log1p-transformed before standardisation. Factor models are fitted on within-window standardised components, then their scoring coefficients are converted to the common reference scale and normalised to sum to one.

- **Fixed pooled** fits the full 2011–2025 panel once.
- **Annual** fits each year separately.
- **Rolling five-year** fits the selected year and previous four years, beginning in 2015.
- **Equal** gives each component one-third on the same fixed reference scale.

The comparison includes 2015–2025, when all three factor approaches have a full window. The fixed model and common reference use data through 2025, so earlier scores and comparisons are retrospective and use later information. Each annual and rolling fit includes the year being scored. Official SAMHI is joined only after scoring.

## Historical comparison with official SAMHI

Average annual results for 2015–2022. Rank correlation compares all areas with complete scores. Top-10% overlap measures the fraction of highest-ranked areas shared with official SAMHI.

| Method | England rank correlation | England top-10% overlap | Lincolnshire rank correlation | Lincolnshire top-10% overlap |
|---|---:|---:|---:|---:|
| Equal | 0.845 | 59.5% | 0.761 | 58.8% |
| Fixed pooled factor | 0.810 | 51.0% | 0.719 | 55.1% |
| Annual factor | 0.808 | 50.6% | 0.717 | 55.1% |
| Rolling five-year factor | 0.793 | 49.8% | 0.695 | 55.7% |

These are comparisons with official SAMHI, which shares inputs with SAMHI-3 and has an additional hospital-attendance component. They are not independent validation of mental health need.

## Weights for 2025

| Component | Equal | Fixed pooled | Annual | Rolling five-year |
|---|---:|---:|---:|---:|
| Antidepressant prescribing | 33.3% | 66.7% | 82.6% | 69.4% |
| QOF depression | 33.3% | 27.7% | 14.1% | 26.3% |
| DLA/PIP | 33.3% | 5.6% | 3.4% | 4.3% |

Prescribing's annual weight varied from 58.8% in 2022 to 82.6% in 2025. The rolling weight was 58.5% in 2022 and 69.4% in 2025. These are coefficients on the common standardised input scale. They are not estimates of causal importance or the proportion of mental health need attributable to each component.

In 2025, the annual factor ranking's Spearman correlation with the fixed factor ranking was 0.992 in Lincolnshire, and 42 of their highest-scoring 44 areas were shared. The rolling factor ranking correlation was 1.000 when rounded to three decimals, and all 44 areas were shared. A high rank correlation can coexist with changes in scores and weights.

## Matched-area scores through 2025

The following means use the same 434 Lincolnshire map areas each year. Fixed and equal scores have fixed weights and reference. Annual and rolling score changes also reflect their changing weights.

| Year | Equal | Fixed pooled | Annual | Rolling five-year |
|---|---:|---:|---:|---:|
| 2022 | 0.882 | 1.058 | 1.045 | 1.043 |
| 2023 | 0.905 | 1.168 | 1.186 | 1.164 |
| 2024 | 0.987 | 1.267 | 1.311 | 1.271 |
| 2025 | 1.121 | 1.389 | 1.445 | 1.404 |

The sources and definitions change during the period. The panel carries forward the 2022–23 QOF depression prevalence into 2024, and post-2022 benefit values use calibrated DWP data. The means are therefore not independently validated estimates of changes in mental health.

`weights.csv` records each year's component coefficients and window. `annual_comparison.csv`, `summary_2015_2022.csv`, `paired_trends_2022_2025.csv`, `fixed_reference.csv` and `lsoa11_scores.csv.gz` contain the detailed outputs. Run from the project root:

```bash
OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/public_samhi3/compare_weight_windows.py
```

The dashboard's existing scores have not been changed.
