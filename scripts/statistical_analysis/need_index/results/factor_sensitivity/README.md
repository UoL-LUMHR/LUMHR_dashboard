# Need Index factor-weight sensitivity

This analysis uses one-factor maximum-likelihood factor analysis on the dashboard's six Need Index inputs for the 435 Lincolnshire map LSOAs. It repeats the calculation for each available DWP year, 2023–2025, and SAMHI years 2020–2022. Every scenario uses the same QOF 2024–25 and May 2026 prescribing snapshots and the dashboard's own per-scenario min–max scaling. These are sensitivity scenarios, not three independently observed annual Need Index datasets.

The factor model is fitted on complete cases with each component standardised. Its score coefficients are converted back to the dashboard's min–max scales and normalised to sum to one. The dashboard calculation is used to score all 435 areas, including its renormalisation for unavailable inputs. In 2023, one LSOA lacks a PIP input and the model is fitted on 434 complete cases.

## Weights, holding official SAMHI at 2022

| Component | Equal | DWP 2023 | DWP 2024 | DWP 2025 |
|---|---:|---:|---:|---:|
| QOF depression | 16.7% | 5.8% | 5.5% | 5.4% |
| QOF serious mental illness | 16.7% | 8.0% | 7.7% | 7.6% |
| Antidepressant prescribing | 16.7% | 12.3% | 11.5% | 11.2% |
| Official SAMHI | 16.7% | 35.9% | 34.8% | 34.5% |
| DLA | 16.7% | 17.3% | 12.8% | 13.3% |
| PIP | 16.7% | 20.6% | 27.8% | 28.0% |
| Rank correlation with equal weights | 1.000 | 0.960 | 0.956 | 0.955 |
| Top 44 areas shared with equal weights | 44 | 39 | 39 | 38 |

Changing the benefit year shifts the balance between DLA and PIP. SAMHI remains the largest factor-score coefficient in each scenario. Changing the SAMHI year as well gives rank correlations between 0.955 and 0.966 with the corresponding equal-weight score, and 36–40 of the top 44 areas remain the same. The full nine-scenario results and factor loadings are in the CSV files.

These comparisons indicate sensitivity to the chosen inputs and weights. Without an independent, suitably matched outcome, they do not identify the weighting that best measures need. Official SAMHI overlaps with other components, including depression, prescribing and benefit indicators. The current inputs span multiple periods, so these scores should not be interpreted as a matched annual trend.

The current app does not provide a complete aligned historical series for all six inputs. Annual and five-year rolling factor weights like the SAMHI-3 exercise require a comparable annual panel, including historical QOF serious mental illness, prescribing, DLA and PIP, and a consistent approach to SAMHI after 2022. Repeating the current QOF and prescribing values across years would not provide such a panel.

Files include scenario weights, scores, rankings and factor diagnostics. Run from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/need_index/evaluate_need_index.py --analysis sensitivity
```

This analysis does not change the dashboard weights.
