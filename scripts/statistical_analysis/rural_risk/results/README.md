# Rural Risk Index expanded-area weighting comparison

The analysis combines dashboard inputs for Greater Lincolnshire, Nottinghamshire and Derbyshire, including North and North East Lincolnshire, and normalises indicators over the combined area. The statistical comparison uses 1,922 complete cases. Missing map inputs use the complete-case median and are labelled as estimates. The individual dashboard loaders supply GP allocations.

| Method | Rank correlation with equal weights | Priority areas shared with equal weights |
|---|---:|---:|
| PCA | 0.635 | 96 of 193 highest |
| One-factor analysis | 0.731 | 98 of 193 highest |
| CRITIC | 0.980 | 137 of 193 highest |
| Equal domains | 0.980 | 150 of 193 highest |

PCA and one-factor analysis produce signed coefficients. The dashboard displays their fixed scores as separate comparison layers. CRITIC and equal-domain presets use the dashboard's non-negative sliders and selected-area normalisation. The ranking comparison measures similarity to equal weights, and does not validate the index against an independent outcome.

`weights.csv`, `correlations.csv` and `ranking_comparison.csv` contain the detailed results. To rerun this index from the project root:

```bash
OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/rural_risk/evaluate_rural_risk.py
```

The script updates this index's columns in `datasets/expanded_index_comparison_scores.csv`, retaining the other index's columns.
