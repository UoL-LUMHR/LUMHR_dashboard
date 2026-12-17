# Access Index expanded-area weighting comparison

The analysis combines dashboard inputs for Greater Lincolnshire, Nottinghamshire and Derbyshire, including North and North East Lincolnshire, and normalises indicators over the combined area. All 1,980 areas had complete inputs. The individual dashboard loaders supply GP allocations.

| Method | Rank correlation with equal weights | Priority areas shared with equal weights |
|---|---:|---:|
| PCA | 0.390 | 113 of 198 lowest |
| One-factor analysis | 0.444 | 114 of 198 lowest |
| CRITIC | 0.975 | 175 of 198 lowest |
| Equal domains | 0.817 | 152 of 198 lowest |

PCA and one-factor analysis produce signed coefficients. The dashboard displays their fixed scores as separate comparison layers. CRITIC and equal-domain presets use the dashboard's non-negative sliders and selected-area normalisation. The ranking comparison measures similarity to equal weights, and does not validate the index against an independent outcome.

`weights.csv`, `correlations.csv` and `ranking_comparison.csv` contain the detailed results. To rerun this index from the project root:

```bash
OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/access/evaluate_access.py
```

The script updates this index's columns in `datasets/expanded_index_comparison_scores.csv`, retaining the other index's columns.
