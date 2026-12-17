# Need Index weighting across expanded areas

This analysis fits Need Index weights jointly across Greater Lincolnshire (including North and North East Lincolnshire), Nottinghamshire and Derbyshire. It combines the dashboard's separate Greater Lincolnshire, Nottinghamshire and Derbyshire Need Index input loaders, then applies the dashboard's min–max normalisation across the combined area. The geographic areas do not overlap. GP practice inputs are allocated using each loader's own practice and registration mappings, so this is a combined analysis of those dashboard outputs; it is not a newly constructed single regional practice crosswalk.

The data contain 1,980 2021 LSOAs: 435 in Lincolnshire, 103 in North Lincolnshire, 107 in North East Lincolnshire, 684 in Nottinghamshire and 651 in Derbyshire. PCA, one-factor maximum-likelihood factor analysis and CRITIC use 1,975 complete LSOAs. The dashboard scoring function scores all 1,980, renormalising available input weights where needed. Inputs use QOF 2024–25, May 2026 prescribing, 2022 official SAMHI and 2025 DWP DLA/PIP. They do not form a time-matched annual dataset.

| Component | Equal | PCA | One-factor analysis | CRITIC | Equal domains |
|---|---:|---:|---:|---:|---:|
| QOF depression | 16.7% | 10.7% | 4.4% | 21.1% | 11.1% |
| QOF serious mental illness | 16.7% | 10.2% | 3.7% | 21.9% | 11.1% |
| Antidepressant prescribing | 16.7% | 11.4% | 3.9% | 19.6% | 11.1% |
| Official SAMHI | 16.7% | 21.5% | 57.5% | 11.2% | 33.3% |
| DLA | 16.7% | 13.7% | 8.6% | 18.5% | 16.7% |
| PIP | 16.7% | 32.5% | 21.7% | 7.8% | 16.7% |
| Rank correlation with equal weights | 1.000 | 0.983 | 0.915 | 0.993 | 0.982 |
| Areas shared with equal-weight top 198 | 198 | 172 | 142 | 186 | 171 |

PCA uses the first principal component. Factor-score coefficients are converted to the dashboard's normalised input scales. CRITIC uses the inputs' variation and intercorrelation. Equal domains gives one-third each to primary care, SAMHI and benefits, with equal weights within a domain. The domain grouping is a design choice.

The factor method gives official SAMHI the largest coefficient. SAMHI already incorporates indicators related to depression, prescribing and benefit claims. Rank correlations and top-area overlaps describe agreement with the equal-weight index. They do not establish which method best measures mental health need. No independent outcome is used.

`ranking_comparison.csv` includes each area's local top 10%, ranked within that area but using the combined-area normalisation and combined-area fitted weights. These are not rankings calculated using each individual map scope's separate normalisation. `weights.csv`, `component_correlations.csv`, `factor_diagnostics.csv` and `lsoa_scores.csv` contain the detailed outputs.

Run from the project root:

```bash
OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/need_index/evaluate_need_index.py --analysis expanded
```
