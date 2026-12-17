# Statistical analysis

Each index has its own folder, entry script and results reports.

- [Need Index, expanded areas](need_index/results/expanded_areas/README.md) and [year sensitivity](need_index/results/factor_sensitivity/README.md) use `need_index/evaluate_need_index.py`.
- [Access Index](access/results/README.md) uses `access/evaluate_access.py`.
- [Rural Risk Index](rural_risk/results/README.md) uses `rural_risk/evaluate_rural_risk.py`.
- [Public SAMHI-3, equal and factor versions](public_samhi3/results/independent_versions/README.md) and [fixed, annual and rolling weights](public_samhi3/results/weight_windows/README.md) have their own scripts.

Each Access and Rural Risk script contains its own weighting calculations. `index_inputs.py` supplies input definitions. Each report includes a run command.
