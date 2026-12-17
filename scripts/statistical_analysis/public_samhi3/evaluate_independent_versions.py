"""Build and compare equal-weight and factor-analysis Public SAMHI-3 scores.

Run from the project root:
  OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/public_samhi3/evaluate_independent_versions.py

Both indices use the same complete 2011–2025 input panel, fixed reference and
log1p transformations. Official SAMHI is joined only after scoring.
"""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'datasets'
OUTPUT = ROOT / 'scripts/statistical_analysis/public_samhi3/results/independent_versions'
COMPONENTS = ['antidep_rate', 'qof_dep_pct', 'dla_pip_calibrated']
DISTRICTS = {'Boston', 'East Lindsey', 'Lincoln', 'North Kesteven', 'South Holland', 'South Kesteven', 'West Lindsey'}


def load_current_panel():
    directory = ROOT / 'scripts/machine_learning/samhi'
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location('public_samhi3_existing', directory / '14_public_samhi3_index.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_panel(ROOT)


def top_ids(group, column):
    count = int(np.ceil(len(group) * 0.1))
    return set(group.nlargest(count, column, keep='first')['LSOA21CD']), count


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panel = load_current_panel()
    panel = panel[panel.year.between(2011, 2025)].copy()
    if panel.duplicated(['lsoa11', 'year']).any():
        raise ValueError('Component panel has duplicate LSOA-year rows')
    for column in COMPONENTS:
        panel[column] = pd.to_numeric(panel[column], errors='coerce')
    panel['complete'] = panel[COMPONENTS].notna().all(axis=1)
    complete = panel.loc[panel.complete].copy()
    if (complete[COMPONENTS[1:]] <= -1).any().any():
        raise ValueError('log1p inputs must exceed -1')
    transformed = complete[COMPONENTS].copy()
    transformed[COMPONENTS[1:]] = np.log1p(transformed[COMPONENTS[1:]])
    scaler = StandardScaler().fit(transformed)
    z = scaler.transform(transformed)
    model = FactorAnalysis(n_components=1, svd_method='lapack', max_iter=3000).fit(z)
    factor_scores = model.transform(z).ravel()
    coefficients = np.linalg.lstsq(z, factor_scores, rcond=None)[0]
    if coefficients.sum() < 0:
        coefficients *= -1
    weights = coefficients / coefficients.sum()
    if (weights < 0).any():
        raise ValueError('Factor scoring weights contain negative values')
    complete['equal_score'] = z.mean(axis=1)
    complete['factor_score'] = z @ weights
    pd.DataFrame({'component': COMPONENTS, 'transformation': ['none', 'log1p', 'log1p'], 'reference_mean': scaler.mean_, 'reference_std': scaler.scale_, 'equal_weight': 1 / 3, 'factor_weight': weights, 'factor_loading': model.components_[0], 'factor_unique_variance': model.noise_variance_}).to_csv(OUTPUT / 'weights_and_reference.csv', index=False)
    pd.DataFrame({'year': list(range(2011, 2026)), 'total_rows': [int(panel.year.eq(y).sum()) for y in range(2011, 2026)], 'complete_rows': [int((panel.year.eq(y) & panel.complete).sum()) for y in range(2011, 2026)]}).to_csv(OUTPUT / 'coverage.csv', index=False)
    source_columns = [col for col in ['dla_pip_source', 'qof_dep_source', 'qof_public_source_year', 'qof_public_source'] if col in complete.columns]
    if source_columns:
        complete.groupby(['year', *source_columns], dropna=False).size().rename('rows').reset_index().to_csv(OUTPUT / 'source_vintages.csv', index=False)
    official = pd.read_csv(DATA / 'samhi/samhi_21_01_v5.00_2011_2022_LSOA.csv', usecols=['lsoa11'] + [f'samhi_index.{year}' for year in range(2011, 2023)])
    official = official.melt(id_vars='lsoa11', var_name='year', value_name='official_samhi')
    official['year'] = official.year.str[-4:].astype(int)
    scores = complete[['lsoa11', 'year', 'equal_score', 'factor_score']].merge(official, on=['lsoa11', 'year'], how='left', validate='one_to_one')
    scores.to_csv(OUTPUT / 'lsoa11_scores.csv.gz', index=False)
    lookup_path = DATA / 'lsoa/lsoa_2011_to_2021_lookup/LSOA_(2011)_to_LSOA_(2021)_to_Local_Authority_District_(2022)_Exact_Fit_Lookup_for_EW_(V3).csv'
    lookup = pd.read_csv(lookup_path, usecols=['LSOA11CD', 'LSOA21CD', 'LAD22NM'], dtype=str).rename(columns={'LSOA11CD': 'lsoa11'}).drop_duplicates('LSOA21CD')
    with (DATA / 'lsoa/england_lsoa_2021.geojson').open() as stream:
        ids = {feature['properties']['LSOA21CD'] for feature in json.load(stream)['features']}
    mapped = lookup[lookup.LSOA21CD.isin(ids)].merge(scores, on='lsoa11', validate='many_to_many')
    # Compare changes on the same map areas in every year, avoiding changes in
    # coverage being mistaken for changes in scores.
    recent = mapped[mapped.year.between(2022, 2025)]
    paired = recent.groupby('LSOA21CD')['year'].nunique()
    recent = recent[recent.LSOA21CD.isin(paired[paired.eq(4)].index)]
    paired_rows = []
    for scope, subset in [('England', recent), ('Lincolnshire', recent[recent.LAD22NM.isin(DISTRICTS)])]:
        for year, group in subset.groupby('year'):
            paired_rows.append({'scope': scope, 'year': year, 'lsoas': len(group), 'equal_mean': group.equal_score.mean(), 'factor_mean': group.factor_score.mean()})
    pd.DataFrame(paired_rows).to_csv(OUTPUT / 'paired_2022_2025_trends.csv', index=False)
    results = []
    for scope, subset in [('England', mapped), ('Lincolnshire', mapped[mapped.LAD22NM.isin(DISTRICTS)])]:
        for year, group in subset.groupby('year'):
            equal_top, n = top_ids(group, 'equal_score')
            factor_top, _ = top_ids(group, 'factor_score')
            row = {'scope': scope, 'year': year, 'lsoas': len(group), 'equal_mean': group.equal_score.mean(), 'factor_mean': group.factor_score.mean(), 'equal_factor_spearman': spearmanr(group.equal_score, group.factor_score).statistic, 'top_count': n, 'equal_factor_top_overlap': len(equal_top & factor_top), 'equal_factor_top_overlap_fraction': len(equal_top & factor_top) / n}
            valid = group.dropna(subset=['official_samhi'])
            if not valid.empty:
                official_top, official_n = top_ids(valid, 'official_samhi')
                for method in ['equal', 'factor']:
                    method_top, _ = top_ids(valid, method + '_score')
                    row[method + '_official_spearman'] = spearmanr(valid[method + '_score'], valid.official_samhi).statistic
                    row[method + '_official_top_overlap'] = len(method_top & official_top)
                    row[method + '_official_top_overlap_fraction'] = len(method_top & official_top) / official_n
            results.append(row)
    result = pd.DataFrame(results)
    result.to_csv(OUTPUT / 'annual_results.csv', index=False)
    summary = result[result.year.between(2011, 2022)].groupby('scope')[['equal_official_spearman', 'factor_official_spearman', 'equal_official_top_overlap_fraction', 'factor_official_top_overlap_fraction']].mean()
    summary.to_csv(OUTPUT / 'official_comparison_summary.csv')
    print('weights', dict(zip(COMPONENTS, weights)))
    print(summary.round(4).to_string())
    print(result[result.year.ge(2022)][['scope', 'year', 'lsoas', 'equal_mean', 'factor_mean', 'equal_factor_spearman', 'equal_factor_top_overlap', 'top_count']].round(4).to_string(index=False))

if __name__ == '__main__':
    main()
