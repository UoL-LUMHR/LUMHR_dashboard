"""Compare fixed, annual and five-year rolling factor weights for SAMHI-3.

Run from the repository root:
 OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/public_samhi3/compare_weight_windows.py

All scores use one frozen 2011–2025 reference. Window-specific factor models
are fitted on within-window standardized values, and their coefficients are
converted to the common fixed scale. Official SAMHI is used only to evaluate.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler
from evaluate_independent_versions import load_current_panel, COMPONENTS, DISTRICTS, top_ids

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'datasets'
OUTPUT = ROOT / 'scripts/statistical_analysis/public_samhi3/results/weight_windows'


def factor_coefficients(matrix):
    window_scaler = StandardScaler().fit(matrix)
    standardized = window_scaler.transform(matrix)
    model = FactorAnalysis(n_components=1, svd_method='lapack', max_iter=3000).fit(standardized)
    scores = model.transform(standardized).ravel()
    coefficients = np.linalg.lstsq(standardized, scores, rcond=None)[0]
    if coefficients.sum() < 0:
        coefficients *= -1
    coefficients /= window_scaler.scale_
    weights = coefficients / coefficients.sum()
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Factor coefficients cannot be expressed as positive weights')
    return weights, model.noise_variance_, model.n_iter_


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load_current_panel()
    data = data[data.year.between(2011, 2025)].copy()
    for component in COMPONENTS:
        data[component] = pd.to_numeric(data[component], errors='coerce')
    data = data.dropna(subset=COMPONENTS).copy()
    if data.duplicated(['lsoa11', 'year']).any():
        raise ValueError('Duplicate area-year input')
    values = data[COMPONENTS].copy()
    if (values[COMPONENTS[1:]] <= -1).any().any():
        raise ValueError('Invalid input for log1p')
    values[COMPONENTS[1:]] = np.log1p(values[COMPONENTS[1:]])
    reference = StandardScaler().fit(values)
    z = reference.transform(values)
    year_values = data.year.to_numpy()
    fixed, _, _ = factor_coefficients(z)
    rows = []
    for year in range(2015, 2026):
        current = year_values == year
        annual, annual_noise, annual_iterations = factor_coefficients(z[current])
        rolling_mask = (year_values >= year - 4) & (year_values <= year)
        rolling, rolling_noise, rolling_iterations = factor_coefficients(z[rolling_mask])
        for method, weights, fit_start, fit_end, nfit, noise, iterations in [
            ('equal', np.ones(3) / 3, 2011, 2025, len(z), [np.nan]*3, np.nan),
            ('fixed_pooled', fixed, 2011, 2025, len(z), [np.nan]*3, np.nan),
            ('annual', annual, year, year, int(current.sum()), annual_noise, annual_iterations),
            ('rolling_5_year', rolling, year-4, year, int(rolling_mask.sum()), rolling_noise, rolling_iterations),
        ]:
            for component, weight, unique in zip(COMPONENTS, weights, noise):
                rows.append({'year':year, 'method':method, 'component':component, 'weight':weight, 'fit_start':fit_start, 'fit_end':fit_end, 'fit_rows':nfit, 'unique_variance':unique, 'iterations':iterations})
            data.loc[current, method] = z[current] @ weights
    weights = pd.DataFrame(rows)
    weights.to_csv(OUTPUT / 'weights.csv', index=False)
    pd.DataFrame({'component':COMPONENTS,'reference_mean':reference.mean_,'reference_std':reference.scale_}).to_csv(OUTPUT/'fixed_reference.csv',index=False)
    official = pd.read_csv(DATA/'samhi/samhi_21_01_v5.00_2011_2022_LSOA.csv',usecols=['lsoa11']+[f'samhi_index.{y}' for y in range(2015,2023)]).melt(id_vars='lsoa11',var_name='year',value_name='samhi')
    official['year'] = official.year.str[-4:].astype(int)
    scores=data[data.year.ge(2015)][['lsoa11','year','equal','fixed_pooled','annual','rolling_5_year']].merge(official,on=['lsoa11','year'],how='left',validate='one_to_one')
    scores.to_csv(OUTPUT/'lsoa11_scores.csv.gz',index=False)
    lookup_path=DATA/'lsoa/lsoa_2011_to_2021_lookup/LSOA_(2011)_to_LSOA_(2021)_to_Local_Authority_District_(2022)_Exact_Fit_Lookup_for_EW_(V3).csv'
    lookup=pd.read_csv(lookup_path,usecols=['LSOA11CD','LSOA21CD','LAD22NM'],dtype=str).rename(columns={'LSOA11CD':'lsoa11'}).drop_duplicates('LSOA21CD')
    with (DATA/'lsoa/england_lsoa_2021.geojson').open() as stream:
        ids={f['properties']['LSOA21CD'] for f in json.load(stream)['features']}
    mapped=lookup[lookup.LSOA21CD.isin(ids)].merge(scores,on='lsoa11',validate='many_to_many')
    results=[]
    for scope,subset in [('England',mapped),('Lincolnshire',mapped[mapped.LAD22NM.isin(DISTRICTS)])]:
        for year,group in subset.groupby('year'):
            fixed_top,n=top_ids(group,'fixed_pooled')
            valid=group.dropna(subset=['samhi'])
            official_top=top_ids(valid,'samhi')[0] if len(valid) else set()
            for method in ['equal','fixed_pooled','annual','rolling_5_year']:
                chosen,_=top_ids(group,method)
                row={'scope':scope,'year':year,'method':method,'lsoas':len(group),'mean_score':group[method].mean(),'rank_vs_fixed':spearmanr(group[method],group.fixed_pooled).statistic,'top_count':n,'top_overlap_fixed':len(chosen & fixed_top)}
                if len(valid):
                    chosen_valid,official_n=top_ids(valid,method)
                    row.update({'rank_vs_samhi':spearmanr(valid[method],valid.samhi).statistic,'top_overlap_samhi':len(chosen_valid & official_top),'top_overlap_samhi_fraction':len(chosen_valid & official_top)/official_n})
                results.append(row)
    result=pd.DataFrame(results)
    result.to_csv(OUTPUT/'annual_comparison.csv',index=False)
    summary=result[result.year.between(2015,2022)].groupby(['scope','method'])[['rank_vs_samhi','top_overlap_samhi_fraction','rank_vs_fixed']].mean()
    summary.to_csv(OUTPUT/'summary_2015_2022.csv')
    recent=mapped[mapped.year.between(2022,2025)]
    complete=recent.groupby('LSOA21CD').year.nunique()
    recent=recent[recent.LSOA21CD.isin(complete[complete.eq(4)].index)]
    trend=[]
    for scope,subset in [('England',recent),('Lincolnshire',recent[recent.LAD22NM.isin(DISTRICTS)])]:
        for year,group in subset.groupby('year'):
            for method in ['equal','fixed_pooled','annual','rolling_5_year']:
                trend.append({'scope':scope,'year':year,'method':method,'lsoas':len(group),'mean_score':group[method].mean()})
    pd.DataFrame(trend).to_csv(OUTPUT/'paired_trends_2022_2025.csv',index=False)
    print(summary.round(4).to_string())
    print('\nWeights by year')
    print(weights[weights.component.eq('antidep_rate')].pivot(index='year',columns='method',values='weight').round(4).to_string())
    print('\n2025')
    print(result[result.year.eq(2025)].round(4).to_string(index=False))

if __name__ == '__main__':
    main()
