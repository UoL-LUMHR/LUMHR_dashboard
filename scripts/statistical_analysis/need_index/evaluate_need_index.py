"""Run Need Index weighting experiments.

Run from project root:
    OPENBLAS_NUM_THREADS=1 scripts/.venv/bin/python scripts/statistical_analysis/need_index/evaluate_need_index.py

Use --analysis expanded or --analysis sensitivity to run one comparison.
"""
import argparse
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import FactorAnalysis, PCA

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/flask'))
import app
from core.need_index import apply_need_index
sys.path.insert(0, str(ROOT / "scripts/statistical_analysis"))
from index_inputs import INPUTS, NORMALIZED, LABELS, SAMHI_COLUMN

OUTPUT = ROOT / 'scripts/statistical_analysis/need_index/results/expanded_areas'


def run_expanded_areas():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    parts=[]
    for scope in ['greater_lincolnshire', 'nottinghamshire', 'derbyshire']:
        part=app._get_current_area_need_metrics(scope, 2025).copy()
        part['analysis_region']={'greater_lincolnshire':'Greater Lincolnshire', 'nottinghamshire':'Nottinghamshire', 'derbyshire':'Derbyshire'}[scope]
        parts.append(part)
    data=pd.concat(parts,ignore_index=True).set_index('LSOA_CODE')
    if not data.index.is_unique:
        raise ValueError('Dashboard area scopes overlap')
    lookup_path=ROOT/'datasets/lsoa/lsoa_2011_to_2021_lookup/LSOA_(2011)_to_LSOA_(2021)_to_Local_Authority_District_(2022)_Exact_Fit_Lookup_for_EW_(V3).csv'
    lookup=pd.read_csv(lookup_path,usecols=['LSOA21CD','LAD22NM'],dtype=str).drop_duplicates('LSOA21CD').set_index('LSOA21CD')
    data['district']=data.index.map(lookup.LAD22NM)
    if data.district.isna().any():
        raise ValueError('Missing district lookup')
    data.loc[data.district.isin(app.LINCOLNSHIRE_LADS_SET),'analysis_region']='Lincolnshire'
    data.loc[data.district.eq('North Lincolnshire'),'analysis_region']='North Lincolnshire'
    data.loc[data.district.eq('North East Lincolnshire'),'analysis_region']='North East Lincolnshire'
    base=apply_need_index(data,1,1,1,1,SAMHI_COLUMN,1,1)
    complete=data[INPUTS].apply(pd.to_numeric,errors='coerce').notna().all(axis=1)
    x=base.loc[complete,NORMALIZED].copy();x.columns=LABELS
    sd=x.std(ddof=0)
    if (sd<=0).any():
        raise ValueError('Constant indicator in fit data')
    z=(x-x.mean())/sd
    pca=PCA(n_components=1).fit(z)
    factor=FactorAnalysis(n_components=1,svd_method='lapack',max_iter=3000).fit(z)
    if factor.n_iter_>=3000:
        raise ValueError('Factor analysis did not converge')
    factor_score=factor.transform(z).ravel()
    factor_coef=np.linalg.lstsq(z,factor_score,rcond=None)[0]/sd.to_numpy()
    if factor_coef.sum()<0:
        factor_coef=-factor_coef
    pca_coef=pca.components_[0]/sd.to_numpy()
    if pca_coef.sum()<0:
        pca_coef=-pca_coef
    critic=sd.to_numpy()*(1-x.corr().to_numpy()).sum(axis=0)
    methods={'Equal':np.ones(6),'PCA':pca_coef,'Factor analysis':factor_coef,'CRITIC':critic,'Equal domains':np.array([1/9,1/9,1/9,1/3,1/6,1/6])}
    weights=pd.DataFrame({name:values/values.sum() for name,values in methods.items()},index=LABELS)
    weights.to_csv(OUTPUT/'weights.csv',index_label='component')
    x.corr().to_csv(OUTPUT/'component_correlations.csv',index_label='component')
    pd.DataFrame({'component':LABELS,'loading':factor.components_[0],'unique_variance':factor.noise_variance_}).to_csv(OUTPUT/'factor_diagnostics.csv',index=False)
    scores=pd.DataFrame({'region':data.analysis_region,'district':data.district})
    for method in weights:
        w=weights[method].to_numpy()
        if (w<0).any():
            raise ValueError(f'{method} produced negative coefficients')
        scores[method]=apply_need_index(data,*w[:4],SAMHI_COLUMN,*w[4:]).Need_Index
    scores.to_csv(OUTPUT/'lsoa_scores.csv',index_label='lsoa21')
    rows=[]
    scopes=[('All areas',scores),*((name,group) for name,group in scores.groupby('region'))]
    for scope,group in scopes:
        for method in weights:
            valid=group[['Equal',method]].dropna() if method!='Equal' else group[['Equal']].dropna()
            ref=valid['Equal'];candidate=valid[method];n=int(np.ceil(len(valid)*.1))
            overlap=len(set(ref.nlargest(n).index)&set(candidate.nlargest(n).index))
            rows.append({'scope':scope,'method':method,'lsoas':len(valid),'top_count':n,'top_overlap':overlap,'rank_correlation':spearmanr(ref,candidate).statistic})
    comp=pd.DataFrame(rows)
    comp.to_csv(OUTPUT/'ranking_comparison.csv',index=False)
    print('Complete fit',complete.sum(),'of',len(data),'by area',data.analysis_region.value_counts().to_dict())
    print(weights.mul(100).round(2).to_string())
    print(comp.round(4).to_string(index=False))



def run_factor_sensitivity():
    RAW = ['Depression_Prevalence', 'SMI_Prevalence', 'Antidepressant_Items_Per_Patient', 'dwp_dla_rate_pct', 'dwp_pip_rate_pct']
    NORM = NORMALIZED
    (ROOT / 'scripts/statistical_analysis/need_index/results/factor_sensitivity').mkdir(parents=True, exist_ok=True)
    weights, comparisons, loadings, scores = [], [], [], []
    for dwp_year in (2023, 2024, 2025):
        data = app._get_current_area_need_metrics('lincolnshire', dwp_year).set_index('LSOA_CODE')
        if not data.index.is_unique:
            raise ValueError('Duplicate LSOA codes')
        for samhi_year in (2020, 2021, 2022):
            samhi = f'samhi_index.{samhi_year}'
            baseline = apply_need_index(data, 1, 1, 1, 1, samhi, 1, 1)
            inputs = data[RAW + [samhi]].apply(pd.to_numeric, errors='coerce')
            complete = inputs.notna().all(axis=1)
            x = baseline.loc[complete, NORM].copy()
            x.columns = LABELS
            standardizer = StandardScaler().fit(x)
            z = standardizer.transform(x)
            model = FactorAnalysis(n_components=1, svd_method='lapack', max_iter=3000).fit(z)
            factor = model.transform(z).ravel()
            coefficients = np.linalg.lstsq(z, factor, rcond=None)[0]
            if coefficients.sum() < 0:
                coefficients *= -1
            coefficients /= standardizer.scale_
            coefficients /= coefficients.sum()
            if (coefficients < 0).any() or model.n_iter_ >= 3000:
                raise ValueError(f'Factor fit needs review: DWP {dwp_year}, SAMHI {samhi_year}')
            factor_score = apply_need_index(data, *coefficients[:4], samhi, *coefficients[4:])['Need_Index']
            equal = baseline['Need_Index']
            n = int(np.ceil(equal.notna().sum() * .1))
            equal_top = set(equal.nlargest(n).index)
            factor_top = set(factor_score.nlargest(n).index)
            comparisons.append({'dwp_year':dwp_year,'samhi_year':samhi_year,'lsoas':len(data),'complete_fit':int(complete.sum()),'rank_correlation':spearmanr(equal,factor_score,nan_policy='omit').statistic,'top_count':n,'top_overlap':len(equal_top & factor_top),'iterations':model.n_iter_})
            for label, weight, loading, unique in zip(LABELS, coefficients, model.components_[0], model.noise_variance_):
                weights.append({'dwp_year':dwp_year,'samhi_year':samhi_year,'component':label,'weight':weight})
                loadings.append({'dwp_year':dwp_year,'samhi_year':samhi_year,'component':label,'loading':loading,'unique_variance':unique})
            scores.append(pd.DataFrame({'lsoa21':data.index,'dwp_year':dwp_year,'samhi_year':samhi_year,'equal_score':equal.to_numpy(),'factor_score':factor_score.to_numpy()}))
    weight_frame = pd.DataFrame(weights)
    comparison_frame = pd.DataFrame(comparisons)
    weight_frame.to_csv((ROOT / 'scripts/statistical_analysis/need_index/results/factor_sensitivity')/'weights.csv', index=False)
    comparison_frame.to_csv((ROOT / 'scripts/statistical_analysis/need_index/results/factor_sensitivity')/'ranking_comparison.csv', index=False)
    pd.DataFrame(loadings).to_csv((ROOT / 'scripts/statistical_analysis/need_index/results/factor_sensitivity')/'factor_diagnostics.csv', index=False)
    pd.concat(scores, ignore_index=True).to_csv((ROOT / 'scripts/statistical_analysis/need_index/results/factor_sensitivity')/'lsoa_scores.csv', index=False)
    print(comparison_frame.round(4).to_string(index=False))
    print(weight_frame[weight_frame.samhi_year.eq(2022)].pivot(index='component', columns='dwp_year', values='weight').mul(100).round(2).to_string())



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', choices=['all', 'expanded', 'sensitivity'], default='all')
    choice = parser.parse_args().analysis
    if choice in ('all', 'expanded'):
        run_expanded_areas()
    if choice in ('all', 'sensitivity'):
        run_factor_sensitivity()


if __name__ == '__main__':
    main()
