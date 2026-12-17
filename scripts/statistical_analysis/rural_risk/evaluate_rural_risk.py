"""Evaluate expanded-area rural risk weights."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import FactorAnalysis, PCA

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'scripts/flask'), str(ROOT/'scripts/statistical_analysis')]
import app

OUTPUT_ROOT = ROOT/'scripts/statistical_analysis'


from core.rural_risk_index import apply_rural_risk_index
from index_inputs import RURAL_RAW, RURAL_NORM, RURAL_LABELS, has_lsoac


def main():
    output = OUTPUT_ROOT / 'rural_risk' / "results"
    output.mkdir(parents=True, exist_ok=True)
    parts = []
    for scope in ['greater_lincolnshire', 'nottinghamshire', 'derbyshire']:
        parts.append(app._get_area_lsoa_metrics(scope))
    area = pd.concat(parts, ignore_index=True).set_index('LSOA_CODE')
    if not area.index.is_unique:
        raise ValueError('Area scopes overlap')
    name = 'rural_risk'
    data = app._attach_public_dwp_layer(area.reset_index(), 2025).set_index('LSOA_CODE')
    calculate = apply_rural_risk_index
    raw, norm, labels = RURAL_RAW, RURAL_NORM, RURAL_LABELS
    score_name = 'Rural_Risk_Index'
    domains = np.array([1/8,1/24,1/24,1/24,1/8,1/8,1/8,1/16,1/16,1/16,1/16,1/16,1/16])
    map_path = ROOT / 'datasets/expanded_index_comparison_scores.csv'
    map_data = pd.read_csv(map_path, dtype={'LSOA_CODE': str}).set_index('LSOA_CODE') if map_path.exists() else pd.DataFrame(index=area.index)
    if not map_data.index.is_unique or set(map_data.index) != set(area.index):
        raise ValueError('Existing dashboard comparison areas do not match')
    summaries = []
    baseline=calculate(data,*np.ones(len(labels)))
    complete=data[raw].apply(pd.to_numeric,errors='coerce').notna().all(axis=1)
    complete &= has_lsoac(data)
    x=baseline.loc[complete,norm].copy(); x.columns=labels
    all_inputs = baseline[norm].copy()
    all_inputs.columns = labels
    raw_availability = data[raw].apply(pd.to_numeric, errors='coerce').notna()
    for raw_column, label in zip(raw, [label for label in labels if label != 'LSOAC']):
        all_inputs.loc[~raw_availability[raw_column], label] = np.nan
    all_inputs.loc[~has_lsoac(data), 'LSOAC'] = np.nan
    missing = all_inputs.isna()
    map_data[f'{name}_missing_inputs'] = missing.apply(
        lambda row: ', '.join(row.index[row].tolist()), axis=1
    )
    estimated_inputs = all_inputs.fillna(x.median())
    sd=x.std(ddof=0)
    if (sd<=0).any():
        raise ValueError('Constant component')
    z=(x-x.mean())/sd
    pca=PCA(n_components=1).fit(z)
    factor=FactorAnalysis(n_components=1,svd_method='lapack',max_iter=3000).fit(z)
    if factor.n_iter_>=3000:
        raise ValueError(f'{name} factor fit did not converge')
    factor_coef=np.linalg.lstsq(z,factor.transform(z).ravel(),rcond=None)[0]/sd.to_numpy()
    pca_coef=pca.components_[0]/sd.to_numpy()
    critic=sd.to_numpy()*(1-x.corr().to_numpy()).sum(axis=0)
    methods={'equal':np.ones(len(labels)),'pca':pca_coef,'factor':factor_coef,'critic':critic,'domains':domains}
    weights=pd.DataFrame({method:coef/coef.sum() for method,coef in methods.items()},index=labels)
    weights.to_csv(output/'weights.csv',index_label='component')
    x.corr().to_csv(output/'correlations.csv',index_label='component')
    reference=baseline.loc[complete,score_name]
    n=int(np.ceil(len(reference)*.1))
    def top(series):
        return set((series.nlargest(n)).index)
    for method in methods:
        w=weights[method].to_numpy()
        if method in ['pca','factor']:
            score=x.to_numpy()@w
            candidate=pd.Series(score,index=x.index)
            map_data.loc[estimated_inputs.index,f'{name}_{method}'] = estimated_inputs.to_numpy() @ w
        else:
            candidate=calculate(data,*w).loc[complete,score_name]
        summaries.append({'index':name,'method':method,'all_lsoas':len(data),'complete_cases':len(x),'negative_coefficients':int((w<0).sum()),'rank_correlation_with_equal':spearmanr(reference,candidate).statistic,'top_count':n,'top_overlap_with_equal':len(top(reference)&top(candidate))})
    pd.DataFrame(summaries).to_csv(output/'ranking_comparison.csv',index=False)
    temporary = map_path.with_suffix('.tmp.csv')
    map_data.to_csv(temporary, index_label='LSOA_CODE')
    temporary.replace(map_path)
    print(pd.DataFrame(summaries).round(4).to_string(index=False))
    print(pd.read_csv(output/'weights.csv').round(4).to_string(index=False))


if __name__ == '__main__':
    main()
