"""Input definitions shared by the expanded-area analyses."""
from core.rural_risk_index import LSOAC_SUBGROUP_RISK_MAP, LSOAC_SUPERGROUP_RISK_MAP

SAMHI_COLUMN = "samhi_index.2022"
INPUTS = ["Depression_Prevalence", "SMI_Prevalence", "Antidepressant_Items_Per_Patient", SAMHI_COLUMN, "dwp_dla_rate_pct", "dwp_pip_rate_pct"]
NORMALIZED = ["Depression_Normalized", "SMI_Normalized", "Prescribing_Normalized", "SAMHI_Normalized", "DLA_Normalized", "PIP_Normalized"]
LABELS = ["Depression", "Serious mental illness", "Antidepressant prescribing", "Official SAMHI", "DLA", "PIP"]

ACCESS_RAW = ['MH002_Access_Pct', 'MH021_Access_Pct', 'MH_PCA_Access_Pct', 'Dep_PCA_Access_Pct', 'DEP004_Access_Pct', 'GP_PT_Time', 'GP_Car_Time', 'Hosp_PT_Time', 'Hosp_Car_Time', 'Rural_Access', 'Car_Access', 'Digital_Access']
ACCESS_NORM = ['MH002_Normalized', 'MH021_Normalized', 'MH_PCA_Normalized', 'Dep_PCA_Normalized', 'DEP004_Normalized', 'GP_PT_Normalized', 'GP_Car_Normalized', 'Hosp_PT_Normalized', 'Hosp_Car_Normalized', 'Rural_Access_Normalized', 'Car_Access_Normalized', 'Digital_Access_Normalized']
ACCESS_LABELS = ['MH002', 'MH021', 'Mental health PCA', 'Depression PCA', 'DEP004', 'GP public transport', 'GP car', 'Hospital public transport', 'Hospital car', 'Rural access', 'Car access', 'Digital access']

RURAL_RAW = ['Rural_Access', 'GP_PT_Time', 'GP_Car_Time', 'No_Cars_Pct', 'IMD_2025_Rank', 'Household_Vulnerability_Score', 'Fuel_Poverty_Pct', 'Properties_Not_On_Gas_Grid_Pct', 'Owner_Occupied_Pct', 'Overcrowded_HH_Pct', 'dwp_dla_rate_pct', 'dwp_pip_rate_pct']
RURAL_NORM = ['Rural_Isolation_Normalized', 'GP_PT_Travel_Time_Normalized', 'GP_Car_Travel_Time_Normalized', 'No_Car_Normalized', 'IMD_Deprivation_Normalized', 'LSOAC_Risk_Normalized', 'Household_Vulnerability_Normalized', 'Fuel_Poverty_Normalized', 'Off_Gas_Grid_Normalized', 'Housing_Tenure_Vulnerability_Normalized', 'Overcrowding_Normalized', 'DLA_Normalized', 'PIP_Normalized']
RURAL_LABELS = ['Rural isolation', 'GP public transport', 'GP car', 'No car', 'Deprivation', 'LSOAC', 'Household vulnerability', 'Fuel poverty', 'Off gas grid', 'Housing tenure', 'Overcrowding', 'DLA', 'PIP']

def has_lsoac(data):
    subgroup = data["Subgroup_Code"].astype(str).str.strip().map(LSOAC_SUBGROUP_RISK_MAP)
    supergroup = data["Supergroup_Code"].astype(str).str.strip().map(LSOAC_SUPERGROUP_RISK_MAP)
    return subgroup.notna() | supergroup.notna()

