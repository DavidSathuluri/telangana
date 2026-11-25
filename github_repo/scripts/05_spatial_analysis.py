import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.api as sm
from libpysal.weights import Queen
from esda.moran import Moran
from spreg import ML_Lag, ML_Error
from config import BOUNDARY_FILE, CASTE_COMPOSITION, TABLES, ROBUSTNESS

np.random.seed(42)
print('\n' + '='*78)
print('05 — SPATIAL ANALYSIS')
print('='*78)

gdf = gpd.read_file(BOUNDARY_FILE)
hvi = pd.read_csv(TABLES / 'caste_blind_hvi_reproduced.csv')
comp = pd.read_csv(CASTE_COMPOSITION)
for df in [gdf,hvi,comp]:
    df['district'] = df['district'].astype(str).str.strip()
share_cols = ['sc_share','st_share','bc_share','oc_share']
if comp[share_cols].max().max() <= 1.5:
    comp[share_cols] = comp[share_cols] * 100
comp['scst_share'] = comp['sc_share'] + comp['st_share']

gdf = gdf.merge(hvi[['district','hvi']], on='district', validate='one_to_one').merge(comp[['district','scst_share','oc_share']], on='district', validate='one_to_one')
w = Queen.from_dataframe(gdf, use_index=False)
w.transform = 'r'

moran_rows = []
for variable in ['hvi','scst_share','oc_share']:
    m = Moran(gdf[variable].values, w, permutations=9999)
    moran_rows.append({'variable':variable,'moran_i':m.I,'expected_i':m.EI,'p_sim':m.p_sim,'z_sim':m.z_sim})
moran_df = pd.DataFrame(moran_rows)
moran_df.to_csv(ROBUSTNESS / 'morans_i.csv', index=False)

y = gdf['hvi'].to_numpy(dtype=float)
X = (gdf['scst_share'].to_numpy(dtype=float)/100.0).reshape(-1,1)
ols = sm.OLS(y, sm.add_constant(X)).fit()
lag = ML_Lag(y.reshape(-1,1), X, w=w, name_y='HVI', name_x=['SCST_prop'])
err = ML_Error(y.reshape(-1,1), X, w=w, name_y='HVI', name_x=['SCST_prop'])

def zp(t):
    try: return float(t[1])
    except Exception: return np.nan

models = pd.DataFrame([
    {'model':'OLS','coef_per_10pp':float(ols.params[1])*0.10,'p_value':float(ols.pvalues[1]),'spatial_parameter':np.nan,'spatial_parameter_p':np.nan,'aic':float(ols.aic),'r2_or_pseudo_r2':float(ols.rsquared)},
    {'model':'Spatial lag','coef_per_10pp':float(lag.betas[1,0])*0.10,'p_value':zp(lag.z_stat[1]),'spatial_parameter':float(lag.rho),'spatial_parameter_p':zp(lag.z_stat[-1]),'aic':float(lag.aic),'r2_or_pseudo_r2':float(lag.pr2)},
    {'model':'Spatial error','coef_per_10pp':float(err.betas[1,0])*0.10,'p_value':zp(err.z_stat[1]),'spatial_parameter':float(err.lam),'spatial_parameter_p':zp(err.z_stat[-1]),'aic':float(err.aic),'r2_or_pseudo_r2':float(err.pr2)},
])
models.to_csv(ROBUSTNESS / 'spatial_regression_hvi_scst.csv', index=False)

print('\nMoran\'s I:')
print(moran_df.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
print('\nSpatial regression:')
print(models.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
print('\n05_spatial_analysis.py completed successfully.')
