import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.api as sm
from scipy.stats import spearmanr, pearsonr
from libpysal.weights import Queen
from esda.moran import Moran
from spreg import ML_Lag, ML_Error
from config import PM25_DISTRICT, JOINT_EXPOSURE, CASTE_COMPOSITION, BOUNDARY_FILE, TABLES, ROBUSTNESS

np.random.seed(42)
print('\n' + '='*78)
print('06 — SUPPLEMENTARY PM2.5 AND JOINT EXPOSURE')
print('='*78)

pm = pd.read_csv(PM25_DISTRICT)
joint = pd.read_csv(JOINT_EXPOSURE)
comp = pd.read_csv(CASTE_COMPOSITION)
gdf = gpd.read_file(BOUNDARY_FILE)
for df in [pm,joint,comp,gdf]:
    df['district'] = df['district'].astype(str).str.strip()
share_cols = ['sc_share','st_share','bc_share','oc_share']
if comp[share_cols].max().max() <= 1.5:
    comp[share_cols] = comp[share_cols] * 100
comp['scst_share'] = comp['sc_share'] + comp['st_share']

pm_col = 'mean_pm25_ug_m3' if 'mean_pm25_ug_m3' in pm.columns else 'mean_pm25'
joint_col = 'joint_exposure_score' if 'joint_exposure_score' in joint.columns else 'joint_score'
analysis = joint.merge(comp[['district','scst_share','oc_share']], on='district', how='left')
if pm_col not in analysis.columns:
    analysis = analysis.merge(pm[['district',pm_col]], on='district', how='left', validate='one_to_one')

rho,rho_p = spearmanr(analysis['scst_share'],analysis[joint_col])
r,r_p = pearsonr(analysis['scst_share'],analysis[joint_col])
assoc = pd.DataFrame([{'spearman_rho':rho,'spearman_p':rho_p,'pearson_r':r,'pearson_p':r_p,'n_districts':len(analysis)}])
assoc.to_csv(ROBUSTNESS / 'joint_exposure_caste_association.csv', index=False)

summary = pd.DataFrame([{'pm25_mean_across_districts':pd.to_numeric(pm[pm_col],errors='coerce').mean(),'pm25_min_district':pd.to_numeric(pm[pm_col],errors='coerce').min(),'pm25_max_district':pd.to_numeric(pm[pm_col],errors='coerce').max(),'joint_min':pd.to_numeric(analysis[joint_col],errors='coerce').min(),'joint_max':pd.to_numeric(analysis[joint_col],errors='coerce').max()}])
summary.to_csv(TABLES / 'pm25_joint_summary.csv', index=False)

g = gdf.merge(analysis[['district',joint_col,'scst_share']], on='district', validate='one_to_one')
w = Queen.from_dataframe(g, use_index=False)
w.transform = 'r'
m_joint = Moran(g[joint_col].values,w,permutations=9999)
m_scst = Moran(g['scst_share'].values,w,permutations=9999)
y = g[joint_col].to_numpy(dtype=float)
X = (g['scst_share'].to_numpy(dtype=float)/100.0).reshape(-1,1)
ols = sm.OLS(y, sm.add_constant(X)).fit()
lag = ML_Lag(y.reshape(-1,1),X,w=w,name_y='joint_exposure',name_x=['SCST_prop'])
err = ML_Error(y.reshape(-1,1),X,w=w,name_y='joint_exposure',name_x=['SCST_prop'])

def zp(t):
    try: return float(t[1])
    except Exception: return np.nan

spatial = pd.DataFrame([
    {'model':'OLS','coef_per_10pp':float(ols.params[1])*0.10,'p_value':float(ols.pvalues[1]),'spatial_parameter':np.nan,'spatial_parameter_p':np.nan,'aic':float(ols.aic),'moran_i_joint':m_joint.I,'moran_p_joint':m_joint.p_sim,'moran_i_scst':m_scst.I,'moran_p_scst':m_scst.p_sim},
    {'model':'Spatial lag','coef_per_10pp':float(lag.betas[1,0])*0.10,'p_value':zp(lag.z_stat[1]),'spatial_parameter':float(lag.rho),'spatial_parameter_p':zp(lag.z_stat[-1]),'aic':float(lag.aic),'moran_i_joint':m_joint.I,'moran_p_joint':m_joint.p_sim,'moran_i_scst':m_scst.I,'moran_p_scst':m_scst.p_sim},
    {'model':'Spatial error','coef_per_10pp':float(err.betas[1,0])*0.10,'p_value':zp(err.z_stat[1]),'spatial_parameter':float(err.lam),'spatial_parameter_p':zp(err.z_stat[-1]),'aic':float(err.aic),'moran_i_joint':m_joint.I,'moran_p_joint':m_joint.p_sim,'moran_i_scst':m_scst.I,'moran_p_scst':m_scst.p_sim},
])
spatial.to_csv(ROBUSTNESS / 'joint_exposure_spatial_results.csv', index=False)

print('\nCaste association:')
print(assoc.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\nSpatial results:')
print(spatial.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\nTop 10 joint-exposure districts:')
print(analysis[['district',joint_col,'scst_share']].sort_values(joint_col,ascending=False).head(10).to_string(index=False,float_format=lambda x:f'{x:.2f}'))
print('\n06_pm25_joint_exposure.py completed successfully.')
