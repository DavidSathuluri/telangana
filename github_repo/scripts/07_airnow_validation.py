import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from config import AIRNOW_VALIDATION_YEARLY, TABLES

print('\n' + '='*78)
print('07 — AIRNOW-CREA VALIDATION')
print('='*78)

df = pd.read_csv(AIRNOW_VALIDATION_YEARLY)
required = ['year','airnow_pm25','crea_pm25']
missing = [c for c in required if c not in df.columns]
if missing:
    raise KeyError(f'Missing columns: {missing}. Available: {list(df.columns)}')

air = pd.to_numeric(df['airnow_pm25'],errors='coerce')
crea = pd.to_numeric(df['crea_pm25'],errors='coerce')
bias = air-crea
mae = np.mean(np.abs(bias))
rmse = np.sqrt(np.mean(bias**2))
pearson_r,pearson_p = pearsonr(air,crea)
spearman_rho,spearman_p = spearmanr(air,crea)
summary = pd.DataFrame([{'years_compared':len(df),'airnow_mean_pm25':air.mean(),'crea_point_mean_pm25':crea.mean(),'mean_bias_airnow_minus_crea':bias.mean(),'mae':mae,'rmse':rmse,'overall_percent_difference':(air.mean()-crea.mean())/crea.mean()*100,'pearson_r':pearson_r,'pearson_p':pearson_p,'spearman_rho':spearman_rho,'spearman_p':spearman_p}])
out = TABLES / 'airnow_crea_validation_recomputed.csv'
summary.to_csv(out,index=False)
print('\nYear-by-year:')
print(df.to_string(index=False,float_format=lambda x:f'{x:.2f}'))
print('\nRecomputed summary:')
print(summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\nSaved:',out)
print('\n07_airnow_validation.py completed successfully.')
