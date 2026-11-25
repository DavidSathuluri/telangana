import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from config import SEEPC_MASTER, HEAT_METRICS, TABLES, N_DISTRICTS

def zscore(s):
    s = pd.to_numeric(s, errors='coerce')
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        raise ValueError('Cannot standardize constant/missing series.')
    return (s - s.mean()) / sd

def rescale_0_100(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) * 100

def find_col(df, names, label):
    lookup = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n.lower().strip() in lookup:
            return lookup[n.lower().strip()]
    raise KeyError(f'Missing {label}. Available: {list(df.columns)}')

print('\n' + '='*78)
print('03 — BUILD CASTE-SPECIFIC HVI')
print('='*78)

seepc = pd.read_csv(SEEPC_MASTER)
heat = pd.read_csv(HEAT_METRICS)

district = find_col(seepc, ['district','district_name'], 'district')
social = find_col(seepc, ['social_category','social_group'], 'social category')
heat_district = find_col(heat, ['district','district_name'], 'heat district')
heat_col = find_col(heat, ['mean_days_above_40c_per_year','mean_annual_days_above_40c','days_above_40c'], 'heat exposure')

cols = {
    'age65': find_col(seepc, ['age65'], 'age65'),
    'male_disability': find_col(seepc, ['disabled_male','male_disability'], 'male disability'),
    'female_disability': find_col(seepc, ['disabled_female','female_disability'], 'female disability'),
    'hut_dwelling': find_col(seepc, ['hut_dwelling'], 'hut dwelling'),
    'shell_asbestos': find_col(seepc, ['shell_asbestos'], 'shell/asbestos'),
    'agricultural_labour': find_col(seepc, ['agricultural_labour'], 'agricultural labour'),
    'construction_worker': find_col(seepc, ['construction_worker'], 'construction worker'),
    'money_lender': find_col(seepc, ['money_lender'], 'money lender'),
    'tap_within_house': find_col(seepc, ['tap_within_house'], 'tap within house'),
    'electricity': find_col(seepc, ['electricity'], 'electricity'),
    'wet_land': find_col(seepc, ['wet_land'], 'wet land'),
}

seepc['district'] = seepc[district].astype(str).str.strip()
seepc['group_raw'] = seepc[social].astype(str).str.strip().str.lower()
group_map = {'sc':'SC','st':'ST','bc_all':'BC','bc':'BC','oc':'OC'}
df = seepc[seepc['group_raw'].isin(group_map)].copy()
df['group'] = df['group_raw'].map(group_map)

if len(df) != N_DISTRICTS * 4:
    raise ValueError(f'Expected {N_DISTRICTS*4} group rows, found {len(df)}')

keep = ['district','group'] + list(cols.values())
df = df[keep].rename(columns={v:k for k,v in cols.items()})
heat['district'] = heat[heat_district].astype(str).str.strip()
heat_small = heat[['district',heat_col]].rename(columns={heat_col:'mean_days_above_40c_per_year'})
df = df.merge(heat_small, on='district', how='left', validate='many_to_one')

numeric = list(cols.keys()) + ['mean_days_above_40c_per_year']
for c in numeric:
    df[c] = pd.to_numeric(df[c], errors='coerce')
if df[numeric].isna().any().any():
    raise ValueError('Missing values found in caste-specific HVI inputs.')

df['z_heat'] = zscore(df['mean_days_above_40c_per_year'])
df['z_age65'] = zscore(df['age65'])
df['z_male_disability'] = zscore(df['male_disability'])
df['z_female_disability'] = zscore(df['female_disability'])
df['disability_subindex'] = (df['z_male_disability'] + df['z_female_disability']) / 2
for c in ['hut_dwelling','shell_asbestos','agricultural_labour','construction_worker','money_lender']:
    df[f'z_{c}'] = zscore(df[c])
for c in ['tap_within_house','electricity','wet_land']:
    df[f'z_{c}_deficit'] = -zscore(df[c])

df['domain_exposure'] = df['z_heat']
df['domain_sensitivity'] = df[['z_age65','disability_subindex']].mean(axis=1)
df['domain_material_occupational'] = df[['z_hut_dwelling','z_shell_asbestos','z_agricultural_labour','z_construction_worker','z_money_lender']].mean(axis=1)
df['domain_adaptive_capacity_deficit'] = df[['z_tap_within_house_deficit','z_electricity_deficit','z_wet_land_deficit']].mean(axis=1)
df['hvi_raw'] = df[['domain_exposure','domain_sensitivity','domain_material_occupational','domain_adaptive_capacity_deficit']].mean(axis=1)
df['hvi'] = rescale_0_100(df['hvi_raw'])

out = TABLES / 'caste_specific_hvi_reproduced.csv'
df.to_csv(out, index=False)

group_summary = df.groupby('group', observed=False).agg(n=('district','count'),mean_hvi=('hvi','mean'),median_hvi=('hvi','median'),min_hvi=('hvi','min'),max_hvi=('hvi','max')).reset_index()
summary_file = TABLES / 'caste_specific_hvi_group_summary.csv'
group_summary.to_csv(summary_file, index=False)

wide = df.pivot(index='district', columns='group', values='hvi')
gap_rows = []
for group in ['SC','ST','BC']:
    gap = wide[group] - wide['OC']
    test = wilcoxon(gap, alternative='two-sided', zero_method='wilcox')
    gap_rows.append({'group':group,'mean_gap_vs_oc':gap.mean(),'median_gap_vs_oc':gap.median(),'districts_group_above_oc':int((gap>0).sum()),'districts_group_below_oc':int((gap<0).sum()),'wilcoxon_statistic':test.statistic,'p_value':test.pvalue})

gaps = pd.DataFrame(gap_rows)
gaps['p_bonferroni'] = multipletests(gaps['p_value'], method='bonferroni')[1]
gap_file = TABLES / 'caste_specific_hvi_gaps_vs_oc.csv'
gaps.to_csv(gap_file, index=False)

most = df.sort_values(['district','hvi'], ascending=[True,False]).groupby('district',as_index=False).first()[['district','group','hvi']]
most_file = TABLES / 'caste_specific_most_vulnerable_group.csv'
most.to_csv(most_file, index=False)

print('\nGroup means:')
print(group_summary.to_string(index=False, float_format=lambda x:f'{x:.2f}'))
print('\nGaps relative to OC:')
print(gaps.to_string(index=False, float_format=lambda x:f'{x:.4f}'))
print('\nMost vulnerable group counts:')
print(most['group'].value_counts().to_string())
print('\n03_build_caste_specific_hvi.py completed successfully.')
