"""Provisional exposure sensitivity using verified M05B structural domains.
Run from project root. For corrected daily data use --daily PATH --tag corrected.
No original files overwritten; scenarios are not bias corrections.
"""
from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--daily',type=Path,default=ROOT/'Data/processed_heat/district_daily_tmax_2001_2024.csv')
p.add_argument('--tag',choices=['existing','corrected'],default='existing')
a=p.parse_args()
AUD=ROOT/'manuscript_audit/06_climate_sensitivity'
for d in ('results','figures','reports'): (AUD/d).mkdir(parents=True,exist_ok=True)
P='M07A_'+a.tag
paths={'daily':a.daily,'scores':ROOT/'manuscript_audit/04_hvi_methodology/results/M05B_05_scores.csv','pop':ROOT/'Data/cleaned/population_composition_by_district.csv','pairs':ROOT/'manuscript_audit/07_external_validation/results/M08BC_existing_02_daily_pairs.csv'}
def req(v,msg):
    if not v: raise ValueError(msg)
def csv(t,name): t.to_csv(AUD/'results'/f'{P}_{name}.csv',index=False)
def save(fig,name):
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(AUD/'figures'/f'{P}_{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
d=pd.read_csv(paths['daily']); d.columns=d.columns.str.strip()
if 'district' not in d and d.columns[0].endswith('.pydistrict'):
    print('Recognized legacy district header; renamed in memory only.'); d=d.rename(columns={d.columns[0]:'district'})
req({'district','date','tmax_c'}.issubset(d.columns),'Unexpected daily schema')
d.district=d.district.str.strip(); d.date=pd.to_datetime(d.date,errors='raise'); d.tmax_c=pd.to_numeric(d.tmax_c,errors='raise')
expected=pd.date_range('2001-01-01','2024-12-31'); expected=expected[expected.month.isin([3,4,5,6])]
req(len(d)==33*2928 and d.district.nunique()==33 and not d.duplicated(['district','date']).any(),'Daily keys invalid')
req(all(pd.DatetimeIndex(g.date.sort_values()).equals(expected) for _,g in d.groupby('district')),'Seasonal dates invalid')
req(np.isfinite(d.tmax_c).all() and d.tmax_c.between(-20,65).all(),'Temperature range invalid')
s=pd.read_csv(paths['scores']); pop=pd.read_csv(paths['pop']); pop['district']=pop.district.str.strip(); pop['scst']=pop.sc_share+pop.st_share
req(len(pop)==33 and pop.district.is_unique and set(pop.district)==set(d.district),'Population keys invalid')
req(np.isfinite(pop.scst).all() and pop.scst.between(0,100).all(),'Population values invalid')
# Preserve original rounded exposure precision for all exceedance counts.
g=d.groupby('district').tmax_c
ex=pd.DataFrame({'days40':g.apply(lambda x:round((x>40).sum()/24,2)), 'days38':g.apply(lambda x:round((x>38).sum()/24,2)), 'days42':g.apply(lambda x:round((x>42).sum()/24,2)), 'days38_25':g.apply(lambda x:round((x>38.25).sum()/24,2)), 'mean_tmax':g.mean(), 'p95_tmax':g.quantile(.95)}).reset_index()
csv(ex,'01_exposure_metrics')
models={'A':'A_baseline','D':'D_no_both'}; scens=['days40','days38','days42','days38_25','mean_tmax','p95_tmax']; labels=['>40°C','>38°C','>42°C','>38.25°C','Mean Tmax','P95 Tmax']
rows=[]; gaps=[]; scores=[]
def z(v):
    req(v.std(ddof=0)>0,'Constant exposure'); return (v-v.mean())/v.std(ddof=0)
def calc(t,field):
    q=t.copy(); q['new_exposure']=z(q[field]); q['new_raw']=q[['new_exposure','sensitivity','material','adaptive_deficit']].mean(axis=1)
    v=q.new_raw; req(v.max()>v.min(),'Constant HVI'); q['new_score']=100*(v-v.min())/(v.max()-v.min()); return q
for m,model in models.items():
    b=s[(s.model==model)&(s.dataset=='district')].copy(); c=s[(s.model==model)&(s.dataset=='group')].copy()
    req(len(b)==33 and b.district.is_unique and len(c)==132 and not c.duplicated(['district','caste_group']).any(),'M05B keys invalid')
    req(set(b.district)==set(c.district)==set(d.district) and set(c.caste_group)=={'SC','ST','BC','OC'},'District/group alignment invalid')
    for t in (b,c): req(np.isfinite(t[['score','sensitivity','material','adaptive_deficit']].to_numpy()).all(),'Invalid M05 scores')
    b=b.merge(ex,on='district',validate='one_to_one').merge(pop[['district','scst']],on='district',validate='one_to_one'); c=c.merge(ex,on='district',validate='many_to_one')
    bb=calc(b,'days40'); cc=calc(c,'days40')
    if a.tag=='existing':
        for t in (bb,cc):
            err=(t.new_score-t.score).abs().max(); print(f'{m} baseline reproduction max difference: {err:.8g}')
            req(err<=.001,'Existing baseline differs: check exposure rounding or original inputs before interpreting')
    for field in scens:
        q=calc(b,field); r=calc(c,field)
        top=lambda x:set(x.sort_values(['new_score','district'],ascending=[False,True]).head(10).district)
        rho,pv=spearmanr(q.scst,q.new_score)
        rows.append(dict(model=m,scenario=field,exposure_rank_rho=spearmanr(q.days40,q[field]).statistic,district_rank_rho=spearmanr(bb.new_score,q.new_score).statistic,top10_overlap=len(top(bb)&top(q)),max_rank_shift=(bb.new_score.rank()-q.new_score.rank()).abs().max(),scst_rho=rho,p_nominal=pv,pooled_group_rank_rho=spearmanr(cc.new_score,r.new_score).statistic))
        w=r.pivot(index='district',columns='caste_group',values='new_score'); u=r.pivot(index='district',columns='caste_group',values='new_raw')
        for group in ['SC','ST','BC']:
            delta=w[group]-w.OC; gaps.append(dict(model=m,scenario=field,group=group,mean_gap=delta.mean(),raw_gap=(u[group]-u.OC).mean(),districts_above_oc=int((delta>0).sum())))
        for kind,t in [('district',q),('group',r)]: scores.append(t[['district','caste_group','new_exposure','new_raw','new_score']].assign(model=m,scenario=field,dataset=kind))
summary=pd.DataFrame(rows); gap=pd.DataFrame(gaps); csv(summary,'02_sensitivity');csv(gap,'03_group_gaps');csv(pd.concat(scores,ignore_index=True),'04_scores')
# Existing matched-site benchmark: rank agreement of long-run extreme frequencies.
pairs=pd.read_csv(paths['pairs']); pairs=pairs[pairs.method=='point'].copy(); pairs.date=pd.to_datetime(pairs.date)
req(len(pairs)==29280 and pairs.site.nunique()==10 and not pairs.duplicated(['site','date']).any(),'Unexpected existing benchmark keys')
req(all(pd.DatetimeIndex(t.date.sort_values()).equals(expected) for _,t in pairs.groupby('site')),'Benchmark dates invalid')
site=[]
for k,t in pairs.groupby('site'):
    delta=t.era5_c-t.imd_c; site.append(dict(site=k,bias_c=delta.mean(),mae_c=abs(delta).mean(),imd_days40=(t.imd_c>40).sum()/24,era5_days40=(t.era5_c>40).sum()/24,era5_days38_25=(t.era5_c>38.25).sum()/24))
site=pd.DataFrame(site);csv(site,'05_existing_benchmark_sites'); rank=pd.DataFrame([dict(comparison=col,rho=spearmanr(site.imd_days40,site[col]).statistic) for col in ['era5_days40','era5_days38_25']]);csv(rank,'06_existing_benchmark_rank')
x=np.arange(len(scens))
fig,ax=plt.subplots(figsize=(9,4.8))
for m in models:
    t=summary[summary.model==m].set_index('scenario').loc[scens]; ax.plot(x,t.district_rank_rho,'o-',label=f'Model {m}')
ax.set_xticks(x,labels);ax.set(ylabel='Spearman rank agreement with >40°C HVI',title=f'District HVI exposure sensitivity ({a.tag})');ax.legend();save(fig,'01_rank_stability')
fig,ax=plt.subplots(figsize=(9,4.8))
for m in models:
    t=summary[summary.model==m].set_index('scenario').loc[scens];ax.plot(x,t.scst_rho,'o-',label=f'Model {m}')
ax.axhline(0,lw=.7);ax.set_xticks(x,labels);ax.set(ylabel='Spearman correlation',title='SC/ST share and district HVI');ax.legend();save(fig,'02_scst_association')
for m in models:
    fig,ax=plt.subplots(figsize=(9,5))
    for group in ['SC','ST','BC']:
        t=gap[(gap.model==m)&(gap.group==group)].set_index('scenario').loc[scens];ax.plot(x,t.mean_gap,'o-',label=f'{group} − OC')
    ax.axhline(0,lw=.7);ax.set_xticks(x,labels);ax.set(ylabel='Relative HVI point difference',title=f'Model {m}: caste-specific gaps (separate 0–100 scales)');ax.legend();save(fig,f'03_group_gaps_{m}')
fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(site.imd_days40,site.era5_days40,label='Original ERA5 >40°C');ax.scatter(site.imd_days40,site.era5_days38_25,label='Scenario >38.25°C'); lim=max(site[['imd_days40','era5_days40','era5_days38_25']].max())+2;ax.plot([0,lim],[0,lim],ls='--');ax.set(xlabel='IMD days >40°C per year',ylabel='ERA5 days per year',title='Benchmark: ten matched sites');ax.legend();save(fig,'04_existing_site_benchmark')
notes='Benchmark uses the same ten matched sites with the corrected grid. The +1.75°C equivalent threshold is illustrative, not a calibration or validated correction. Pooled group exposure is common within district, so raw within-district gaps are invariant to climate scenarios; separately rescaled HVI gaps may change. HVI rank agreement, correlations and gaps descriptive; nominal p-values ignore spatial dependence. P95 is a temperature statistic, not local-percentile exceedance frequency. Corrected tag requires user-supplied corrected daily data and does not verify provenance of that data beyond hash and schema. Original files unchanged.'
report='\n\n'.join([f'M07A EXPOSURE SENSITIVITY (corrected run; internal tag) — {a.tag}', 'EXPOSURE SUMMARY',ex.drop(columns='district').describe().to_string(),'HVI SENSITIVITY',summary.to_string(index=False),'GROUP GAPS',gap.to_string(index=False),'EXISTING IMD SITE DIAGNOSTIC',site.to_string(index=False),rank.to_string(index=False),'SHA256', '\n'.join(f'{k}: {hashlib.sha256(v.read_bytes()).hexdigest()}' for k,v in paths.items()),notes,'M07A COMPLETE'])
(AUD/'reports'/f'{P}_REPORT.txt').write_text(report,encoding='utf-8');print(report)
