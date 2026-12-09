"""Coarse IMD climate-source sensitivity, not fine-scale district validation.
Piecewise-constant 1-degree gridpoint estimates assigned to footprints solely for sensitivity.
Preserve all existing data. Run from manuscript_audit/07_external_validation/scripts.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
AUD=ROOT/'manuscript_audit/07_external_validation'
for name in ['results','figures','reports']: (AUD/name).mkdir(parents=True,exist_ok=True)
P='M08D_IMD'
paths={'manifest':AUD/'results/M08A_IMD_download_manifest.csv','geometry':ROOT/'Data/boundaries/seepc_33_units.geojson','scores':ROOT/'manuscript_audit/04_hvi_methodology/results/M05B_05_scores.csv','pop':ROOT/'Data/cleaned/population_composition_by_district.csv','era5_exposure':ROOT/'manuscript_audit/06_climate_sensitivity/results/M07A_existing_01_exposure_metrics.csv'}
def req(ok,msg):
    if not ok: raise ValueError(msg)
def csv(df,name): df.to_csv(AUD/'results'/f'{P}_{name}.csv',index=False)
def save(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(AUD/'figures'/f'{P}_{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def rho(x,y): return float(spearmanr(x,y).statistic)
def z(x):
    req(np.isfinite(x).all() and x.std(ddof=0)>0,'Invalid or constant climate measure')
    return (x-x.mean())/x.std(ddof=0)
manifest=pd.read_csv(paths['manifest']).set_index('year')
req(manifest.index.is_unique and set(manifest.index)==set(range(2001,2025)),'IMD manifest incomplete')
blocks=[]; dates=[]
for yr in range(2001,2025):
    f=ROOT/'Data/raw_heat/imd_tmax_1deg'/f'IMD_tmax_1deg_{yr}.grd'
    raw=f.read_bytes(); req(hashlib.sha256(raw).hexdigest()==manifest.loc[yr,'sha256'],f'Hash mismatch {yr}')
    dt=pd.date_range(f'{yr}-01-01',f'{yr}-12-31'); req(len(raw)==len(dt)*31*31*4,f'Wrong byte length {yr}')
    x=np.frombuffer(raw,dtype='<f4').reshape(len(dt),31,31).astype(float); x[np.isclose(x,99.9,atol=1e-4,rtol=0)]=np.nan
    keep=dt.month.isin([3,4,5,6]); blocks.append(x[keep]); dates.extend(dt[keep])
arr=np.concatenate(blocks).reshape(2928,961); dates=pd.DatetimeIndex(dates)
req(len(dates)==2928 and dates.is_unique,'Seasonal dates invalid')
geo=gpd.GeoDataFrame.from_features(json.loads(paths['geometry'].read_text(encoding='utf-8-sig'))['features'],crs=4326)
geo['district']=geo.district.str.strip(); geo=geo.sort_values('district').reset_index(drop=True)
req(len(geo)==33 and geo.district.is_unique and geo.geometry.is_valid.all(),'Geometry keys or validity failed')
lat=np.arange(7.5,38,1); lon=np.arange(67.5,98,1)
grid=gpd.GeoDataFrame([(i*31+j,y,x,box(x-.5,y-.5,x+.5,y+.5)) for i,y in enumerate(lat) for j,x in enumerate(lon)],columns=['cell','lat','lon','geometry'],crs=4326)
# Use equal-area projection, and retain every intersecting footprint, including centers outside Telangana.
region=geo.geometry.union_all() if hasattr(geo.geometry,'union_all') else geo.unary_union
grid=grid[grid.intersects(region)].to_crs(6933); pg=geo.to_crs(6933)
weights=[]; coverage=[]; metrics=[]; daily=[]
for _,r in pg.iterrows():
    ar=grid.geometry.intersection(r.geometry).area.to_numpy(); keep=ar>0; cells=grid.loc[keep,'cell'].to_numpy(int); a=ar[keep]
    req(len(cells)>0,f'No cells: {r.district}')
    full=a.sum()/r.geometry.area; valid=np.isfinite(arr[:,cells]).all(axis=0); valid_fraction=a[valid].sum()/r.geometry.area
    coverage.append(dict(district=r.district,intersecting_cells=len(cells),complete_cells=int(valid.sum()),geometric_coverage=full,complete_coverage=valid_fraction))
    # No missing cells silently dropped. Boundary projection error tolerance 0.1%.
    if abs(full-1)>.001 or not valid.all(): continue
    w=a/a.sum(); x=arr[:,cells]; req(np.isfinite(x).all() and x.min()>-20 and x.max()<65,f'Implausible IMD values {r.district}')
    t=x@w
    metrics.append(dict(district=r.district,imd_days40=round((t>40).sum()/24,2),imd_mean_tmax=t.mean(),imd_p95_tmax=np.quantile(t,.95),imd_cellfirst_days40=((x>40).sum(axis=0)/24)@w))
    daily.append(pd.DataFrame({'district':r.district,'date':dates,'tmax_c':t}))
    for c,ww in zip(cells,w): weights.append(dict(district=r.district,cell=c,lat=lat[c//31],lon=lon[c%31],weight=ww))
cov=pd.DataFrame(coverage); csv(cov,'01_coverage'); print('COVERAGE\n'+cov.to_string(index=False),flush=True)
req(len(metrics)==33,'At least one district has incomplete coverage; see coverage CSV. No imputation performed.')
ex=pd.DataFrame(metrics).merge(pd.read_csv(paths['era5_exposure']),on='district',validate='one_to_one'); req(len(ex)==33,'Climate metric alignment failed'); csv(ex,'02_exposure'); csv(pd.DataFrame(weights),'03_weights'); csv(pd.concat(daily),'04_daily')
s=pd.read_csv(paths['scores']); pop=pd.read_csv(paths['pop']); pop['scst']=pop.sc_share+pop.st_share
req(len(pop)==33 and pop.district.is_unique and set(pop.district)==set(ex.district),'Population alignment failed')
scenarios={'imd_days40':'days40','imd_mean_tmax':'mean_tmax','imd_p95_tmax':'p95_tmax','imd_cellfirst_days40':'days40'}
climate=pd.DataFrame([dict(imd_metric=i,era5_reference=e,rank_rho=rho(ex[i],ex[e]),imd_mean=ex[i].mean(),era5_mean=ex[e].mean()) for i,e in scenarios.items()]);csv(climate,'05_climate_rank')
def calc(t,field):
    out=t.copy(); out['new_exposure']=z(out[field]);out['new_raw']=out[['new_exposure','sensitivity','material','adaptive_deficit']].mean(axis=1);v=out.new_raw
    req(v.max()>v.min(),'Constant HVI');out['new_score']=100*(v-v.min())/(v.max()-v.min());return out
rows=[]; gaps=[]; allscores=[]
for m,model in {'A':'A_baseline','D':'D_no_both'}.items():
    b=s[(s.model==model)&(s.dataset=='district')].merge(ex,on='district',validate='one_to_one').merge(pop[['district','scst']],on='district',validate='one_to_one'); c=s[(s.model==model)&(s.dataset=='group')].merge(ex,on='district',validate='many_to_one')
    req(len(b)==33 and len(c)==132 and not c.duplicated(['district','caste_group']).any() and set(c.caste_group)=={'SC','ST','BC','OC'},'M05B score keys invalid')
    for t in [b,c]:
        req(np.isfinite(t[['score','sensitivity','material','adaptive_deficit']]).all().all(),'Invalid structural domains')
        req((calc(t,'days40').new_score-t.score).abs().max()<=.001,'ERA5 baseline reproduction failed')
    for i,e in scenarios.items():
        bb=calc(b,e); cc=calc(c,e); q=calc(b,i);r=calc(c,i)
        top=lambda t:set(t.sort_values(['new_score','district'],ascending=[False,True]).head(10).district)
        rows.append(dict(model=m,imd_metric=i,era5_reference=e,climate_rank_rho=rho(b[i],b[e]),hvi_rank_rho_vs_same_metric=rho(q.new_score,bb.new_score),hvi_rank_rho_vs_original=rho(q.new_score,b.score),top10_vs_same_metric=len(top(bb)&top(q)),scst_rho_imd=rho(q.scst,q.new_score),scst_rho_era5=rho(bb.scst,bb.new_score),pooled_group_rank_rho=rho(r.new_score,cc.new_score)))
        for kind,t in [('district',q),('group',r)]: allscores.append(t[['district','caste_group','new_exposure','new_raw','new_score']].assign(model=m,scenario=i,dataset=kind))
        w=r.pivot(index='district',columns='caste_group',values='new_score');u=r.pivot(index='district',columns='caste_group',values='new_raw')
        for g in ['SC','ST','BC']:
            d=w[g]-w.OC; gaps.append(dict(model=m,scenario=i,group=g,mean_gap=d.mean(),raw_gap=(u[g]-u.OC).mean(),districts_above_oc=int((d>0).sum())))
summary=pd.DataFrame(rows);gap=pd.DataFrame(gaps);csv(summary,'06_hvi_sensitivity');csv(gap,'07_group_gaps');csv(pd.concat(allscores),'08_scores')
fig,ax=plt.subplots(figsize=(6,5));ax.scatter(ex.days40,ex.imd_days40);lo=min(ex.days40.min(),ex.imd_days40.min());hi=max(ex.days40.max(),ex.imd_days40.max());ax.plot([lo,hi],[lo,hi],'--');ax.set(xlabel='ERA5-Land days >40°C per year',ylabel='Coarse IMD days >40°C per year',title='District exposure: climate-source sensitivity');save(fig,'01_exposure_comparison')
labels=['Days >40°C','Mean Tmax','P95 Tmax','Cell-first >40°C'];x=np.arange(4)
for col,title,name in [('hvi_rank_rho_vs_same_metric','HVI rank agreement with ERA5-Land','02_hvi_rank'),('scst_rho_imd','SC/ST share and IMD-based HVI','03_scst')]:
    fig,ax=plt.subplots(figsize=(9,5))
    for m in ['A','D']:
        t=summary[summary.model==m].set_index('imd_metric').loc[list(scenarios)];ax.plot(x,t[col],'o-',label=f'Model {m}')
        if col=='scst_rho_imd': ax.plot(x,t.scst_rho_era5,'--',label=f'ERA5 Model {m}')
    ax.set_xticks(x,labels);ax.set(ylabel='Spearman correlation',title=title);ax.legend();save(fig,name)
notes='IMD gridpoint values assigned to nominal 1-degree footprints as a piecewise-constant coarse approximation; not true areal observations, not independent district-scale validation. Cell-first threshold compared with original district-first ERA5, intentionally combines source and aggregation differences. All other comparisons use district-first aggregation. All caste groups share district exposure; raw paired gaps cancel exposure by construction. No bias correction or spatial inference. Eastern-coverage-corrected ERA5 data. Each HVI is separately standardized/rescaled. No original files changed.'
report='\n\n'.join(['M08D COARSE IMD CLIMATE-SOURCE SENSITIVITY','CLIMATE RANKS',climate.to_string(index=False),'HVI SENSITIVITY',summary.to_string(index=False),'GROUP GAPS',gap.to_string(index=False),'INPUT SHA256','\n'.join(f'{k}: {hashlib.sha256(v.read_bytes()).hexdigest()}' for k,v in paths.items()),notes,'M08D COMPLETE'])
(AUD/'reports'/f'{P}_REPORT.txt').write_text(report,encoding='utf-8'); print(report)
