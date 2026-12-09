"""M08B/C: preliminary IMD vs existing ERA5-Land, without modifying input files.
IMD is interpolated station data at grid points; point match is primary, full
1-degree area average is a separate scale sensitivity, not identical support.
Rerun with --era5 PATH --tag corrected once revised climate file is ready.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import shape, Point, box
from shapely.ops import unary_union
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

ROOT=Path(__file__).resolve().parents[3]
AUD=ROOT/'manuscript_audit/07_external_validation'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--era5',type=Path,default=ROOT/'Data/processed_heat/era5_land_tmax_march_june_2001_2024.nc')
p.add_argument('--tag',default='existing',choices=['existing','corrected'])
args=p.parse_args()
for d in ['results','figures','reports']: (AUD/d).mkdir(parents=True,exist_ok=True)
prefix='M08BC_'+args.tag

def require(ok,msg):
    if not ok: raise ValueError(msg)
def csv(df,name): df.to_csv(AUD/'results'/f'{prefix}_{name}.csv',index=False)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def figsave(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(AUD/'figures'/f'{prefix}_{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

dates=pd.date_range('2001-01-01','2024-12-31')
dates=dates[dates.month.isin([3,4,5,6])]
require(len(dates)==2928,'Date count mismatch')
la=np.arange(7.5,38,1); lo=np.arange(67.5,98,1)
manifest=pd.read_csv(AUD/'results/M08A_IMD_download_manifest.csv').set_index('year')
require(manifest.index.is_unique and set(manifest.index)==set(range(2001,2025)),'IMD manifest incomplete')
imd=[]
for yr in range(2001,2025):
    f=ROOT/'Data/raw_heat/imd_tmax_1deg'/f'IMD_tmax_1deg_{yr}.grd'
    raw=f.read_bytes(); require(hashlib.sha256(raw).hexdigest()==manifest.loc[yr,'sha256'],f'IMD hash mismatch {yr}')
    dt=pd.date_range(f'{yr}-01-01',f'{yr}-12-31')
    require(len(raw)==len(dt)*31*31*4,f'IMD byte count {yr}')
    a=np.frombuffer(raw,dtype='<f4').reshape(len(dt),31,31).astype(float)
    a[np.isclose(a,99.9,atol=1e-4,rtol=0)]=np.nan
    imd.append(a[dt.month.isin([3,4,5,6])])
imd=np.concatenate(imd)
with xr.open_dataset(args.era5,engine='netcdf4') as ds:
    da=ds['tmax_c'].transpose('valid_time','latitude','longitude').sortby('latitude').sortby('longitude')
    require(str(da.attrs.get('units','')).lower() in ['c','degc','°c','celsius','degree_celsius','degrees_celsius','deg_c'],f'Unexpected units {da.attrs.get("units")}')
    require(pd.DatetimeIndex(da.valid_time.values).equals(dates),'ERA5 dates do not exactly match IMD seasonal dates')
    y=da.latitude.values.astype(float); x=da.longitude.values.astype(float); z=da.values.astype(float)
require(np.allclose(np.diff(y),.1,atol=1e-5) and np.allclose(np.diff(x),.1,atol=1e-5),'Unexpected ERA5 grid spacing')
require(not np.isinf(z).any() and np.nanmin(z)>-20 and np.nanmax(z)<65,'Unexpected ERA5 values')
complete=np.isfinite(z).all(axis=0)
boundary=ROOT/'Data/boundaries/seepc_33_units.geojson'
features=json.loads(boundary.read_text(encoding='utf-8-sig'))['features']
require(len(features)==33,'Boundary unit count mismatch')
region=unary_union([shape(f['geometry']) for f in features])
# Edges rounded only to remove floating precision artifacts; area weights via
# spherical rectangle area (constant radius cancels on normalization).
yedges=np.round(np.r_[y-.05,y[-1]+.05],6); xedges=np.round(np.r_[x-.05,x[-1]+.05],6)
rows=[]; pairs=[]
for i,lat in enumerate(la):
    for j,lon in enumerate(lo):
        cell=box(lon-.5,lat-.5,lon+.5,lat+.5)
        if not cell.intersects(region) and not (15.5<=lat<=19.5 and 77.5<=lon<=81.5): continue
        intersect=cell.intersection(region).area>0
        inside=region.covers(Point(lon,lat))
        obs=imd[:,i,j]; ok=np.isfinite(obs).all()
        r=dict(lat=lat,lon=lon,center_in_region=inside,footprint_intersects_region=intersect,imd_missing_days=int((~np.isfinite(obs)).sum()))
        iy=int(np.argmin(abs(y-lat))); ix=int(np.argmin(abs(x-lon)))
        matched=abs(y[iy]-lat)<1e-5 and abs(x[ix]-lon)<1e-5 and complete[iy,ix]
        r['era5_center_complete']=bool(matched)
        # Full cell support only; no renormalization over missing/clipped cells.
        dy=np.maximum(0,np.minimum(yedges[1:],lat+.5)-np.maximum(yedges[:-1],lat-.5))
        a0=np.maximum(yedges[:-1],lat-.5); a1=np.minimum(yedges[1:],lat+.5)
        sy=np.where(dy>0,np.sin(np.deg2rad(a1))-np.sin(np.deg2rad(a0)),0)
        dx=np.maximum(0,np.minimum(xedges[1:],lon+.5)-np.maximum(xedges[:-1],lon-.5))
        w=sy[:,None]*np.deg2rad(dx)[None,:]
        full=(np.sin(np.deg2rad(lat+.5))-np.sin(np.deg2rad(lat-.5)))*np.deg2rad(1)
        coverage=w[complete].sum()/full
        r['era5_valid_full_cell_fraction']=coverage
        r['point_included']=bool(inside and ok and matched)
        r['area_included']=bool(r['point_included'] and abs(coverage-1)<1e-6)
        rows.append(r)
        if r['point_included']:
            site=f'{lat:.1f}N_{lon:.1f}E'
            pairs.append(pd.DataFrame(dict(date=dates,site=site,lat=lat,lon=lon,method='point',imd_c=obs,era5_c=z[:,iy,ix])))
            if r['area_included']:
                keep=w>0
                require(complete[keep].all(),'Unexpected incomplete cell in area support')
                area=z[:,keep]@(w[keep]/w[keep].sum())
                pairs.append(pd.DataFrame(dict(date=dates,site=site,lat=lat,lon=lon,method='full_area',imd_c=obs,era5_c=area)))
coverage=pd.DataFrame(rows); csv(coverage,'01_support')
print('GRID SUPPORT / MISSINGNESS\n'+coverage.to_string(index=False),flush=True)
require(bool(pairs),'No matched grid points')
df=pd.concat(pairs,ignore_index=True); df['year']=df.date.dt.year; df['month']=df.date.dt.month; df['day']=df.date.dt.day
csv(df,'02_daily_pairs')

def stats(a,b):
    a=np.asarray(a);b=np.asarray(b); d=b-a
    return dict(n=len(a),bias_c=d.mean(),mae_c=abs(d).mean(),rmse_c=np.sqrt(np.mean(d*d)),pearson_r=pearsonr(a,b).statistic if np.std(a)>0 and np.std(b)>0 else np.nan,spearman_r=spearmanr(a,b).statistic if np.std(a)>0 and np.std(b)>0 else np.nan)
summary=[]; annual=[]; thresholds=[]; lags=[]
# compare area and point on identical sites as a separate subset
area_sites=set(df.loc[df.method=='full_area','site'])
work=pd.concat([df,df[(df.method=='point')&df.site.isin(area_sites)].assign(method='point_common_area_sites')],ignore_index=True)
for method,g in work.groupby('method'):
    for label,h in [('all',g),('2001_2007',g[g.year<2008]),('2008_2024',g[g.year>=2008])]:
        anomalies=h[['imd_c','era5_c']]-h.groupby(['site','month','day'])[['imd_c','era5_c']].transform('mean')
        summary.append(dict(method=method,period=label,site='ALL',sites=h.site.nunique(),**stats(h.imd_c,h.era5_c),anomaly_r=stats(anomalies.imd_c,anomalies.era5_c)['pearson_r']))
    for site,h in g.groupby('site'):
        summary.append(dict(method=method,period='all',site=site,sites=1,**stats(h.imd_c,h.era5_c)))
    for yr,h in g.groupby('year'):
        annual.append(dict(method=method,year=yr,imd_mean_c=h.imd_c.mean(),era5_mean_c=h.era5_c.mean(),**stats(h.imd_c,h.era5_c)))
    for threshold in [38,40,42]:
        a=g.imd_c>threshold;b=g.era5_c>threshold
        hit=int((a&b).sum());miss=int((a&~b).sum());false=int((~a&b).sum());tn=int((~a&~b).sum())
        thresholds.append(dict(method=method,threshold_c=threshold,hit=hit,miss=miss,false_alarm=false,true_negative=tn,imd_days_per_site_year=a.sum()/g.site.nunique()/24,era5_days_per_site_year=b.sum()/g.site.nunique()/24,hit_rate=hit/(hit+miss) if hit+miss else np.nan,false_alarm_ratio=false/(hit+false) if hit+false else np.nan,critical_success=hit/(hit+miss+false) if hit+miss+false else np.nan))
    for lag in [-1,0,1]:
        # Compare IMD date d to ERA5 d+lag; identical interior dates for all lags.
        gg=g.sort_values(['site','date']).copy()
        gg['era5_shift']=gg.groupby(['site','year']).era5_c.shift(-lag)
        gg=gg[~((gg.month==3)&(gg.day==1))&~((gg.month==6)&(gg.day==30))]
        lags.append(dict(method=method,era5_date_offset_days=lag,**stats(gg.imd_c,gg.era5_shift)))
su=pd.DataFrame(summary); an=pd.DataFrame(annual); th=pd.DataFrame(thresholds); lg=pd.DataFrame(lags)
for name,t in [('03_metrics',su),('04_annual',an),('05_thresholds',th),('06_date_offset_diagnostic',lg)]:csv(t,name)
for method,g in df.groupby('method'):
    fig,ax=plt.subplots(figsize=(6.5,6)); ax.hexbin(g.imd_c,g.era5_c,gridsize=45,mincnt=1); lo0=min(g.imd_c.min(),g.era5_c.min());hi0=max(g.imd_c.max(),g.era5_c.max()); ax.plot([lo0,hi0],[lo0,hi0],ls='--');ax.set(xlabel='IMD daily Tmax (°C)',ylabel='ERA5-Land daily Tmax (°C)',title=f'{method}: paired daily temperatures ({args.tag})');figsave(fig,f'01_scatter_{method}')
    h=an[an.method==method];fig,ax=plt.subplots(figsize=(9,4));ax.plot(h.year,h.imd_mean_c,label='IMD');ax.plot(h.year,h.era5_mean_c,label='ERA5-Land');ax.set(xlabel='Year',ylabel='March–June mean Tmax (°C)',title=f'{method}: annual seasonal means');ax.legend();figsave(fig,f'02_annual_{method}')
    fig,ax=plt.subplots(figsize=(8,4));h=th[th.method==method];k=np.arange(len(h));ax.bar(k-.2,h.imd_days_per_site_year,.4,label='IMD');ax.bar(k+.2,h.era5_days_per_site_year,.4,label='ERA5-Land');ax.set_xticks(k,[f'>{v}°C' for v in h.threshold_c]);ax.set(ylabel='Mean days per site per year',title=f'{method}: threshold exceedances');ax.legend();figsave(fig,f'03_thresholds_{method}')
report='\n'.join(['M08BC IMD BENCHMARK (corrected run; internal tag) — '+args.tag,'IMD hash checks: 24/24. Seasonal dates: 2928.', 'GRID SUPPORT',coverage.to_string(index=False),'POOLED METRICS',su[su.site=='ALL'].to_string(index=False),'THRESHOLD AGREEMENT',th.to_string(index=False),'DATE OFFSET DIAGNOSTIC (not date correction)',lg.to_string(index=False),'ERA5 SHA256: '+sha(args.era5),'Boundary SHA256: '+sha(boundary),'IMD 1-degree interpolated gridpoint values are not true areal means. Point match primary; full footprint mean sensitivity only. Point locations inside reporting geography only; full-area cells can extend outside it. No clipped or missing cells renormalized; no missing values imputed. Same-date primary, ±1 day diagnostic does not establish observation-day convention. Pooled metrics descriptive, spatial and temporal dependence not modeled. Period split reflects documented IMD station availability change, not proof of its effect. No district HVI validation or bias correction. Eastern climate coverage corrected; other limitations remain. Original files unchanged.','M08BC COMPLETE'])
(AUD/'reports'/f'{prefix}_REPORT.txt').write_text(report,encoding='utf-8');print(report,flush=True)
