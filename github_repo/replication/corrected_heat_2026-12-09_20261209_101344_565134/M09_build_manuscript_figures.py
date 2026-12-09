"""Build a provisional journal figure package from completed local audits.
Run from project root. Read-only for inputs; no downloads or fabricated values.
Final corrected climate runs require a refreshed, consistent audit package.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root', type=Path, default=Path.cwd())
p.add_argument('--dpi', type=int, default=600)
a=p.parse_args(); ROOT=a.root.resolve(); AUD=ROOT/'manuscript_audit'
OUT=ROOT/'manuscript_figures'/'02_corrected'
for folder in ['main','supplementary','internal_audit','source_data']:(OUT/folder).mkdir(parents=True,exist_ok=True)
P5=AUD/'04_hvi_methodology/results'; P6=AUD/'05_statistical_robustness/results'; P7=AUD/'06_climate_sensitivity/results'; P8=AUD/'07_external_validation/results'
paths={
'geometry':ROOT/'Data/boundaries/seepc_33_units.geojson','pop':ROOT/'Data/cleaned/population_composition_by_district.csv',
'scores':P5/'M05B_05_scores.csv','weights':P5/'M05B_06_weights.csv','models':P5/'M05B_03_sensitivity_summary.csv','reproduction':P5/'M05B_01_reproduction.csv','repro_detail':P5/'M05B_02_reproduction_detail.csv',
'assoc':P6/'M06_01_associations.csv','loo':P6/'M06_02_leave_one_out.csv','moran':P6/'M06_03_moran.csv','reg':P6/'M06_04_regression.csv','gaps':P6/'M06_05_group_gaps.csv','mechanisms':P6/'M06_06_mechanism_gaps.csv','hac':P6/'M06_07_spatial_HAC.csv','weighted':P6/'M06_08_population_weighted.csv',
'exposure':P7/'M07A_existing_01_exposure_metrics.csv','threshold_sens':P7/'M07A_existing_02_sensitivity.csv','sites':P7/'M07A_existing_05_existing_benchmark_sites.csv',
'imd_exp':P8/'M08D_IMD_02_exposure.csv','imd_sens':P8/'M08D_IMD_06_hvi_sensitivity.csv','pairs':P8/'M08BC_existing_02_daily_pairs.csv','imd_metrics':P8/'M08BC_existing_03_metrics.csv','imd_thresholds':P8/'M08BC_existing_05_thresholds.csv','ceew':P8/'M08E_03_rank_details.csv'}
missing=[str(v) for k,v in paths.items() if k!='ceew' and not v.is_file()]
if missing: raise SystemExit('Missing required audit inputs:\n'+'\n'.join(missing))
T={k:pd.read_csv(v) for k,v in paths.items() if k!='geometry' and v.is_file()}
# Verify these are the same score/geometry inputs used by the statistical audit.
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(v,msg):
    if not v:raise ValueError(msg)
# Filename may vary by script version; locate a report with the actual hash section.
reports=list((AUD/'05_statistical_robustness/reports').glob('M06*.txt'))
matching=[r for r in reports if f'scores: {sha(paths["scores"])}' in r.read_text(encoding='utf-8-sig',errors='replace') and f'geometry: {sha(paths["geometry"])}' in r.read_text(encoding='utf-8-sig',errors='replace')]
require(bool(matching),'M06 report hashes do not match the current scores and geography; rerun the audit, do not mix versions.')
paths['m06_report']=matching[0]
geo=gpd.GeoDataFrame.from_features(json.loads(paths['geometry'].read_text(encoding='utf-8-sig'))['features'],crs=4326)
geo['district']=geo.district.str.strip(); ids=sorted(geo.district)
require(len(ids)==33 and len(set(ids))==33 and geo.geometry.is_valid.all() and not geo.geometry.is_empty.any(),'Invalid district geometries')
for name in ['pop','exposure','imd_exp']:
    q=T[name]; require(len(q)==33 and q.district.is_unique and set(q.district)==set(ids),f'Invalid district keys in {name}')
T['pop']['scst']=T['pop'].sc_share+T['pop'].st_share
models={'A':'A_baseline','D':'D_no_both'}; groups=['SC','ST','BC']; colors={'SC':'#0072B2','ST':'#D55E00','BC':'#009E73','OC':'#666666','A':'#777777','D':'#0072B2'}
S={}; W={}; raw={}
for m,key in models.items():
    s=T['scores'].query('model == @key and dataset == "district"'); g=T['scores'].query('model == @key and dataset == "group"')
    require(len(s)==33 and s.district.is_unique and set(s.district)==set(ids),f'Invalid {m} district scores')
    require(len(g)==132 and not g.duplicated(['district','caste_group']).any() and set(g.district)==set(ids) and set(g.caste_group)==set(groups+['OC']),f'Invalid {m} group scores')
    S[m]=s.set_index('district').loc[ids,'score']; W[m]=g.pivot(index='district',columns='caste_group',values='score').loc[ids,groups+['OC']]; raw[m]=g.pivot(index='district',columns='caste_group',values='raw').loc[ids,groups+['OC']]
    require(np.isfinite(S[m]).all() and np.isfinite(W[m]).all().all() and S[m].between(0,100).all() and W[m].apply(lambda x:x.between(0,100)).all().all(),'Invalid HVI values')
    pp=T['pop'].set_index('district').loc[ids,'scst']; r=T['assoc'].query('model == @m and predictor == "SCST_share"').iloc[0]
    require(np.isclose(spearmanr(pp,S[m]).statistic,r.rho,atol=1e-8),'Stale M06 association')
    for gname in groups:
        q=T['gaps'].query('model == @m and group == @gname').iloc[0]; require(np.isclose((W[m][gname]-W[m].OC).mean(),q.mean_gap,atol=1e-8),'Stale M06 gaps')
    q=T['threshold_sens'].query('model == @m and scenario == "days40"').iloc[0];require(np.isclose(q.scst_rho,r.rho,atol=1e-8),'M07 baseline does not match M06')
# Audit source tables copied verbatim, alongside derived figure-specific data.
manifest=[]
for k,v in paths.items():
    if not v.exists():continue
    shutil.copy2(v,OUT/'source_data'/v.name)
    manifest.append({'input':k,'original_path':str(v.relative_to(ROOT)),'sha256':sha(v),'copy':v.name})
pd.DataFrame(manifest).to_csv(OUT/'INPUT_MANIFEST.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white','axes.unicode_minus':True})
CAT=[]
def panel(ax,letter,title):ax.set_title(f'{letter}  {title}',loc='left',fontweight='bold',pad=8)
def save(fig,folder,num,slug,title,message,caption,sources):
    name=f'{num}_{slug}'; fig.suptitle(f'{num.replace("Figure_","Figure ").replace("Figure_S","Figure S")} | {title}',x=.02,ha='left',fontsize=12,fontweight='bold')
    # Publication captions are separate; provisional status on every export.
    fig.text(.02,.012,'COVERAGE CORRECTED • Review before submission • Model D proposed, not finalized',fontsize=7,color='#555555')
    fig.tight_layout(rect=[0,.04,1,.92],pad=1.1)
    for ext in ['png','pdf']:fig.savefig(OUT/folder/f'{name}.{ext}',dpi=a.dpi,bbox_inches='tight',pad_inches=.10)
    plt.close(fig); CAT.append(dict(figure=num,folder=folder,file=name,title=title,message=message,caption=caption,sources='; '.join(sources)))
    print('Saved',folder,name,flush=True)
def data(name,q):q.to_csv(OUT/'source_data'/f'{name}.csv',index=False)
def err(ax,y,v,lo,hi,**kw):
    v=np.asarray(v);lo=np.asarray(lo);hi=np.asarray(hi);require(np.isfinite(np.r_[v,lo,hi]).all() and (lo<=v+1e-9).all() and (hi>=v-1e-9).all(),'Invalid plotted confidence interval')
    ax.errorbar(v,y,xerr=[np.maximum(v-lo,0),np.maximum(hi-v,0)],fmt='o',capsize=2.5,ms=4,lw=1.2,**kw)
def zero(ax):ax.axvline(0,color='#555555',lw=.8,ls='--',zorder=0);ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True)
def map_panel(ax,df,col,cmap,label,vmin=None,vmax=None):
    gg=df.to_crs(32644); vmin=gg[col].min() if vmin is None else vmin; vmax=gg[col].max() if vmax is None else vmax
    gg.plot(column=col,ax=ax,cmap=cmap,vmin=vmin,vmax=vmax,edgecolor='#444444',linewidth=.30)
    gg[gg.district=='GHMC'].boundary.plot(ax=ax,color='#171717',linewidth=1.2)
    ax.set_axis_off(); sm=plt.cm.ScalarMappable(norm=Normalize(vmin,vmax),cmap=cmap);cb=plt.colorbar(sm,ax=ax,orientation='horizontal',fraction=.047,pad=.025,shrink=.86);cb.set_label(label,fontsize=8);cb.ax.tick_params(labelsize=7)
    ax.set_aspect('equal')
# F1: geographical context and primary spatial result.
q=geo.merge(T['exposure'][['district','days40']],on='district',validate='one_to_one').merge(T['pop'][['district','scst']],on='district',validate='one_to_one').merge(S['D'].rename('D').reset_index(),on='district',validate='one_to_one').merge(S['A'].rename('A').reset_index(),on='district',validate='one_to_one')
fig,axs=plt.subplots(1,3,figsize=(10,4.2))
for ax,letter,title,col,cmap,label,lo,hi in zip(axs,'abc',['Heat exposure','SC/ST population share','District HVI (Model D)'],['days40','scst','D'],['YlOrRd','PuBu','YlGnBu'],['Days >40°C per year','Population share (%)','Relative HVI (0–100)'],[0,0,0],[None,None,100]):
    map_panel(ax,q,col,cmap,label,lo,hi);panel(ax,letter,title)
# Projected scale bar in first map; 50 km in UTM metres.
ax=axs[0];x0,x1=ax.get_xlim();y0,y1=ax.get_ylim();x=x0+.08*(x1-x0);y=y0+.035*(y1-y0);ax.plot([x,x+50000],[y,y],color='black',lw=1.8);ax.text(x+25000,y+.02*(y1-y0),'50 km',ha='center',fontsize=7)
ax.annotate('N',xy=(.90,.92),xytext=(.90,.78),xycoords='axes fraction',ha='center',arrowprops={'arrowstyle':'-|>','lw':.8},fontsize=8)
data('Figure_1_map_values',pd.DataFrame(q.drop(columns='geometry')))
save(fig,'main','Figure_1','geography','Geography of heat and social vulnerability','Separate climatic exposure, caste composition and the caste-blind composite; do not imply causal overlap.','33 SEEEPC reporting units, GHMC outlined. (a) Mean annual number of March–June days when district-mean daily Tmax exceeds 40°C, 2001–2024. (b) Combined SC/ST population share. (c) Proposed conservative Model D (district total indicators; caste share not an input), min–max rescaled to 0–100. All maps use the same reporting geometry; not individual risk. North arrow indicates projected grid north.',['geometry','exposure','pop','scores'])
# F2: association with spatial dependence explicit.
fig,axs=plt.subplots(1,2,figsize=(10,4.4),gridspec_kw={'width_ratios':[1,1.15]});ax=axs[0];pp=T['pop'].set_index('district').loc[ids,'scst'];ax.scatter(pp,S['D'],s=25,c=colors['D'],edgecolors='white',linewidths=.4)
xx=np.linspace(pp.min(),pp.max(),100);ax.plot(xx,np.polyval(np.polyfit(pp,S['D'],1),xx),ls='--',lw=1,color='#555555');r=T['assoc'].query('model == "D" and predictor == "SCST_share"').iloc[0];ax.text(.03,.97,f'Spearman ρ = {r.rho:.3f}\nn = 33',transform=ax.transAxes,va='top');ax.set(xlabel='SC + ST share (%)',ylabel='District HVI (0–100)',ylim=(-4,108));panel(ax,'a','District association (Model D)')
ax=axs[1];methods=['OLS','OLS_HC3','spatial_lag','spatial_error']; labs=['OLS','OLS (HC3)','Spatial lag','Spatial error'];rr=T['reg']
for m,off in [('A',-.12),('D',.12)]:
    t=rr[rr.model==m].set_index('method').loc[methods];err(ax,np.arange(4)+off,t.coef_per_10pp,t.lo95,t.hi95,color=colors[m],label=f'Model {m}')
ax.set_yticks(range(4),labs);ax.invert_yaxis();zero(ax);ax.set_xlabel('HVI coefficient per +10 pp SC/ST share');ax.legend(frameon=False,loc='lower right');panel(ax,'b','Accounting for spatial dependence')
save(fig,'main','Figure_2','caste_concentration','Caste concentration and district vulnerability','Compare descriptive association and spatial models; interpret updated coefficients.','(a) District scores and descriptive linear fit. (b) Regression slopes and model-based 95% intervals for A and D. Queen adjacency, row-standardized; spatial lag coefficient is not a total marginal effect. No causal inference. Each HVI independently scaled.',['scores','pop','assoc','reg'])
# F3: signed observed structural gaps and approximate spatial uncertainty.
mechs=['agricultural_labour','shell_asbestos','hut_dwelling','construction_worker','electricity','tap_within_house']; ml=['Agricultural labour','Shell/asbestos housing','Hut dwelling','Construction work','Electricity deficit','In-house tap deficit']
fig,ax=plt.subplots(figsize=(8,4.8));h=T['hac'].query('target == "H3_gap" and bandwidth_km == 125')
for i,g in enumerate(groups):
    t=h[h.group_or_predictor==g].set_index('model').loc[mechs];err(ax,np.arange(len(mechs))+(i-1)*.23,t.estimate,t.lo_approx,t.hi_approx,color=colors[g],label=f'{g} − OC')
ax.set_yticks(range(len(mechs)),ml);ax.invert_yaxis();zero(ax);ax.set_xlabel('Mean signed within-district difference (percentage points)');ax.legend(ncol=3,frameon=False,loc='lower right');panel(ax,'a','Structural conditions associated with heat vulnerability')
save(fig,'main','Figure_3','structural_gaps','Caste-differentiated structural conditions','Occupation and housing show pronounced gaps; tap access is an important exception.','33 paired reporting units, unweighted mean of caste-group minus OC reported percentages, reversed for protective indicators. Positive = hypothesized disadvantage; denominators differ by indicator (e.g., workforce versus households). Approximate 95% Gaussian spatial-HAC intervals, bandwidth 125 km, small-sample sensitivity only. Moneylender and wet-land indicators excluded here because denominators unresolved. No measured mediation or health effects.',['mechanisms','hac'])
# F4: paired districts and model comparison.
fig,axs=plt.subplots(1,2,figsize=(10,4.6),gridspec_kw={'width_ratios':[1.1,1]});ax=axs[0];rng=np.random.default_rng(20261208); offsets=rng.uniform(-.09,.09,33)
for i,g in enumerate(groups):
    v=W['D'][g]-W['D'].OC;ax.scatter(v,i+offsets,s=17,alpha=.6,color=colors[g]);ax.plot([v.mean()],[i],'D',ms=6,color='black')
ax.set_yticks(range(3),[f'{g} − OC ({int(((W["D"][g]-W["D"].OC)>0).sum())}/33 positive)' for g in groups]);ax.invert_yaxis();zero(ax);ax.set_xlabel('Paired HVI point difference');panel(ax,'a','District gaps (Model D)')
ax=axs[1];h=T['hac'].query('target == "H4_gap" and bandwidth_km == 125')
for m,off in [('A',-.13),('D',.13)]:
    t=h[h.model==m].set_index('group_or_predictor').loc[groups];err(ax,np.arange(3)+off,t.estimate,t.lo_approx,t.hi_approx,color=colors[m],label=f'Model {m}')
ax.set_yticks(range(3),[g+' − OC' for g in groups]);ax.invert_yaxis();zero(ax);ax.set_xlabel('Mean HVI gap (relative points)');ax.legend(frameon=False,loc='lower right');panel(ax,'b','Sensitivity to index specification')
qgap=pd.concat([(W[m][groups].subtract(W[m].OC,axis=0)).assign(model=m).reset_index() for m in models]);data('Figure_4_paired_gaps',qgap)
save(fig,'main','Figure_4','paired_caste_gaps','Within-district caste vulnerability gaps','SC and ST gaps persist; BC estimates depend on the specification.','(a) Individual district-level paired differences for D; diamonds are equal-district means. Parentheses give positive districts out of 33. (b) Equal-district mean gaps and approximate 95% spatial-HAC intervals (125 km). All groups in a district share the same modeled exposure; it cancels in raw paired differences. A and D scores independently scaled; not measured personal exposure or health risk.',['scores','gaps','hac'])
# F5: show external climate uncertainty alongside internal robustness.
fig,axs=plt.subplots(1,3,figsize=(11,4.3),gridspec_kw={'width_ratios':[1,1.15,1.1]});ax=axs[0];t=T['imd_exp'];ax.scatter(t.days40,t.imd_days40,s=22,color=colors['D'],alpha=.8);lo=min(t.days40.min(),t.imd_days40.min())-1;hi=max(t.days40.max(),t.imd_days40.max())+1;ax.plot([lo,hi],[lo,hi],'--',lw=.8,color='#666666');ax.set(xlabel='ERA5 days >40°C/year',ylabel='Coarse IMD days >40°C/year',xlim=(lo,hi),ylim=(lo,hi));ax.set_aspect('equal',adjustable='box');ax.text(.04,.96,f'ρ = {spearmanr(t.days40,t.imd_days40).statistic:.3f}',transform=ax.transAxes,va='top');panel(ax,'a','Exposure disagreement')
ax=axs[1];sc=['days38','days42','days38_25','mean_tmax','p95_tmax'];sl=['>38°C','>42°C','>38.25°C','Mean','P95'];im=['imd_days40','imd_mean_tmax','imd_p95_tmax'];il=['IMD >40°C','IMD mean','IMD P95'];y=np.arange(8)
for m,off in [('A',-.11),('D',.11)]:
    t=T['threshold_sens'].query('model == @m').set_index('scenario').loc[sc];u=T['imd_sens'].query('model == @m').set_index('imd_metric').loc[im];ax.scatter(np.r_[t.district_rank_rho,u.hvi_rank_rho_vs_original],y+off,s=23,color=colors[m],label=f'Model {m}')
ax.axhline(4.5,color='#999999',lw=.6);ax.set_yticks(y,sl+il);ax.invert_yaxis();ax.set_xlim(0,1.035);ax.set_xlabel('Rank ρ vs original HVI');ax.legend(frameon=False,loc='lower left');panel(ax,'b','Composite rank stability')
ax=axs[2];x=np.arange(3)
for m,off in [('A',-.09),('D',.09)]:
    t=T['imd_sens'].query('model == @m').set_index('imd_metric').loc[im];
    for j,(v,w) in enumerate(zip(t.scst_rho_era5,t.scst_rho_imd)):ax.plot([v,w],[j+off,j+off],color=colors[m],lw=1.1)
    ax.scatter(t.scst_rho_era5,x+off,marker='o',facecolors='none',edgecolors=colors[m],s=30);ax.scatter(t.scst_rho_imd,x+off,marker='o',color=colors[m],s=22)
ax.set_yticks(x,['>40°C','Mean Tmax','P95 Tmax']);ax.invert_yaxis();ax.set_xlim(0,.65);ax.set_xlabel('SC/ST share–HVI Spearman ρ');ax.legend(handles=[Line2D([0],[0],marker='o',color='#555555',mfc='white',ls='',label='ERA5-Land'),Line2D([0],[0],marker='o',color='#555555',ls='',label='IMD')],loc='lower right',frameon=False);panel(ax,'c','Climate-source sensitivity')
save(fig,'main','Figure_5','climate_source_sensitivity','Climate-source and exposure sensitivity','Compare internal exposure sensitivity with alternative IMD climate source.','(a) District-level annual exceedance frequencies, coarse IMD footprint approximation versus ERA5-Land. (b) District rank correlations against the original >40°C ERA5 HVI; above separator: ERA5 metrics, below: IMD alternatives. (c) SC/ST share association using matched climate metrics; open symbols ERA5 and filled symbols IMD, colors identify A/D as in (b). The 38.25°C scenario is illustrative, not bias correction. IMD interpolated grid points are not true area means. No spatial inference in this figure.',['imd_exp','imd_sens','threshold_sens'])
# S1: index specification and rank sensitivity.
fig,axs=plt.subplots(1,2,figsize=(10,5));ax=axs[0];wt=T['weights'];ind=['mean_days_above_40c_per_year','age65','disabled_male','disabled_female','hut_dwelling','shell_asbestos','agricultural_labour','construction_worker','money_lender','tap_within_house','electricity','wet_land'];lab=['Heat >40°C','Age 65+','Male disability','Female disability','Hut','Shell/asbestos','Agricultural labour','Construction','Moneylender*','In-house tap','Electricity','Wet land*'];yy=np.arange(len(ind))
for m,off in [('A',-.16),('D',.16)]:
    t=wt[wt.model==models[m]].set_index('indicator').loc[ind];ax.barh(yy+off,100*t.weight,height=.29,color=colors[m],label=f'Model {m}')
ax.set_yticks(yy,lab);ax.invert_yaxis();ax.set_xlabel('Effective indicator weight (%)');ax.legend(frameon=False);panel(ax,'a','Effective weights')
ax=axs[1];t=T['models'];labels=['A Original','B No moneylender','C No wet land','D Neither','E Demographic weights','F Min–max','G Equal indicators'];require(len(t)==7,'Unexpected sensitivity models');ax.scatter(t.district_rank_rho,np.arange(7)-.10,label='District',s=25);ax.scatter(t.pooled_group_rank_rho,np.arange(7)+.10,label='Pooled group',s=25,marker='s');ax.set_yticks(range(7),labels);ax.invert_yaxis();ax.set_xlim(0,1.03);ax.set_xlabel('Spearman rank ρ vs Model A');ax.legend(frameon=False,loc='lower left');panel(ax,'b','Index construction sensitivity')
save(fig,'supplementary','Figure_S1','index_design','Index design and construction robustness','Weights are explicit; rankings remain relatively stable under alternative construction.','Equal domain weighting for A/D; effective component weights shown, with disability as one composite. Asterisks denote unresolved denominators. Alternative models A–G compared with original score ranks. Distinct group and district normalizations.',['weights','models'])
# S2: temperature benchmarking.
fig,axs=plt.subplots(1,3,figsize=(11,4.2));ax=axs[0];t=T['pairs'].query('method == "point"');require(len(t)==29280 and t.site.nunique()==10,'Unexpected benchmark support');hex=ax.hexbin(t.imd_c,t.era5_c,gridsize=38,mincnt=1,bins='log',cmap='viridis');lo=min(t.imd_c.min(),t.era5_c.min());hi=max(t.imd_c.max(),t.era5_c.max());ax.plot([lo,hi],[lo,hi],'--',color='black',lw=.7);ax.set(xlabel='IMD daily Tmax (°C)',ylabel='ERA5 daily Tmax (°C)',xlim=(lo,hi),ylim=(lo,hi));fig.colorbar(hex,ax=ax,label='Paired observations');panel(ax,'a','Matched daily temperatures')
ax=axs[1];t=T['sites'].sort_values('bias_c');ax.barh(range(len(t)),t.bias_c,color='#0072B2');ax.set_yticks(range(len(t)),t.site.str.replace('_',', ',regex=False),fontsize=7);ax.invert_yaxis();ax.set_xlabel('ERA5 − IMD mean bias (°C)');panel(ax,'b','Site-dependent bias')
ax=axs[2];t=T['imd_thresholds'].query('method == "point"').sort_values('threshold_c');x=np.arange(len(t));ax.bar(x-.18,t.imd_days_per_site_year,.36,label='IMD',color='#D55E00');ax.bar(x+.18,t.era5_days_per_site_year,.36,label='ERA5',color='#0072B2');ax.set_xticks(x,[f'>{v:g}°C' for v in t.threshold_c]);ax.set_ylabel('Days per site per year');ax.legend(frameon=False);panel(ax,'c','Absolute threshold discrepancy')
save(fig,'supplementary','Figure_S2','imd_benchmark','Independent temperature benchmarking','Compare daily agreement, site-dependent bias and threshold counts.','Ten matched IMD grid points, 29,280 paired daily temperatures (March–June 2001–2024). No bias correction. Spatially varying discrepancies and unresolved daily reporting convention limit interpretation. Benchmark is not ground truth or district-level validation.',['pairs','sites','imd_thresholds','imd_metrics'])
# S3: spatial diagnostics and leave-one-out.
fig,axs=plt.subplots(1,2,figsize=(10,4.5));ax=axs[0];vars=['HVI','OLS_residual','spatial_lag_innovation','spatial_error_innovation'];labs=['HVI','OLS residual','Spatial lag innovation','Spatial error innovation'];
for m,off in [('A',-.12),('D',.12)]:
    t=T['moran'].query('model == @m').set_index('variable').loc[vars];ax.scatter(t.moran_i,np.arange(4)+off,color=colors[m],label=f'Model {m}',s=26)
ax.set_yticks(range(4),labs);ax.invert_yaxis();zero(ax);ax.set_xlabel("Moran's I");ax.legend(frameon=False);panel(ax,'a','Spatial structure')
ax=axs[1]
for m,off in [('A',-.08),('D',.08)]:
    t=T['loo'].query('model == @m and predictor == "SCST_share"');require(len(t)==33,'Missing leave-one-out results');ax.scatter(t.rho,np.full(33,0 if m=='A' else 1)+rng.uniform(-.10,.10,33),color=colors[m],alpha=.65,s=17);rr=T['assoc'].query('model == @m and predictor == "SCST_share"').rho.iloc[0];ax.scatter(rr,0 if m=='A' else 1,marker='D',color='black',s=38)
ax.set_yticks([0,1],['Model A','Model D']);ax.set_ylim(-.35,1.35);ax.invert_yaxis();ax.set_xlabel('Spearman ρ after omitting one unit');panel(ax,'b','Influence of individual districts')
save(fig,'supplementary','Figure_S3','spatial_diagnostics','Spatial diagnostics and district influence','Spatial regression reduces residual clustering; association direction is not driven by one unit.','Moran statistics use row-standardized Queen weights. Leave-one-out holds scores fixed, removes one unit from association calculation, and does not refit index or spatial regression. Diamond shows full-sample estimate.',['moran','loo','assoc'])
# S4: weighting and HAC bandwidth sensitivity.
fig,axs=plt.subplots(1,2,figsize=(10,5));ax=axs[0];t=T['weighted'];labs=[]
for m in ['A','D']:
    for g in groups:labs.append(f'{m}: {g} − OC')
t=t.set_index(['model','group']).loc[[(m,g) for m in ['A','D'] for g in groups]].reset_index(); cols=['equal_district_gap','common_total_population_weighted_gap','different_geography_weighted_gap'];
for i,(c,l) in enumerate(zip(cols,['Equal district','Common population','Group-specific population'])):ax.scatter(t[c],np.arange(6)+(i-1)*.21,s=25,label=l,marker=['o','s','^'][i])
ax.set_yticks(range(6),labs);ax.invert_yaxis();zero(ax);ax.set_xlabel('Mean HVI point gap');ax.legend(frameon=False,loc='lower right',fontsize=7);panel(ax,'a','Population weighting')
ax=axs[1];t=T['hac'].query('target == "H4_gap" and model == "D"');
for i,bw in enumerate([75,125,175]):
    u=t[t.bandwidth_km==bw].set_index('group_or_predictor').loc[groups];err(ax,np.arange(3)+(i-1)*.22,u.estimate,u.lo_approx,u.hi_approx,label=f'{bw} km',color=['#777777','#0072B2','#D55E00'][i])
ax.set_yticks(range(3),[g+' − OC' for g in groups]);ax.invert_yaxis();zero(ax);ax.set_xlabel('Mean HVI gap (Model D)');ax.legend(frameon=False);panel(ax,'b','Spatial-HAC bandwidth')
save(fig,'supplementary','Figure_S4','gap_robustness','Weighting and spatial uncertainty','SC/ST gaps survive the tested weighting and covariance choices.','Common weights apply total population to paired district gaps; group-specific population averages compare different geographic distributions. Not individual risk. Approximate spatial-HAC 95% intervals at three bandwidths; n=33, no exact or survey-design inference.',['weighted','hac'])
# S5: extended structural proxies (including exclusions).
fig,ax=plt.subplots(figsize=(8,5.5));me=mechs+['money_lender','wet_land'];labels=ml+['Moneylender*','Wet-land deficit*'];h=T['hac'].query('target == "H3_gap" and bandwidth_km == 125')
for i,g in enumerate(groups):
    t=h[h.group_or_predictor==g].set_index('model').loc[me];err(ax,np.arange(len(me))+(i-1)*.22,t.estimate,t.lo_approx,t.hi_approx,color=colors[g],label=f'{g} − OC')
ax.set_yticks(range(len(me)),labels);ax.invert_yaxis();zero(ax);ax.axhline(5.5,color='#777777',lw=.8);ax.set_xlabel('Mean signed within-district difference (percentage points)');ax.legend(frameon=False,ncol=3,loc='lower right');panel(ax,'a','All original structural indicators')
save(fig,'supplementary','Figure_S5','extended_mechanisms','Extended structural indicator contrasts','Disclose the excluded indicators and the water-access exception.','Same definition as Figure 3, plus moneylender and wet-land indicators (asterisk: denominator uncertainty; do not interpret as all-household prevalence). Approximate spatial-HAC intervals, 125 km.',['mechanisms','hac'])
# S6: independent reproduction with an explicit numerical tolerance.
fig,axs=plt.subplots(1,2,figsize=(9,4.1));d=T['repro_detail'];
for ax,ds,col,letter,label in [(axs[0],'cb','hvi_score','a','District HVI'),(axs[1],'cs','caste_hvi_score','b','Pooled caste-specific HVI')]:
    t=d[d.dataset==ds];require(len(t)==(33 if ds=='cb' else 132),'Reproduction row mismatch');ax.scatter(t[col],t.score,s=19,alpha=.65,color=colors['D']);ax.plot([0,100],[0,100],ls='--',lw=.8,color='#444444');ax.set(xlabel='Corrected reference Model A HVI',ylabel='Independently reproduced HVI',xlim=(-3,103),ylim=(-3,103));ax.set_aspect('equal');ax.text(.03,.97,f'n = {len(t)}\nMax |difference| = {abs(t.difference).max():.3g}\nTolerance = 0.001',transform=ax.transAxes,va='top',fontsize=8);panel(ax,letter,label)
save(fig,'supplementary','Figure_S6','reproduction','Independent numerical reproduction','Compare independently calculated corrected Model A scores.','M05 cross-check against a separate NumPy implementation of corrected Model A; original-vintage reproduction preserved in prior audit. District and pooled caste-specific indices evaluated separately; numerical reproducibility is not predictive validity.',['reproduction','repro_detail'])
# S7: alternate model geography with shared scale (separate normalizations disclosed).
fig,axs=plt.subplots(1,2,figsize=(7,4.7));map_panel(axs[0],q,'A','YlGnBu','Relative HVI (0–100)',0,100);panel(axs[0],'a','Extended Model A');map_panel(axs[1],q,'D','YlGnBu','Relative HVI (0–100)',0,100);panel(axs[1],'b','Conservative Model D')
save(fig,'supplementary','Figure_S7','alternative_hvi_maps','Alternative index geography','Compare geographical pattern rather than absolute risk.','Identical SEEEPC geography, each HVI independently standardized and rescaled. GHMC outlined. Model D omits two indicators with denominator uncertainty.',['geometry','scores'])
# S8: show where the paired caste gaps occur, not just their statewide means.
gapmap=geo.merge((W['D'][groups].subtract(W['D'].OC,axis=0)).reset_index(),on='district',validate='one_to_one')
lim=float(np.abs(gapmap[groups].to_numpy()).max());require(lim>0,'No variation in paired gaps')
fig,axs=plt.subplots(1,3,figsize=(10,4.3))
for ax,g,letter in zip(axs,groups,'abc'):
    map_panel(ax,gapmap,g,'RdBu_r','Paired HVI difference',-lim,lim);panel(ax,letter,f'{g} − OC (Model D)')
data('Figure_S8_gap_map_values',pd.DataFrame(gapmap.drop(columns='geometry')))
save(fig,'supplementary','Figure_S8','caste_gap_maps','Geography of paired caste vulnerability gaps','Show variation in paired caste-specific gaps across reporting units.','Within-district differences between pooled caste-specific Model D scores, shared symmetric color scale centered on zero. Positive values indicate higher modeled vulnerability than OC. GHMC outlined. Climate exposure cancels in the raw paired gap; not observed differences in personal exposure.',['geometry','scores'])
# Internal audit: non-comparable external index; preserve negative finding.
if 'ceew' in T:
    fig,axs=plt.subplots(1,2,figsize=(8,4));
    for ax,m,letter in zip(axs,['A','D'],'ab'):
        t=T['ceew'].query('model == @m and subset == "conservative"');n=len(t);require(n==27,'Unexpected CEEW subset');ax.scatter(t.ceew_rank_subset,t.hvi_rank_subset,s=22,color=colors[m]);ax.plot([1,n],[1,n],ls='--',color='#555555',lw=.8);ax.set(xlabel='CEEW rank',ylabel='Our HVI rank');ax.invert_xaxis();ax.invert_yaxis();ax.text(.03,.96,f'ρ = {spearmanr(t.ceew_rank_subset,t.hvi_rank_subset).statistic:.3f}',transform=ax.transAxes,va='top');panel(ax,letter,f'Model {m}')
    save(fig,'internal_audit','Figure_I1','ceew_comparison','Exploratory CEEW comparison','Report rank agreement; constructs and boundaries differ.','Conservative name-matched subset n=27; no exact geometry crosswalk. CEEW heat risk differs from caste-blind HVI in indicators, weights and periods. One source table page pending visual verification. Internal audit, not predictive validation; disclose if discussed.',['ceew'])
# Clear caption guide and reproducibility manifest.
cat=pd.DataFrame(CAT);cat.to_csv(OUT/'FIGURE_REGISTER.csv',index=False)
lines=['# Manuscript figure guide — COVERAGE CORRECTED','', 'Eastern ERA5-Land coverage corrected. Model D is the proposed conservative focus; Model A shown where appropriate. Final figure numbering and specification require author approval. Review regenerated results and visual exports before submission.','', 'Main figures tell the substantive story; supplementary figures document uncertainty and reproducibility. Internal CEEW comparison is retained transparently, not presented as a comparable validation.','']
for r in CAT:
    lines += [f'## {r["figure"]} — {r["title"]}',f'**Placement:** {r["folder"]}',f'**What it demonstrates:** {r["message"]}',f'**Draft caption:** {r["caption"]}',f'**Files:** `{r["folder"]}/{r["file"]}.png` and `.pdf`',f'**Source inputs:** {r["sources"]}','']
(OUT/'FIGURE_CAPTIONS.md').write_text('\n\n'.join(lines),encoding='utf-8')
(OUT/'README.txt').write_text('COVERAGE-CORRECTED FIGURE PACKAGE\nRead FIGURE_CAPTIONS.md for purpose, captions and limitations. PNG exports at requested DPI, PDF vector except any raster artist. Input copies and hashes in source_data and INPUT_MANIFEST.csv. No source files modified. Generated from a consistent corrected audit; review before submission.\n',encoding='utf-8')
print(f'\nCOMPLETE: {len(CAT)} figures, {len(CAT)*2} PNG/PDF exports.\nFolder: {OUT}\nReview figures visually before manuscript submission.',flush=True)
