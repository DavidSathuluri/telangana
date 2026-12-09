"""Complete manuscript figures with direct geographical heat–caste analyses.
Run from project root after M09_build_manuscript_figures.py. Existing inputs unchanged.
"""
from pathlib import Path
import argparse, hashlib, shutil, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.sparse.csgraph import connected_components
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from libpysal.weights import W as PyW
from spreg import ML_Lag, ML_Error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--dpi',type=int,default=600)
a=p.parse_args(); root=a.root.resolve(); aud=root/'manuscript_audit'; out=root/'manuscript_figures/02_corrected'
paths={'population':root/'Data/cleaned/population_composition_by_district.csv','counts':aud/'03_seepc_data/results/M04C_population_count_checks.csv','era5':aud/'06_climate_sensitivity/results/M07A_existing_01_exposure_metrics.csv','imd':aud/'07_external_validation/results/M08D_IMD_02_exposure.csv','adjacency':aud/'05_statistical_robustness/results/M06_00_queen_adjacency.csv','m06_report':aud/'05_statistical_robustness/reports/M06_INTEGRATED_STATISTICAL_AUDIT.txt','geometry':root/'Data/boundaries/seepc_33_units.geojson'}
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
for f in [*paths.values(),out/'FIGURE_REGISTER.csv',out/'FIGURE_CAPTIONS.md',out/'INPUT_MANIFEST.csv']:
    require(f.is_file(),f'Missing {f}. Run original M09 and complete earlier audits first.')
report=paths['m06_report'].read_text(encoding='utf-8-sig')
for k,v in [('pop','population'),('counts','counts'),('geometry','geometry')]:
    require(f'{k}: {sha(paths[v])}' in report,f'{k} differs from verified M06 input')
# Verify consistency with the existing figure package before appending to it.
manifest=pd.read_csv(out/'INPUT_MANIFEST.csv')
for k,v in [('pop','population'),('exposure','era5'),('imd_exp','imd'),('geometry','geometry')]:
    require((manifest.loc[manifest.input==k,'sha256']==sha(paths[v])).any(),f'{k} differs from original figure package. Regenerate M09 first.')
base=pd.read_csv(paths['population']); ids=sorted(base.district.str.strip()); n=len(ids)
require(n==33 and len(set(ids))==33,'Expected 33 reporting units')
def read(k,cols):
    t=pd.read_csv(paths[k]);t.district=t.district.str.strip()
    require(len(t)==n and t.district.is_unique and set(t.district)==set(ids),f'{k} district mismatch')
    q=t.set_index('district').loc[ids,cols].astype(float)
    require(np.isfinite(q).all().all(),f'{k} nonfinite values');return q
columns=['sc_share','st_share','bc_share','oc_share']; groups=['SC','ST','BC','OC','SC+ST']; colors={'SC':'#0072B2','ST':'#D55E00','BC':'#009E73','OC':'#666666','SC+ST':'#6A51A3'}
s=read('population',columns);c=read('counts',['population_count',*columns]);
require((c>0).all().all() and (c==np.floor(c)).all().all(),'Invalid population counts')
require((c[columns].sum(axis=1)==c.population_count).all() and c.population_count.sum()==35550759,'Verified count identity failed')
require(s.ge(0).all().all() and s.le(100).all().all() and (s.sum(axis=1)-100).abs().max()<=.3+1e-9,'Invalid population shares')
require((s-100*c[columns].div(c.population_count,axis=0)).abs().max().max()<=.16,'Counts and published shares disagree beyond rounding tolerance')
s.columns=groups[:4];c=c.rename(columns=dict(zip(columns,groups[:4])));s['SC+ST']=s.SC+s.ST;c['SC+ST']=c.SC+c.ST
s['log_SCST_rest']=np.log(s['SC+ST']/(s.BC+s.OC))
metrics=['days40','days38','days42','days38_25','mean_tmax','p95_tmax']; imetrics=['imd_days40','imd_mean_tmax','imd_p95_tmax']; e=read('era5',metrics);im=read('imd',imetrics+metrics)
require(np.allclose(e,im[metrics],rtol=0,atol=1e-8),'ERA5/IMD audit versions disagree'); e=e.join(im[imetrics]);
require(e[['days40','days38','days42','days38_25','imd_days40']].ge(0).all().all() and e[['days40','days38','days42','days38_25','imd_days40']].le(122).all().all(),'Invalid annual exceedance frequency')
A=pd.read_csv(paths['adjacency'],index_col=0);require(set(A.index)==set(A.columns)==set(ids),'Adjacency labels mismatch'); A=A.loc[ids,ids].to_numpy(float)
require(np.isin(A,[0,1]).all() and np.array_equal(A,A.T) and not np.diag(A).any() and (A.sum(axis=1)>0).all() and connected_components(A)[0]==1 and A.sum()/2==78,'Unexpected Queen graph')
require(set(np.array(ids)[A[ids.index('GHMC')]>0])=={'Medchal Malkajgiri','Rangareddy','Sangareddy'},'GHMC adjacency mismatch')
W=A/A.sum(axis=1,keepdims=True); rng=np.random.default_rng(20261209); perms=np.array([rng.permutation(n) for _ in range(9999)])
def moran(v):
    z=np.asarray(v,float);z=z-z.mean();den=z@z
    if den<=1e-15:return np.nan,np.nan
    I=z@W@z/den; zz=z[perms]; null=np.einsum('bi,ij,bj->b',zz,W,zz,optimize=True)/den;expected=-1/(n-1)
    return float(I),float((1+np.sum(abs(null-expected)>=abs(I-expected)-1e-12))/(len(perms)+1))
def weights():
    w=PyW({i:np.flatnonzero(A[i]).tolist() for i in range(n)},id_order=list(range(n)));w.transform='r';return w
# All associations reported, including null or opposite results; no outcome-dependent selection.
rows=[]
for metric in e:
    for g in [*groups,'log_SCST_rest']:
        rho,pv=spearmanr(s[g],e[metric]);rows.append(dict(metric=metric,predictor=g,n=n,rho=rho,p_nominal=pv))
assoc=pd.DataFrame(rows);require(np.isfinite(assoc[['rho','p_nominal']]).all().all(),'Constant/nonfinite association');assoc['p_BH_all_54']=multipletests(assoc.p_nominal,method='fdr_bh')[1]
weighted=[]
for metric in e:
    for g in [*groups,'All groups']:
        w=c['population_count'] if g=='All groups' else c[g]
        v=np.average(e[metric],weights=w);oc=np.average(e[metric],weights=c.OC)
        weighted.append(dict(metric=metric,group=g,population=int(w.sum()),weighted_mean=v,gap_vs_OC=v-oc))
weighted=pd.DataFrame(weighted)
# Spatial regressions only for prespecified combined SC/ST share and the primary heat metric in each source.
reg=[]; diag=[]; warns=[]
for g in groups:
    i,pv=moran(s[g]);diag.append(dict(metric='shared',variable=g,moran_i=i,p_perm=pv))
for metric in ['days40','imd_days40']:
    y=e[metric].to_numpy();x=s['SC+ST'].to_numpy()/10; X=sm.add_constant(x);ols=sm.OLS(y,X).fit();hc=ols.get_robustcov_results(cov_type='HC3')
    for label,fit in [('OLS',ols),('OLS_HC3',hc)]:
        lo,hi=np.asarray(fit.conf_int())[1];reg.append(dict(metric=metric,method=label,coef=fit.params[1],lo=lo,hi=hi,p_nominal=fit.pvalues[1],spatial_parameter=np.nan))
    for label,v in [('heat',y),('OLS residual',ols.resid)]:
        i,pv=moran(v);diag.append(dict(metric=metric,variable=label,moran_i=i,p_perm=pv))
    for label,cls,param in [('Spatial lag',ML_Lag,'rho'),('Spatial error',ML_Error,'lam')]:
        try:
            with warnings.catch_warnings(record=True) as ww:
                warnings.simplefilter('always'); fit=cls(y.reshape(-1,1),x.reshape(-1,1),w=weights(),method='full',name_x=['SCST_per_10pp'])
            b=float(fit.betas[1,0]);se=float(fit.std_err[1]);reg.append(dict(metric=metric,method=label,coef=b,lo=b-1.96*se,hi=b+1.96*se,p_nominal=float(fit.z_stat[1][1]),spatial_parameter=float(np.asarray(getattr(fit,param)).item())))
            v=fit.u if label=='Spatial lag' else fit.e_filtered;i,pv=moran(np.asarray(v).ravel());diag.append(dict(metric=metric,variable=label+' innovation',moran_i=i,p_perm=pv))
            warns.extend([f'{metric} {label}: {w.message}' for w in ww])
        except Exception as exc:warns.append(f'{metric} {label} FAILED: {type(exc).__name__}: {exc}')
reg=pd.DataFrame(reg);diag=pd.DataFrame(diag)
# Plotting and output.
for folder in ['main','supplementary','source_data']:(out/folder).mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
cat=[]
def panel(ax,l,title):ax.set_title(f'{l}  {title}',loc='left',fontweight='bold')
def save(fig,folder,num,slug,title,message,caption,sources):
    name=f'{num}_{slug}';fig.suptitle(num.replace('_',' ')+' | '+title,x=.02,ha='left',fontsize=12,fontweight='bold');fig.text(.02,.012,'COVERAGE CORRECTED • Review before submission • District-level geographical exposure, not personal exposure',fontsize=7,color='#555555');fig.tight_layout(rect=[0,.04,1,.92],pad=1.2)
    for ext in ['png','pdf']:fig.savefig(out/folder/f'{name}.{ext}',dpi=a.dpi,bbox_inches='tight',pad_inches=.10)
    plt.close(fig);cat.append(dict(figure=num,folder=folder,file=name,title=title,message=message,caption=caption,sources='; '.join(sources)));print('Saved',name,flush=True)
fig,axs=plt.subplots(2,3,figsize=(11,7),sharey=True)
for ax,g,l in zip(axs.flat,[*groups,'log_SCST_rest'],'abcdef'):
    x=s[g];y=e.days40; color=colors.get(g,'#6A51A3');ax.scatter(x,y,s=22,alpha=.8,color=color,edgecolor='white',linewidth=.25)
    xx=np.linspace(x.min(),x.max(),100);ax.plot(xx,np.polyval(np.polyfit(x,y,1),xx),color='#444444',lw=1,ls='--');r=assoc.query('metric=="days40" and predictor==@g').iloc[0]
    ax.text(.03,.97,f'ρ = {r.rho:.3f}\nn = {n}',transform=ax.transAxes,va='top',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':2});ax.set_xlabel('Population share (%)' if g!='log_SCST_rest' else 'ln[(SC+ST)/(BC+OC)]');panel(ax,l,g if g!='log_SCST_rest' else 'Compositional contrast')
for ax in axs[:,0]:ax.set_ylabel('Mean annual days >40°C')
save(fig,'main','Figure_6','heat_vs_caste_share','Geographical heat exposure and caste composition','Directly test whether caste concentration tracks heat alone, separately from composite HVI.','Each point is one of 33 SEEEPC reporting units. ERA5-Land district-mean daily Tmax >40°C, March–June 2001–2024. Dashed OLS lines are descriptive; Spearman ρ shown. Shares are compositional and not independent; log-ratio is an alternative contrast. Nominal p-values and BH correction across 54 exploratory associations are in source data; spatial dependence is assessed separately.',['population','era5','M09B_exposure_associations.csv'])
fig,axs=plt.subplots(2,2,figsize=(10,7))
for col,(metric,title) in enumerate([('days40','ERA5-Land'),('imd_days40','IMD (coarse)')]):
    ax=axs[0,col];t=weighted.query('metric==@metric').set_index('group').loc[groups];ax.bar(np.arange(len(groups)),t.weighted_mean,color=[colors[g] for g in groups]);ax.axhline(weighted.query('metric==@metric and group=="All groups"').weighted_mean.iloc[0],color='#333333',ls='--',lw=1,label='All groups');ax.set_xticks(np.arange(len(groups)),groups);ax.set_ylabel('Population-weighted days >40°C/year');ax.legend(frameon=False);panel(ax,'ab'[col],title)
    for j,val in enumerate(t.weighted_mean):ax.text(j,val,f'{val:.1f}',ha='center',va='bottom',fontsize=8)
    ax=axs[1,col];order=np.argsort(e[metric].to_numpy());xx=e[metric].to_numpy()[order]
    for g in groups[:4]:
        ww=c[g].to_numpy()[order];cum=np.cumsum(ww)/ww.sum();ax.step(np.r_[xx[0],xx],np.r_[0,cum]*100,where='post',color=colors[g],label=g,lw=1.5)
    ax.set(xlabel='District mean annual days >40°C',ylabel='Cumulative group population (%)',ylim=(0,102));ax.legend(frameon=False,loc='lower right');panel(ax,'cd'[col],'Distribution across reporting units')
save(fig,'main','Figure_7','population_weighted_heat','Caste-group geographical heat exposure','Compare where groups live without conflating exposure and adaptive capacity.','Group means weight district heat frequencies by independently verified 2024 group population counts. The dashed line is the all-population mean; SC+ST overlaps SC and ST and is not an additional exclusive category. Cumulative distributions assign each person the district-level exposure proxy; they are not individual observations or population histories. IMD is a coarse piecewise-constant footprint approximation. No inference from population size as independent sample size.',['counts','era5','imd','M09B_population_weighted_heat.csv'])
fig,ax=plt.subplots(figsize=(9,5));t=assoc.pivot(index='predictor',columns='metric',values='rho').loc[[*groups,'log_SCST_rest'],metrics+imetrics];img=ax.imshow(t.to_numpy(),cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto');ax.set_xticks(range(len(t.columns)),['>40°C','>38°C','>42°C','>38.25°C','Mean Tmax','P95 Tmax','IMD >40°C','IMD mean','IMD P95'],rotation=35,ha='right');ax.set_yticks(range(len(t.index)),[*groups,'Log-ratio']);
for i in range(len(t.index)):
    for j in range(len(t.columns)):
        v=t.iloc[i,j];ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.6 else '#222222',fontsize=8)
fig.colorbar(img,ax=ax,label='Spearman ρ',shrink=.8);panel(ax,'a','All prespecified exposure–composition associations');save(fig,'supplementary','Figure_S9','heat_association_sensitivity','Exposure–composition sensitivity','Show whether direct geographical exposure associations depend on data source or heat definition.','33 districts, nine heat metrics, six predictors; all 54 descriptive correlations shown. IMD and ERA5 use different spatial resolution. No claim of independence or causal association; the 38.25°C scenario is illustrative, not calibration.',['population','era5','imd','M09B_exposure_associations.csv'])
fig,axs=plt.subplots(1,2,figsize=(10,4.6));ax=axs[0]; lab=[];ypos=[]
for i,metric in enumerate(['days40','imd_days40']):
    t=reg[reg.metric==metric];y=np.arange(len(t))+i*5;ax.errorbar(t.coef,y,xerr=[t.coef-t.lo,t.hi-t.coef],fmt='o',capsize=3,color=['#0072B2','#D55E00'][i]);lab.extend([('ERA5' if i==0 else 'IMD')+' | '+v for v in t.method]);ypos.extend(y)
ax.set_yticks(ypos,lab);ax.invert_yaxis();ax.axvline(0,color='#666666',ls='--');ax.set_xlabel('Days/year per 10 pp SC+ST share');panel(ax,'a','Direct heat association')
ax=axs[1];t=diag[diag.metric!='shared'].copy();y=np.arange(len(t));ax.barh(y,t.moran_i,color=['#0072B2' if v=='days40' else '#D55E00' for v in t.metric]);ax.set_yticks(y,[('ERA5' if r.metric=='days40' else 'IMD')+' | '+r.variable for r in t.itertuples()],fontsize=7);ax.invert_yaxis();ax.axvline(-1/(n-1),color='#666666',ls='--');ax.set_xlabel("Moran's I");panel(ax,'b','Spatial dependence diagnostics')
save(fig,'supplementary','Figure_S10','heat_spatial_models','Spatial robustness of direct heat association','Distinguish descriptive concentration patterns from model-dependent spatial inference.','Outcome: mean annual district days >40°C; predictor: combined SC/ST share per 10 percentage points. OLS/HC3 and ML spatial lag/error coefficient intervals are nominal/model-based. Lag slope is not a total marginal impact. Queen adjacency reused from M06 (78 edges); Moran permutation tests are unadjusted. Failed spatial models, if any, are omitted and explicitly logged. Small n and differing spatial support limit inference.',['population','era5','imd','adjacency','M09B_heat_regression.csv','M09B_heat_moran.csv'])
# Data and provenance. Idempotently append the four figures to existing register and caption guide.
source=out/'source_data'
for name,t in [('exposure_associations',assoc),('population_weighted_heat',weighted),('heat_regression',reg),('heat_moran',diag)]:t.to_csv(source/f'M09B_{name}.csv',index=False)
e.join(s.add_prefix('share_')).join(c.add_prefix('count_')).reset_index(names='district').to_csv(source/'M09B_district_heat_population.csv',index=False)
extra=[]
for k,f in paths.items():
    dest='M09B_input_'+f.name;shutil.copy2(f,source/dest);extra.append(dict(input='M09B_'+k,original_path=str(f.relative_to(root)),sha256=sha(f),copy=dest))
pd.concat([manifest[~manifest.input.str.startswith('M09B_')],pd.DataFrame(extra)],ignore_index=True).to_csv(out/'INPUT_MANIFEST.csv',index=False)
register=pd.read_csv(out/'FIGURE_REGISTER.csv');new=pd.DataFrame(cat);register=pd.concat([register[~register.figure.isin(new.figure)],new],ignore_index=True);register.to_csv(out/'FIGURE_REGISTER.csv',index=False)
marker='\n\n<!-- M09B EXPOSURE ADDENDUM -->';guide=(out/'FIGURE_CAPTIONS.md').read_text(encoding='utf-8').split(marker)[0].rstrip();lines=[]
for r in cat:lines.extend([f'## {r["figure"]} — {r["title"]}',f'**Placement:** {r["folder"]}',f'**What it demonstrates:** {r["message"]}',f'**Draft caption:** {r["caption"]}',f'**Files:** `{r["folder"]}/{r["file"]}.png` and `.pdf`',f'**Source inputs:** {r["sources"]}'])
(out/'FIGURE_CAPTIONS.md').write_text(guide+marker+'\n\n'+'\n\n'.join(lines)+'\n',encoding='utf-8')
notes='Geographical heat exposure assigned at district level, not observed personal heat exposure. Population weights are 2024 counts applied to 2001–2024 climatology; not historical population exposure estimates. No causal inference. IMD coarse approximation. Spatial lag coefficient is not total impact. Eastern climate coverage corrected; review model assumptions.'
text='M09B DIRECT HEAT–CASTE RESULTS\n\nPRIMARY ASSOCIATIONS\n'+assoc[assoc.metric.isin(['days40','imd_days40'])].to_string(index=False)+'\n\nPOPULATION-WEIGHTED HEAT\n'+weighted[weighted.metric.isin(['days40','imd_days40'])].to_string(index=False)+'\n\nSPATIAL MODELS\n'+reg.to_string(index=False)+'\n\nMORAN DIAGNOSTICS\n'+diag.to_string(index=False)+'\n\nWARNINGS\n'+('\n'.join(warns) or 'None')+'\n\n'+notes
(out/'M09B_EXPOSURE_RESULTS.txt').write_text(text,encoding='utf-8')
missing_exports=[str(out/r.folder/f'{r.file}.{ext}') for r in register.itertuples() for ext in ['png','pdf'] if not (out/r.folder/f'{r.file}.{ext}').is_file()]
require(not missing_exports,'Registered exports missing: '+str(missing_exports))
(out/'README.txt').write_text(f'COVERAGE-CORRECTED FIGURE PACKAGE — {len(register)} registered figures, PNG/PDF exports verified. Read FIGURE_CAPTIONS.md and M09B_EXPOSURE_RESULTS.txt. Source tables and SHA256 manifest included. Eastern climate coverage corrected; review results before submission. No source inputs modified. Review spatial model warnings and figures before submission.\n',encoding='utf-8')
print(text);print(f'\nM09B COMPLETE: {len(cat)} new figures; {len(register)} total registered; {2*len(register)} PNG/PDF exports verified. Review any spatial warnings. Folder: {out}')
