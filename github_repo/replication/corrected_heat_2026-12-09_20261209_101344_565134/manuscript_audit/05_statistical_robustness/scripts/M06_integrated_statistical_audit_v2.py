"""M06: read-only audit of verified A/D HVI scores. Run from project root.
Outputs new CSV, PNG, PDF and TXT files only under manuscript_audit/05_statistical_robustness.
"""
from pathlib import Path
import hashlib, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.ops import unary_union

ROOT=Path.cwd(); D=ROOT/'Data'; AUD=ROOT/'manuscript_audit'
OUT=AUD/'05_statistical_robustness'; R=OUT/'results'; F=OUT/'figures'; P=OUT/'reports'
for p in (R,F,P): p.mkdir(parents=True,exist_ok=True)
PATHS={'scores':AUD/'04_hvi_methodology/results/M05B_05_scores.csv',
       'master':D/'final/seepc_master_v10.csv',
       'pop':D/'cleaned/population_composition_by_district.csv',
       'counts':AUD/'03_seepc_data/results/M04C_population_count_checks.csv',
       'geometry':D/'boundaries/seepc_33_units.geojson'}
MODELS={'A_baseline':'A','D_no_both':'D'}; GROUPS=['SC','ST','BC','OC']; N=33
MECH={'hut_dwelling':1,'shell_asbestos':1,'agricultural_labour':1,'construction_worker':1,'money_lender':1,'tap_within_house':-1,'electricity':-1,'wet_land':-1}
RNG=np.random.default_rng(20261208); B=10000; PERM=9999
NOTES=[]

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read(k):
    df=pd.read_csv(PATHS[k]); df['district']=df.district.astype(str).str.strip(); return df

def keyed(d,cols,n):
    require(len(d)==n and not d.duplicated(cols).any() and not d[cols].isna().any().any(),f'Invalid keys {cols}: {len(d)} rows')

def align(d,cols):
    keyed(d,['district'],N); require(set(d.district)==set(ids),'District mismatch'); a=d.set_index('district').loc[ids,cols].astype(float)
    require(np.isfinite(a.to_numpy()).all(),'Nonfinite data'); return a

def write(name,rows):
    q=pd.DataFrame(rows); q.to_csv(R/f'M06_{name}.csv',index=False); return q

scores=read('scores'); master=read('master'); pop=read('pop')
keyed(master,['district','social_category'],330); keyed(pop,['district'],N)
ids=sorted(pop.district.tolist()); master['social_category']=master.social_category.str.lower().str.strip()
shares=align(pop,['sc_share','st_share','bc_share','oc_share']); require(shares.apply(lambda x:x.between(0,100)).all().all(),'Invalid shares')
require((shares.sum(axis=1)-100).abs().max()<=.3+1e-9,'Broad population shares fail rounding check')
scst=(shares.sc_share+shares.st_share).to_numpy(); oc=shares.oc_share.to_numpy(); bc=shares.bc_share.to_numpy()
require((scst>0).all() and (oc>0).all() and ((bc+oc)>0).all(),'Nonpositive log-ratio component')
X={'SCST_share':scst,'SC_share':shares.sc_share.to_numpy(),'ST_share':shares.st_share.to_numpy(),'BC_share':bc,'OC_share':oc,'log_SCST_OC':np.log(scst/oc),'log_SCST_rest':np.log(scst/(bc+oc))}

# Read GeoJSON directly to avoid local GDAL/pyogrio issues. Queen = shared boundary point.
obj=json.loads(PATHS['geometry'].read_text(encoding='utf-8-sig'))
geo=gpd.GeoDataFrame.from_features(obj['features'],crs='EPSG:4326'); geo['district']=geo.district.astype(str).str.strip()
keyed(geo,['district'],N); require(set(geo.district)==set(ids),'Geographic district mismatch')
geo=geo.set_index('district').loc[ids]; require(geo.geometry.is_valid.all() and not geo.geometry.is_empty.any(),'Invalid geometry; review before spatial inference')
# LibPySAL Queen: use shared vertices in the existing reporting polygons.
# Explicit district IDs avoid an accidental row-order mismatch.
from libpysal.weights import Queen
queen=Queen.from_dataframe(geo, ids=ids)
require(set(queen.neighbors)==set(ids),'Queen district mismatch')
A=np.array([[float(j in queen.neighbors[i]) for j in ids] for i in ids])
require(np.array_equal(A,A.T) and not np.diag(A).any(),'Invalid Queen adjacency')
require(set(queen.neighbors['GHMC'])=={'Medchal Malkajgiri','Sangareddy','Rangareddy'},'GHMC adjacency differs from verified diagnostic; review geometry')
print('LibPySAL Queen GHMC neighbors:', sorted(queen.neighbors['GHMC']),flush=True)
require((A.sum(axis=1)>0).all(),f'Queen islands: {[ids[i] for i in np.where(A.sum(axis=1)==0)[0]]}. No silent nearest-neighbor repair.')
ncomp,_=connected_components(A); require(ncomp==1,'Disconnected Queen graph; review before spatial inference')
W=A/A.sum(axis=1,keepdims=True)
projected=geo.to_crs(32644); centers=projected.geometry.centroid; dist=cdist(np.c_[centers.x,centers.y],np.c_[centers.x,centers.y])/1000
pd.DataFrame(A,index=ids,columns=ids).to_csv(R/'M06_00_queen_adjacency.csv')
write('00_neighbors',[{'district':i,'n_neighbors':int(A[k].sum()),'neighbors':'; '.join(np.array(ids)[A[k]>0])} for k,i in enumerate(ids)])
print(f'Queen graph: {int(A.sum()/2)} edges; {ncomp} connected component; {int(A.sum(axis=1).min())}–{int(A.sum(axis=1).max())} neighbors',flush=True)
# Reuse the verified Queen adjacency for all spatial models.
try:
    from libpysal.weights import W as PyW
    from spreg import ML_Lag, ML_Error
    SPREG=True
except ImportError as exc:
    SPREG=False; NOTES.append(f'Spatial regression deferred: {exc}. Moran and spatial-HAC analyses still run.')

def spatial_weights():
    w=PyW({i:np.flatnonzero(A[i]).tolist() for i in range(N)},id_order=list(range(N))); w.transform='r'; return w

# Fixed-seed permutation test, two-sided absolute deviation from randomization expectation.
perm=np.array([RNG.permutation(N) for _ in range(PERM)])
def moran(z):
    z=np.asarray(z,float); z=z-z.mean(); den=z@z
    if den<=1e-20: return (np.nan,np.nan)
    obs=N/W.sum()*(z@W@z)/den; zz=z[perm]
    null=N/W.sum()*np.einsum('bi,ij,bj->b',zz,W,zz,optimize=True)/den; e=-1/(N-1)
    p=(1+np.sum(np.abs(null-e)>=abs(obs-e)-1e-12))/(PERM+1)
    return float(obs),float(p)

# Bootstrap CIs are IID district-pairs sensitivity only, not survey sampling CIs.
boot=RNG.integers(0,N,size=(B,N))
def boot_mean(y): return np.quantile(np.asarray(y)[boot].mean(axis=1),[.025,.975])
def boot_rho(x,y):
    # Rank within each resample; ties handled by average ranks.
    a=stats.rankdata(x[boot],axis=1); b=stats.rankdata(y[boot],axis=1)
    a-=a.mean(axis=1,keepdims=True); b-=b.mean(axis=1,keepdims=True)
    den=np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1)); v=(a*b).sum(axis=1)/np.where(den>0,den,np.nan)
    return np.nanquantile(v,[.025,.975])

def paired(y):
    y=np.asarray(y,float); lo,hi=boot_mean(y); nz=y[y!=0]
    if len(nz):
        r=stats.rankdata(np.abs(nz)); rb=(r[nz>0].sum()-r[nz<0].sum())/r.sum(); p=stats.wilcoxon(y).pvalue
    else: rb=0.; p=1.
    return {'n':N,'mean_gap':y.mean(),'median_gap':np.median(y),'positive':int((y>0).sum()),'negative':int((y<0).sum()),'ties':int((y==0).sum()),'rank_biserial':rb,'iid_boot_lo':lo,'iid_boot_hi':hi,'wilcoxon_p_nominal':p}

# Spatial sandwich covariance with Gaussian distance kernel, fixed bandwidths.
# Approximate finite-sample t intervals; sensitivity, not exact spatial inference.
def hac(y,x,bw):
    x=np.asarray(x,float); y=np.asarray(y,float); inv=np.linalg.inv(x.T@x); beta=inv@x.T@y; e=y-x@beta
    z=x*e[:,None]; K=np.exp(-.5*(dist/bw)**2); cov=inv@(z.T@K@z)@inv*N/(N-x.shape[1]); se=np.sqrt(np.maximum(np.diag(cov),0)); crit=stats.t.ppf(.975,N-x.shape[1]); return beta,se,beta-crit*se,beta+crit*se

assoc=[]; loo=[]; mr=[]; reg=[]; gaps=[]; space=[]; weighted=[]; mech=[]; scoreframes={}
def add_moran(model,var,vec):
    i,p=moran(vec); mr.append({'model':model,'variable':var,'moran_i':i,'p_two_sided_permutation':p})

def add_hac(target,model,group,y,x,idx):
    for bw in (75,125,175):
        b,se,l,h=hac(y,x,bw); space.append({'target':target,'model':model,'group_or_predictor':group,'bandwidth_km':bw,'estimate':b[idx],'se_approx':se[idx],'lo_approx':l[idx],'hi_approx':h[idx]})

counts=None
if PATHS['counts'].exists():
    counts=align(read('counts'),['population_count','sc_share','st_share','bc_share','oc_share']); require((counts>0).all().all(),'Nonpositive population counts')
    require(np.allclose(counts.iloc[:,1:].sum(axis=1),counts.population_count,rtol=0,atol=0),'Population count identity failed')
    require(counts.population_count.sum()==35550759,'Population total differs from M04 audit')
else: NOTES.append('Population count file missing; weighted sensitivity deferred, no imputed counts.')
for name,label in MODELS.items():
    d=scores[(scores.model==name)&(scores.dataset=='district')]; y=align(d,['score']).score.to_numpy(); require(((0<=y)&(y<=100)).all(),'Invalid district score')
    s=scores[(scores.model==name)&(scores.dataset=='group')].copy(); keyed(s,['district','caste_group'],132); require(set(s.caste_group)==set(GROUPS),'Group mismatch')
    w=s.pivot(index='district',columns='caste_group',values='score').loc[ids,GROUPS]; require(np.isfinite(w).all().all() and w.apply(lambda q:q.between(0,100)).all().all(),'Invalid group scores'); scoreframes[label]=(y,w)
    for var,x in X.items():
        rho,p=stats.spearmanr(x,y); lo,hi=boot_rho(x,y); assoc.append({'model':label,'predictor':var,'n':N,'rho':rho,'p_nominal':p,'iid_boot_lo':lo,'iid_boot_hi':hi})
        for i,district in enumerate(ids):
            mask=np.arange(N)!=i; r=stats.spearmanr(x[mask],y[mask]).statistic; loo.append({'model':label,'predictor':var,'omitted':district,'rho':r,'change':r-rho})
    add_moran(label,'HVI',y)
    xx=scst/10; design=sm.add_constant(xx); ols=sm.OLS(y,design).fit(); hc=ols.get_robustcov_results(cov_type='HC3')
    for nm,fit in [('OLS',ols),('OLS_HC3',hc)]:
        ci=np.asarray(fit.conf_int())[1]; reg.append({'model':label,'method':nm,'coef_per_10pp':fit.params[1],'lo95':ci[0],'hi95':ci[1],'p':fit.pvalues[1],'spatial_parameter':np.nan,'aic':fit.aic})
    add_moran(label,'OLS_residual',ols.resid); add_hac('H2_slope',label,'SCST_share_per_10pp',y,design,1)
    if SPREG:
        for nm,cls,param in [('spatial_lag',ML_Lag,'rho'),('spatial_error',ML_Error,'lam')]:
            try:
                with warnings.catch_warnings(record=True) as warn:
                    fit=cls(y.reshape(-1,1),xx.reshape(-1,1),w=spatial_weights(),method='full',name_x=['SCST_per_10pp']); b=float(fit.betas[1,0]); se=float(fit.std_err[1]); reg.append({'model':label,'method':nm,'coef_per_10pp':b,'lo95':b-1.96*se,'hi95':b+1.96*se,'p':float(fit.z_stat[1][1]),'spatial_parameter':float(np.asarray(getattr(fit,param)).item()),'aic':float(fit.aic)})
                    for z in warn: NOTES.append(f'{label} {nm}: {z.message}')
                resid=fit.u if nm=='spatial_lag' else fit.e_filtered; add_moran(label,nm+'_innovation',np.asarray(resid).ravel())
            except Exception as exc: NOTES.append(f'{label} {nm} failed: {type(exc).__name__}: {exc}')
    for group in GROUPS[:-1]:
        delta=(w[group]-w.OC).to_numpy(); gaps.append({'model':label,'group':group,**paired(delta)}); add_moran(label,group+'_OC_gap',delta); add_hac('H4_gap',label,group,delta,np.ones((N,1)),0)
        if counts is not None:
            # Common district population weights preserve the paired comparison.
            # Group-specific population weights compare different geographical distributions.
            cg=counts[group.lower()+'_share']; co=counts.oc_share
            weighted.append({'model':label,'group':group,'equal_district_gap':delta.mean(),'common_total_population_weighted_gap':np.average(delta,weights=counts.population_count),'group_population_weighted_mean':np.average(w[group],weights=cg),'oc_population_weighted_mean':np.average(w.OC,weights=co),'different_geography_weighted_gap':np.average(w[group],weights=cg)-np.average(w.OC,weights=co)})
for var in ('SCST_share','OC_share'): add_moran('shared',var,X[var])
# H3: original eight mechanism contrasts; positive = hypothesized disadvantage.
mm=master[master.social_category.isin(['sc','st','bc_all','oc'])].copy(); mm['group']=mm.social_category.map({'sc':'SC','st':'ST','bc_all':'BC','oc':'OC'}); keyed(mm,['district','group'],132)
for indicator,sign in MECH.items():
    w=mm.pivot(index='district',columns='group',values=indicator).loc[ids,GROUPS].astype(float); require(w.apply(lambda x:x.between(0,100)).all().all(),'Invalid mechanism percentage')
    for group in GROUPS[:-1]:
        delta=sign*(w[group]-w.OC).to_numpy(); mech.append({'indicator':indicator,'group':group,'direction':sign,'denominator_ambiguous':indicator in ['money_lender','wet_land'],**paired(delta)}); add_hac('H3_gap',indicator,group,delta,np.ones((N,1)),0)

ad=pd.DataFrame(assoc); ad['p_bh_all_14']=multipletests(ad.p_nominal,method='fdr_bh')[1]; ad=write('01_associations',ad)
ld=write('02_leave_one_out',loo); ls=write('02_leave_one_out_summary',ld.groupby(['model','predictor']).rho.agg(['min','max']).reset_index())
md=write('03_moran',mr); rd=write('04_regression',reg)
gd=pd.DataFrame(gaps); gd['p_bonferroni_all_6']=multipletests(gd.wilcoxon_p_nominal,method='bonferroni')[1]; gd=write('05_group_gaps',gd)
hd=pd.DataFrame(mech); hd['p_bh_all_24']=multipletests(hd.wilcoxon_p_nominal,method='fdr_bh')[1]; hd=write('06_mechanism_gaps',hd)
sd=write('07_spatial_HAC',space)
wd=write('08_population_weighted',weighted) if weighted else pd.DataFrame()
# Figures: actual results; individual PNG and vector PDF, no original outputs changed.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
def save(fig,name,note):
    fig.text(.02,.015,note,fontsize=8,va='bottom',wrap=True); fig.tight_layout(rect=[0,.075,1,.98]); fig.savefig(F/f'M06_{name}.png',dpi=300,bbox_inches='tight'); fig.savefig(F/f'M06_{name}.pdf',bbox_inches='tight'); plt.close(fig)
def forest(q,lab,val,lo,hi,title,xlabel,name,note):
    q=q.reset_index(drop=True); fig,ax=plt.subplots(figsize=(9,max(4,.38*len(q)+1.7))); ypos=np.arange(len(q)); ax.errorbar(q[val],ypos,xerr=[np.maximum(q[val]-q[lo],0),np.maximum(q[hi]-q[val],0)],fmt='o',capsize=3); ax.set_yticks(ypos,q[lab]); ax.invert_yaxis(); ax.axvline(0,ls='--',lw=1); ax.set_title(title,loc='left',fontweight='bold'); ax.set_xlabel(xlabel); ax.grid(axis='x',alpha=.2); save(fig,name,note)
for label,(y,w) in scoreframes.items():
    fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(scst,y); xx=np.linspace(scst.min(),scst.max(),100); ax.plot(xx,np.polyval(np.polyfit(scst,y,1),xx),ls='--'); r=ad[(ad.model==label)&(ad.predictor=='SCST_share')].iloc[0]; ax.set(xlabel='SC + ST population share (%)',ylabel='Relative HVI (0–100)',title=f'Model {label}: caste concentration and HVI'); ax.text(.03,.97,f'ρ = {r.rho:.3f}; n = 33',transform=ax.transAxes,va='top'); save(fig,f'Figure_01_H2_model_{label}','Descriptive fit; spatial dependence assessed separately. Coverage-corrected climate inputs.')
rd['label']=rd.model+' | '+rd.method; forest(rd,'label','coef_per_10pp','lo95','hi95','District HVI association across regression models','HVI points per 10 percentage points SC/ST share','Figure_02_regression','Spatial lag slope is not a total marginal impact. Model-based intervals; no causal interpretation.')
gd['label']=gd.model+' | '+gd.group+' − OC'; forest(gd,'label','mean_gap','iid_boot_lo','iid_boot_hi','Paired caste-specific vulnerability gaps','Mean relative HVI point difference','Figure_03_H4_nominal','IID paired-district bootstrap percentile intervals; spatial dependence not accounted for.')
q=sd[(sd.target=='H4_gap')&(sd.bandwidth_km==125)].copy(); q['label']=q.model+' | '+q.group_or_predictor+' − OC'; forest(q,'label','estimate','lo_approx','hi_approx','Caste-specific gaps: spatial covariance sensitivity','Mean relative HVI point difference','Figure_04_H4_spatial','Approximate Gaussian spatial-HAC intervals (125 km); 75 and 175 km in CSV. Small n; not definitive inference.')
for group in ['SC','ST','BC']:
    q=hd[hd.group==group].copy(); forest(q,'indicator','mean_gap','iid_boot_lo','iid_boot_hi',f'{group} − OC: structural vulnerability proxies','Signed percentage-point gap',f'Figure_05_H3_{group}','Positive = hypothesized disadvantage; IID intervals. Moneylender and wet-land denominators unresolved.')
q=md.copy(); q['label']=q.model+' | '+q.variable; fig,ax=plt.subplots(figsize=(9,max(4,.35*len(q)+1.5))); ax.barh(np.arange(len(q)),q.moran_i); ax.set_yticks(np.arange(len(q)),q.label); ax.invert_yaxis(); ax.axvline(-1/(N-1),ls='--'); ax.set(xlabel="Moran's I",title='Spatial autocorrelation of scores, shares and gaps'); save(fig,'Figure_06_moran','LibPySAL Queen weights, row standardized. Two-sided permutation p-values in CSV.')
q=ld[ld.predictor=='SCST_share']; fig,ax=plt.subplots(figsize=(10,5));
for label in MODELS.values():
    a=q[q.model==label].set_index('omitted').loc[ids]; ax.plot(np.arange(N),a.rho,'o-',ms=3,label=label)
ax.set_xticks(np.arange(N),ids,rotation=90,fontsize=7); ax.set(ylabel='Spearman ρ',title='Leave-one-district-out stability'); ax.legend(title='Model'); save(fig,'Figure_07_leave_one_out','HVI scores held fixed; association influence only, not full index refitting.')
if not wd.empty:
    fig,ax=plt.subplots(figsize=(9,5)); q=wd.reset_index(drop=True); pos=np.arange(len(q));
    for j,c in enumerate(['equal_district_gap','common_total_population_weighted_gap','different_geography_weighted_gap']): ax.bar(pos+(j-1)*.24,q[c],width=.23,label=c.replace('_',' '))
    ax.set_xticks(pos,q.model+' | '+q.group); ax.set(ylabel='Relative HVI point difference',title='Population weighting sensitivity'); ax.axhline(0,lw=1); ax.legend(fontsize=8); save(fig,'Figure_08_population_weighting','Population-weighted group averages reflect differing geography; not individual-level risk estimates.')

lines=['M06 INTEGRATED STATISTICAL AUDIT',f'LibPySAL Queen edges={int(A.sum()/2)}, connected components={ncomp}; n=33; seed=20261208',
       'H2 ASSOCIATIONS\n'+ad.to_string(index=False), 'H2 LEAVE ONE OUT\n'+ls.to_string(index=False), 'MORAN\n'+md.to_string(index=False), 'REGRESSION\n'+rd.to_string(index=False), 'H4 GAPS\n'+gd.to_string(index=False), 'H4 SPATIAL HAC\n'+sd[sd.target=='H4_gap'].to_string(index=False), 'H3 MECHANISM GAPS\n'+hd.to_string(index=False), 'POPULATION WEIGHTING\n'+wd.to_string(index=False),
       'INPUT SHA256\n'+'\n'.join(f'{k}: {hashlib.sha256(p.read_bytes()).hexdigest()}' for k,p in PATHS.items() if p.exists()),
       'Limitations: fixed index scores; no model refit in bootstrap or leave-one-out. IID inference is nominal. Spatial-HAC Gaussian kernels at 75/125/175 km are approximate sensitivity checks, not survey-design or exact spatial confidence intervals. Moran tests are two-sided permutation diagnostics, unadjusted across variables. BH families: 14 H2 associations and 24 H3 contrasts; H4 Bonferroni across 6 model/group contrasts. No causal or individual exposure interpretation. Each HVI has its own scale. Coverage-corrected climate inputs; existing harmonized reporting geography retained. LibPySAL Queen weights on unchanged reporting polygons, row standardized; compare baseline diagnostics before claiming spatial reproduction.',
       'WARNINGS / DEFERRED\n'+ ('\n'.join(NOTES) if NOTES else 'None recorded'), 'Original files unchanged. M06 COMPUTATIONS COMPLETE (review warnings and inferential limitations).']
report='\n\n'.join(lines); (P/'M06_INTEGRATED_STATISTICAL_AUDIT.txt').write_text(report,encoding='utf-8'); print(report); print(f'CSV/PNG/PDF saved under {OUT}')
