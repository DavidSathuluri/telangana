from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path.cwd()
DATA = ROOT / 'Data'
OUT = ROOT / 'manuscript_audit/04_hvi_methodology/results'
OUT.mkdir(parents=True, exist_ok=True)
REPORT = OUT.parent / 'reports'
REPORT.mkdir(exist_ok=True)
HEAT = 'mean_days_above_40c_per_year'
SENS = ['age65','disabled_male','disabled_female']
MAT = ['hut_dwelling','shell_asbestos','agricultural_labour','construction_worker','money_lender']
ADAPT = ['tap_within_house','electricity','wet_land']
COLS = [HEAT]+SENS+MAT+ADAPT
GROUPS = {'sc':'SC','st':'ST','bc_all':'BC','oc':'OC'}
paths = {k:DATA/p for k,p in {
 'master':'final/seepc_master_v10.csv', 'heat':'processed_heat/district_heat_metrics_2001_2024.csv',
 'pop':'cleaned/population_composition_by_district.csv', 'cb':'analysis/caste_blind_hvi_v1.csv',
 'cs':'analysis/caste_specific_hvi.csv'}.items()}

def read(k):
    d = pd.read_csv(paths[k]); d.columns = d.columns.str.strip()
    d['district'] = d.district.astype(str).str.strip()
    return d

def require(ok,msg):
    if not ok: raise ValueError(msg)

def numeric(d, cols):
    d[cols] = d[cols].apply(pd.to_numeric,errors='raise')
    require(np.isfinite(d[cols].to_numpy()).all(),'Nonfinite inputs')
    return d

def keys(d, cols, n):
    require(len(d)==n and not d.duplicated(cols).any() and not d[cols].isna().any().any(),f'Unexpected keys: {cols}, rows={len(d)}')

master=read('master'); master['social_category']=master.social_category.str.strip().str.lower()
keys(master,['district','social_category'],330)
heat=numeric(read('heat'),[HEAT]); keys(heat,['district'],33)
require(heat[HEAT].between(0,122).all(),'Heat count out of range')
pop=numeric(read('pop'),['sc_share','st_share']); keys(pop,['district'],33)
pop['scst']=pop.sc_share+pop.st_share
require(pop.scst.between(0,100).all(),'SC/ST share out of range')
cb=master.loc[master.social_category.eq('total')].copy(); keys(cb,['district'],33)
cs=master.loc[master.social_category.isin(GROUPS)].copy(); cs['caste_group']=cs.social_category.map(GROUPS); keys(cs,['district','caste_group'],132)
require(set(cb.district)==set(heat.district)==set(pop.district)==set(cs.district),'District sets differ')
require(cs.groupby('district').caste_group.nunique().eq(4).all(),'Missing group in district')
for d in [cb,cs]:
    numeric(d,SENS+MAT+ADAPT)
    require(d[SENS+MAT+ADAPT].apply(lambda s:s.between(0,100)).all().all(),'Percent out of range')
cb=cb.merge(heat[['district',HEAT]],on='district',validate='one_to_one').merge(pop[['district','scst']],on='district',validate='one_to_one')
cs=cs.merge(heat[['district',HEAT]],on='district',validate='many_to_one')

MODELS = {'A_baseline':{},'B_no_moneylender':{'drop':['money_lender']},'C_no_wet_land':{'drop':['wet_land']},'D_no_both':{'drop':['money_lender','wet_land']},'E_equal_sensitivity_items':{'sens_equal':True},'F_minmax':{'norm':'minmax'},'G_equal_conceptual_indicators':{'equal':True}}

def build(d, drop=(), sens_equal=False, norm='z', equal=False):
    x=d[COLS].copy()
    if norm=='z':
        sd=x.std(ddof=0); require((sd>0).all(),'Constant indicator'); x=(x-x.mean())/sd
        x[ADAPT]=-x[ADAPT]
    else:
        span=x.max()-x.min(); require((span>0).all(),'Constant indicator'); x=(x-x.min())/span
        x[ADAPT]=1-x[ADAPT]
    dis=x[['disabled_male','disabled_female']].mean(axis=1)
    m=[c for c in MAT if c not in drop]; a=[c for c in ADAPT if c not in drop]
    domains=pd.DataFrame({'exposure':x[HEAT], 'sensitivity':x[SENS].mean(axis=1) if sens_equal else (x.age65+dis)/2,'material':x[m].mean(axis=1),'adaptive_deficit':x[a].mean(axis=1)})
    raw=pd.concat([x[[HEAT,'age65']],dis.rename('disability'),x[m+a]],axis=1).mean(axis=1) if equal else domains.mean(axis=1)
    require(raw.max()>raw.min(),'Constant HVI')
    out=pd.concat([d[['district']+(['caste_group'] if 'caste_group' in d else [])],domains],axis=1)
    out['raw']=raw; out['score']=100*(raw-raw.min())/(raw.max()-raw.min())
    return out

base_cb=build(cb); base_cs=build(cs)
repro=[]; details=[]
for name,base,key,score in [('cb',base_cb,['district'],'hvi_score'),('cs',base_cs,['district','caste_group'],'caste_hvi_score')]:
    old=read(name)
    if name=='cs': old['caste_group']=old.caste_group.astype(str).str.strip().str.upper().replace({'BC_ALL':'BC'})
    keys(old,key,len(base)); numeric(old,[score])
    c=base.merge(old[key+[score]],on=key,validate='one_to_one',how='outer',indicator=True)
    require(c._merge.eq('both').all(),'Baseline key mismatch')
    c['difference']=c.score-c[score]; c['dataset']=name; details.append(c)
    rho=spearmanr(c.score,c[score]).statistic
    repro.append({'dataset':name,'rows':len(c),'max_abs_difference':c.difference.abs().max(),'rank_rho':rho,'within_0_001':bool(c.difference.abs().max()<=.001)})
r=pd.DataFrame(repro); r.to_csv(OUT/'M05B_01_reproduction.csv',index=False); pd.concat(details,ignore_index=True).to_csv(OUT/'M05B_02_reproduction_detail.csv',index=False)
print('BASELINE REPRODUCTION\n'+r.to_string(index=False))
if not r.within_0_001.all():
    raise SystemExit('REVIEW: baseline mismatch; sensitivity deferred until formula or inputs are reconciled. Original files unchanged.')

rows=[]; gaps=[]; all_scores=[]; weights=[]
for name,opts in MODELS.items():
    b=build(cb,**opts); s=build(cs,**opts)
    b['rank']=b.score.rank(ascending=False,method='average'); br=base_cb.score.rank(ascending=False,method='average')
    # Deterministic tie-break by district name for top-ten set.
    top=lambda q:set(q.sort_values(['score','district'],ascending=[False,True]).head(10).district)
    rho,p=spearmanr(cb.scst,b.score)
    rows.append({'model':name,'district_rank_rho':spearmanr(br,b['rank']).statistic,'max_rank_shift':(br-b['rank']).abs().max(),'top10_overlap':len(top(b)&top(base_cb)),'scst_rho':rho,'scst_p_nominal':p,'pooled_group_rank_rho':spearmanr(base_cs.score,s.score).statistic})
    w=s.pivot(index='district',columns='caste_group',values='score'); raw=s.pivot(index='district',columns='caste_group',values='raw')
    for g in ['SC','ST','BC']:
        delta=w[g]-w.OC; p=1.0 if np.allclose(delta,0) else wilcoxon(delta).pvalue
        gaps.append({'model':name,'group':g,'mean_score':w[g].mean(),'oc_mean':w.OC.mean(),'mean_gap_vs_oc':delta.mean(),'mean_raw_gap':(raw[g]-raw.OC).mean(),'districts_above_oc':int((delta>0).sum()),'wilcoxon_p_nominal':p,'bonferroni_within_model':min(1,3*p)})
    for kind,q in [('district',b),('group',s)]:
        all_scores.append(q.assign(model=name,dataset=kind))
    m=[c for c in MAT if c not in opts.get('drop',[])]; a=[c for c in ADAPT if c not in opts.get('drop',[])]
    if opts.get('equal'):
        n=3+len(m)+len(a); wt={HEAT:1/n,'age65':1/n,'disabled_male':.5/n,'disabled_female':.5/n,**{c:1/n for c in m+a}}
    else:
        wt={HEAT:.25,**{c:.25/len(m) for c in m},**{c:.25/len(a) for c in a}}
        wt.update(dict.fromkeys(SENS,.25/3) if opts.get('sens_equal') else {'age65':.125,'disabled_male':.0625,'disabled_female':.0625})
    require(np.isclose(sum(wt.values()),1),'Weights do not sum to one')
    weights.extend({'model':name,'indicator':c,'weight':wt.get(c,0)} for c in COLS)
summary=pd.DataFrame(rows); gap=pd.DataFrame(gaps)
summary.to_csv(OUT/'M05B_03_sensitivity_summary.csv',index=False); gap.to_csv(OUT/'M05B_04_group_gaps.csv',index=False); pd.concat(all_scores,ignore_index=True).to_csv(OUT/'M05B_05_scores.csv',index=False); pd.DataFrame(weights).to_csv(OUT/'M05B_06_weights.csv',index=False)
corrows=[]
for kind,d in [('district',cb),('pooled_group',cs)]:
    for method in ['pearson','spearman']:
        corr=d[COLS].corr(method=method); corr.to_csv(OUT/f'M05B_07_{kind}_{method}_correlation.csv')
        for i,a in enumerate(COLS):
            for b in COLS[i+1:]:
                v=corr.loc[a,b]
                if abs(v)>=.8: corrows.append({'dataset':kind,'method':method,'indicator_a':a,'indicator_b':b,'correlation':v})
cor=pd.DataFrame(corrows,columns=['dataset','method','indicator_a','indicator_b','correlation']); cor.to_csv(OUT/'M05B_08_high_correlations.csv',index=False)
lines=['M05B INTEGRATED HVI AUDIT','BASELINE REPRODUCTION',r.to_string(index=False),'SENSITIVITY',summary.to_string(index=False),'GROUP GAPS',gap.to_string(index=False),'HIGH CORRELATIONS (absolute >= 0.8)',cor.to_string(index=False),'INPUT SHA256']
lines += [f'{k}: {hashlib.sha256(p.read_bytes()).hexdigest()} {p}' for k,p in paths.items()]
lines += ['Models B-D redistribute weight within affected domains; domain weights remain 25%.','Model E equal-weights three sensitivity inputs; not a population-weighted disability prevalence.','Model G equal-weights 11 conceptual indicators (disability counts as one).','Each model uses its own pooled or district 0-100 scaling; gaps across models are relative, not absolute risk changes. Raw gaps have different units for minmax versus z models.','P-values nominal; spatial dependence and multiple model comparisons not addressed here.','Coverage-corrected heat inputs; reference independently calculated from same corrected inputs.','No original files modified.','M05B COMPLETE']
report='\n\n'.join(lines); (REPORT/'M05B_INTEGRATED_HVI_AUDIT.txt').write_text(report,encoding='utf-8'); print(report)
