"""CEEW 2025 heat-risk comparison; exploratory, not outcome validation.
Source: Annexure 1, PDF pages 43–44 (one-based), transcribed numerical table.
No original inputs overwritten. Run from any directory after saving under audit scripts.
"""
from pathlib import Path
from io import StringIO
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
AUD=ROOT/'manuscript_audit/07_external_validation'
OUT=AUD/'results'; FIG=AUD/'figures'; REP=AUD/'reports'
for p in (OUT,FIG,REP): p.mkdir(parents=True,exist_ok=True)
source='https://www.ceew.in/sites/default/files/annexure-1-state-wise-handbooks-of-heat-risk.pdf'
# Published values in order of intra-state rank, not inferred from the map.
text='''ceew_district,ceew_risk
Jagitial,0.886129632
Karimnagar,0.871888737
Nizamabad,0.869406228
Medak,0.86449094
Sangareddy,0.852606011
Adilabad,0.850566865
Peddapalli,0.849280815
Nirmal,0.848553429
Rajanna Sircilla,0.843227858
Mahabubnagar,0.832973412
Mancherial,0.832772136
Kamareddy,0.83214539
Vikarabad,0.82789539
Ranga Reddy,0.825154815
Kumuram Bheem Asifabad,0.821715773
Hyderabad,0.808575625
Siddipet,0.805628253
Medchal Malkajgiri,0.805076531
Wanaparthy,0.804982506
Warangal Urban,0.802655082
Khammam,0.798545892
Jogulamba Gadwal,0.796735569
Jayashankar,0.794683815
Bhadradri Kothagudem,0.768957018
Nagarkurnool,0.766134622
Warangal Rural,0.762102218
Jangoan,0.758870527
Yadadri Bhuvanagiri,0.758144938
Nalgonda,0.757846518
Narayanpet,0.740306674
Suryapet,0.734117711
Mahabubabad,0.729745631
Mulugu,0.705392492'''
c=pd.read_csv(StringIO(text)); c['ceew_rank']=np.arange(1,34)
assert len(c)==33 and c.ceew_risk.is_monotonic_decreasing and c.ceew_district.is_unique
aliases={'Ranga Reddy':'Rangareddy','Kumuram Bheem Asifabad':'Kumarambheem Asifabad','Warangal Urban':'Hanumakonda','Warangal Rural':'Warangal','Jayashankar':'Jayashankar Bhupalpally','Jangoan':'Jangaon','Yadadri Bhuvanagiri':'Yadadri Bhongir'}
c['district']=c.ceew_district.replace(aliases)
c['crosswalk_note']='Name match; boundary identity not verified'
c.loc[c.ceew_district.isin(['Warangal Urban','Warangal Rural']),'crosswalk_note']='Provisional historical name mapping; boundary equivalence unverified'
c.loc[c.district.isin(['Sangareddy','Medchal Malkajgiri','Rangareddy']),'crosswalk_note']='Our unit excludes GHMC overlap; boundary mismatch'
c.loc[c.ceew_district=='Hyderabad','crosswalk_note']='Excluded: Hyderabad district is not GHMC'
c['broader_include']=c.ceew_district!='Hyderabad'
c['conservative_include']=c.broader_include & ~c.district.isin(['Sangareddy','Medchal Malkajgiri','Rangareddy','Hanumakonda','Warangal'])
c['source_url']=source;c['pdf_page']=np.where(c.ceew_rank<=5,43,44)
c.to_csv(OUT/'M08E_01_ceew_crosswalk.csv',index=False)
path=ROOT/'manuscript_audit/04_hvi_methodology/results/M05B_05_scores.csv'
s=pd.read_csv(path); result=[]; details=[]
for model, key in [('A','A_baseline'),('D','D_no_both')]:
    h=s[(s.model==key)&(s.dataset=='district')][['district','score']]
    assert len(h)==33 and h.district.is_unique and np.isfinite(h.score).all()
    assert set(h.district)-set(c.district)=={'GHMC'} and set(c.district)-set(h.district)=={'Hyderabad'}
    for subset,n in [('conservative',27),('broader',32)]:
        q=c[c[subset+'_include']].merge(h,on='district',validate='one_to_one')
        assert len(q)==n
        q['hvi_rank_subset']=q.score.rank(ascending=False,method='average')
        q['ceew_rank_subset']=q.ceew_risk.rank(ascending=False,method='average')
        q['rank_difference']=q.hvi_rank_subset-q.ceew_rank_subset
        top=lambda col:set(q.sort_values([col,'district'],ascending=[False,True]).head(10).district)
        result.append(dict(model=model,subset=subset,n=n,spearman_rho=spearmanr(q.score,q.ceew_risk).statistic,top10_overlap=len(top('score')&top('ceew_risk')),mean_abs_rank_difference=q.rank_difference.abs().mean()))
        details.append(q.assign(model=model,subset=subset))
        fig,ax=plt.subplots(figsize=(7,6));ax.scatter(q.ceew_rank_subset,q.hvi_rank_subset)
        ax.plot([1,n],[1,n],linestyle='--',linewidth=1); ax.set(xlabel='CEEW heat-risk rank (matched subset)',ylabel='Our HVI rank (matched subset)',title=f'Model {model} | {subset} comparison (n={n})');ax.invert_xaxis();ax.invert_yaxis();ax.grid(alpha=.2)
        ax.text(.03,.03,f'Spearman rho = {result[-1]["spearman_rho"]:.3f}',transform=ax.transAxes)
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(FIG/f'M08E_{model}_{subset}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
r=pd.DataFrame(result);r.to_csv(OUT/'M08E_02_summary.csv',index=False);pd.concat(details).to_csv(OUT/'M08E_03_rank_details.csv',index=False)
report='\n'.join(['M08E CEEW EXPLORATORY BENCHMARK',r.to_string(index=False),'',f'Source: {source}, PDF pages 43–44. Page 43 visually checked; page 44 transcribed from accessible text (visual verification pending).',f'HVI scores SHA256: {hashlib.sha256(path.read_bytes()).hexdigest()}','Conservative subset excludes GHMC/Hyderabad, three GHMC-modified neighboring units, and two historical Warangal units. Broader subset allows provisional district name correspondence except GHMC/Hyderabad. No exact geometry crosswalk available. Ranks recomputed within each subset.','CEEW heat risk and our HVI use different constructs, time periods, input data and weights. Descriptive convergent comparison only; no p-values, causal inference, or independent health-outcome validation. Eastern-coverage-corrected ERA5 inputs.','M08E COMPLETE; original inputs unchanged.'])
(REP/'M08E_CEEW_BENCHMARK.txt').write_text(report,encoding='utf-8');print(report)
