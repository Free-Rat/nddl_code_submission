import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys, json, numpy as np
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks
from scipy.stats import norm
tasks=[]
arousals=[0,1,2,3,3.5,4,4.5,5]
# Candidate A n=30
for a in arousals:
    for seed in range(90000,90030):
        tasks.append(dict(seed=seed,mu=44.0,a=a,kv_scale=0.5,ks_scale=2.10,g_se=0.06,g_vs=2.3,
                          tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124,cand='A'))
# calibrate a=0 for slight variants
varlist=[('A2',2.08,0.05,40,41,42,43),('A3',2.05,0.045,38,39,40,41)]
for nm,ks,gse,*mus in varlist:
    for mu in mus:
        for seed in range(90000,90008):
            tasks.append(dict(seed=seed,mu=float(mu),a=0,kv_scale=0.5,ks_scale=ks,g_se=gse,g_vs=2.3,
                              tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124,cand=nm))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
print('=== Candidate A n=30')
rows=[]
for a in arousals:
    rs=[r for r in res if r['task'].get('cand')=='A' and r['task']['a']==a]
    n=len(rs); h=sum(r['choice']==1 for r in rs)/n; e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs]); vip=np.mean([r['vip'] for r in rs]); sst_sem=np.std([r['sst'] for r in rs])/np.sqrt(n)
    eps=1/(2*n); dp=norm.ppf(np.clip(h,eps,1-eps))-norm.ppf(np.clip(1-h,eps,1-eps))
    rows.append((a,h,dp,e1,sst,vip))
    print(f" a={a:>3}: hit={h:.2f} d'={dp:5.2f} E1={e1:5.2f} SST={sst:.2f}({sst_sem:.2f}) VIP={vip:5.1f}")
for nm,ks,gse,*mus in varlist:
    print('===',nm,'ks',ks,'gse',gse)
    for mu in mus:
        rs=[r for r in res if r['task'].get('cand')==nm and r['task']['mu']==mu]
        n=len(rs); h=sum(r['choice']==1 for r in rs)/n; e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs])
        print(f" mu={mu} hit={h:.3f} E1={e1:.2f} SST={sst:.2f}")
json.dump(res, open(_os.path.join(_OUT, 'A_n30_res.json'),'w'))
