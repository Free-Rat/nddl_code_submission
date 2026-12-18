import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys, json, numpy as np
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks
from scipy.stats import norm
tasks=[]
cands=[('A45',0.5,2.10,0.06,45.0),('D09',0.45,1.92,0.09,55.7)]
for nm,kv,ks,gse,mu in cands:
    for a in [0,3.5,5]:
        for seed in range(90000,90050):
            tasks.append(dict(seed=seed,mu=mu,a=a,kv_scale=kv,ks_scale=ks,g_se=gse,g_vs=2.3,
                              tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124,cand=nm))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
for nm,kv,ks,gse,mu in cands:
    print('===',nm,'kv',kv,'ks',ks,'gse',gse,'mu',mu)
    for a in [0,3.5,5]:
        rs=[r for r in res if r['task'].get('cand')==nm and r['task']['a']==a]
        n=len(rs); h=sum(r['choice']==1 for r in rs)/n; e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs]); vip=np.mean([r['vip'] for r in rs]); sstsem=np.std([r['sst'] for r in rs])/np.sqrt(n)
        eps=1/(2*n); dp=norm.ppf(np.clip(h,eps,1-eps))-norm.ppf(np.clip(1-h,eps,1-eps))
        print(f" a={a:>3}: hit={h:.3f} d'={dp:5.2f} E1={e1:5.2f} SST={sst:.2f}({sstsem:.2f}) VIP={vip:5.1f} hits={sum(r['choice']==1 for r in rs)}/{n}")
json.dump(res, open(_os.path.join(_OUT, 'compare_AF_res.json'),'w'))
