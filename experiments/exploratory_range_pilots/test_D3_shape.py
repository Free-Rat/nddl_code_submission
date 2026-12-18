import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys, json, numpy as np
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks
from scipy.stats import norm
tasks=[]
arousals=[0,1,2,2.5,3,3.5,4,4.5,5]
gse=0.10; mu=59.5
for a in arousals:
    for seed in range(90000,90020):
        tasks.append(dict(seed=seed,mu=mu,a=a,kv_scale=0.45,ks_scale=1.92,g_se=gse,g_vs=2.3,
                          tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt,'gse',gse,'mu',mu)
for a in arousals:
    rs=[r for r in res if r['task']['a']==a]
    n=len(rs); h=sum(r['choice']==1 for r in rs)/n; e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs]); vip=np.mean([r['vip'] for r in rs]); sstsem=np.std([r['sst'] for r in rs])/np.sqrt(n)
    eps=1/(2*n); dp=norm.ppf(np.clip(h,eps,1-eps))-norm.ppf(np.clip(1-h,eps,1-eps))
    print(f" a={a:>3}: hit={h:.2f} d'={dp:5.2f} E1={e1:5.2f} SST={sst:.2f}({sstsem:.2f}) VIP={vip:5.1f}")
json.dump(res, open(_os.path.join(_OUT, 'D3_shape_res.json'),'w'))
