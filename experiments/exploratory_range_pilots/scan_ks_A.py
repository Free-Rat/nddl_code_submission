import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys, json, numpy as np
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks
from scipy.stats import norm
tasks=[]
for ks in [2.00,2.03,2.06]:
    for a in [0,2,3,3.5,4,5]:
        for seed in range(90000,90025):
            tasks.append(dict(seed=seed,mu=45.0,a=a,kv_scale=0.5,ks_scale=ks,g_se=0.06,g_vs=2.3,
                              tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124,ks=ks))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
for ks in [2.00,2.03,2.06]:
    print('=== ks',ks,'kv=0.5 gse=0.06 mu=45')
    for a in [0,2,3,3.5,4,5]:
        rs=[r for r in res if r['task']['ks']==ks and r['task']['a']==a]
        n=len(rs); h=sum(r['choice']==1 for r in rs)/n; e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs]); vip=np.mean([r['vip'] for r in rs])
        eps=1/(2*n); dp=norm.ppf(np.clip(h,eps,1-eps))-norm.ppf(np.clip(1-h,eps,1-eps))
        print(f" a={a:>3}: hit={h:.2f} d'={dp:5.2f} E1={e1:5.2f} SST={sst:.2f} VIP={vip:5.1f}")
json.dump(res, open(_os.path.join(_OUT, 'scan_ks_A_res.json'),'w'))
