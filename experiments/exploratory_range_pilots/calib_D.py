import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
import sys, json, numpy as np
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks
tasks=[]
for gse,mus,nseed in [(0.10,[55,56,57,58,59,60],15),(0.12,[62,63,64,65,66],12)]:
    for mu in mus:
        for seed in range(90000,90000+nseed):
            tasks.append(dict(seed=seed,mu=float(mu),a=0,kv_scale=0.45,ks_scale=1.92,g_se=gse,g_vs=2.3,
                              tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
for gse,mus,nseed in [(0.10,[55,56,57,58,59,60],15),(0.12,[62,63,64,65,66],12)]:
    print('gse',gse)
    for mu in mus:
        rs=[r for r in res if r['task']['g_se']==gse and r['task']['mu']==mu]
        n=len(rs); h=sum(r['choice']==1 for r in rs)/n; e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs])
        print(f" mu={mu} hit={h:.3f} E1={e1:.2f} SST={sst:.2f}")
