import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
import sys, json, numpy as np
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks
tasks=[]
sets=[(0.06,[41,42,43,44,45]),(0.08,[46,47,48,49,50]),(0.10,[52,53,54,55,56])]
for gse,mus in sets:
    for mu in mus:
        for seed in range(90000,90008):
            tasks.append(dict(seed=seed,mu=mu,a=0,kv_scale=0.5,ks_scale=2.10,g_se=gse,g_vs=2.3,
                              tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
groups={}
for r in res:
    t=r['task']; groups.setdefault((t['g_se'],t['mu']),[]).append(r)
for gse,mus in sets:
    print('gse',gse)
    for mu in mus:
        rs=groups[(gse,mu)]; hit=np.mean([r['choice']==1 for r in rs]); e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs])
        print(f" mu={mu:.0f} hit={hit:.3f} E1={e1:.2f} SST={sst:.2f}")
