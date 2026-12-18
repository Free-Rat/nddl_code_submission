import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
import sys, json, numpy as np
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks
tasks=[]
for sigma in [0,4,8]:
    for mu in [20,24,28,32,36]:
        for seed in [90000,90001,90002,90003,90004,90005]:
            tasks.append(dict(seed=seed,mu=mu,a=0,with_layer=False,kv_scale=0.6,ks_scale=2.0,g_se=0.3,g_vs=2.3,sigma=sigma))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
groups={}
for r in res:
    t=r['task']; groups.setdefault((t['sigma'],t['mu']),[]).append(r)
for sigma in [0,4,8]:
    print('sigma',sigma)
    for mu in [20,24,28,32,36]:
        rs=groups[(sigma,mu)]; hit=np.mean([r['choice']==1 for r in rs]); e1=np.mean([r['e1'] for r in rs])
        print(f"  mu={mu} hit={hit:.2f} E1={e1:.2f}")
