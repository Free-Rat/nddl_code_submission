import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
import sys, itertools
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks, summarize
tasks=[]
# bare host: mu 18,22,26,30,35; Jp 1.7(default),1.3,1.0; gEEN factor 0.5,0.25
for Jp,gEEN in [(1.7,0.165),(1.3,0.165),(1.0,0.165),(1.7,0.0825),(1.3,0.0825)]:
    for mu in [18,22,26,30,35]:
        for seed in [90000,90001,90002,90003]:
            tasks.append(dict(seed=seed,mu=mu,a=0,with_layer=False,kv_scale=0.6,ks_scale=2.0,g_se=0.3,g_vs=2.3,
                              host_over=dict(Jp=Jp,gEEN=gEEN)))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
summarize(res)
