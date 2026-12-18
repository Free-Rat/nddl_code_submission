import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys
sys.path.insert(0, _HERE)
from quick_model_screen import run_tasks, summarize
tasks=[]
sets=[(0.03,[32,34,36,38]),(0.05,[38,40,42,44]),(0.08,[44,46,48,50])]
for gse,mus in sets:
    for mu in mus:
        for a in [0,3.5,5]:
            for seed in [90000,90001,90002,90003]:
                tasks.append(dict(seed=seed,mu=mu,a=a,kv_scale=0.4,ks_scale=1.75,g_se=gse,g_vs=2.3,
                                  tau_rec_ms=100.0,dg_vip=1.3,r_bg_s=6.124,readout=50))
res,dt=run_tasks(tasks,nproc=8)
print('time',dt)
# compact print grouped by gse/mu
import numpy as np, json
groups={}
for r in res:
    t=r['task']; groups.setdefault((t['g_se'],t['mu']),{}).setdefault(t['a'],[]).append(r)
for key in sorted(groups):
    ad=groups[key]
    parts=[]
    for a in [0,3.5,5]:
        rs=ad[a]; n=len(rs); hit=np.mean([r['choice']==1 for r in rs]); e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r['sst'] for r in rs]); vip=np.mean([r['vip'] for r in rs])
        parts.append(f"{a:g}:h={hit:.2f},E1={e1:.2f},S={sst:.2f},V={vip:.1f}")
    print(f"gse={key[0]:.2f} mu={key[1]:2d} | "+" | ".join(parts))
json.dump(res, open(_os.path.join(_OUT, 'target_screen_res.json'),'w'))
