import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys, os, json, itertools, time
sys.path.insert(0, _HERE)
sys.path.insert(0, _os.path.join(_HERE, '..', '..'))
import multiprocessing as mp, numpy as np

def task(args):
    kv, ks, arousals = args
    import os, logging
    os.environ['NDDL_CODEGEN']='cython'
    logging.getLogger('brian2').setLevel(logging.ERROR)
    from layer_screen import run_layer
    vals={}
    for a in arousals:
        vip,vip_pre,sst,sst_pre = run_layer(kv_scale=kv, ks_scale=ks, g_vs=2.3, tau_rec=100, arousal=a, seed=4321)
        vals[a]=(vip,sst)
    return kv,ks,vals

if __name__=='__main__':
    configs=[]
    ranges={0.30:(1.25,1.65),0.35:(1.40,1.85),0.40:(1.55,2.05),0.45:(1.70,2.20),
            0.50:(1.85,2.35),0.55:(2.00,2.50),0.60:(2.15,2.70)}
    kslist=[]
    for kv,(lo,hi) in ranges.items():
        k=lo
        while k<=hi+1e-9:
            kslist.append(round(k,2)); k+=0.05
    tasks=[(kv,ks,[0,3.5,5]) for kv in ranges for ks in kslist]
    # note kslist global, filter by kv not needed but keep all; too many 7*? maybe 7* (8+9+10+10+10+10+11)=476 configs too many
    # restrict per kv
    tasks=[]
    for kv,(lo,hi) in ranges.items():
        k=lo
        while k<=hi+1e-9:
            tasks.append((kv,round(k,2),[0,3.5,5])); k+=0.05
    print('n configs',len(tasks),flush=True)
    t0=time.time()
    with mp.get_context('fork').Pool(8) as pool:
        res=pool.map(task,tasks)
    cands=[]
    for kv,ks,vals in res:
        s0=vals[0][1]; sp=vals[3.5][1]; s5=vals[5][1]
        dip=100*(1-sp/s0); reb=100*(s5/s0-1)
        rng=100*(max(s0,sp,s5)-min(s0,sp,s5))/s0
        if sp<s0 and sp<s5 and dip>=1:
            cands.append((rng,dip,reb,kv,ks,s0,sp,s5,vals[0][0],vals[3.5][0],vals[5][0]))
    cands.sort()
    print('dip>=1%, interior min; sorted by range:')
    for c in cands[:25]:
        print(f"range={c[0]:4.1f}% dip={c[1]:4.1f}% reb={c[2]:+5.1f}% kv={c[3]:.2f} ks={c[4]:.2f} SST {c[5]:.2f}->{c[6]:.2f}->{c[7]:.2f} VIP {c[8]:.1f}->{c[9]:.1f}->{c[10]:.1f}")
    json.dump(cands, open(_os.path.join(_OUT, 'scan_layer_fine_out.json'),'w'))
    print('time',time.time()-t0)
