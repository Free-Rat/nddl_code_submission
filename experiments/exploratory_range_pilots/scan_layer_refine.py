import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys, os, json, time
sys.path.insert(0, _HERE); sys.path.insert(0, _os.path.join(_HERE, '..', '..'))
import multiprocessing as mp, numpy as np

def one(args):
    kv,ks,a,seed = args
    import os, logging
    os.environ['NDDL_CODEGEN']='cython'
    logging.getLogger('brian2').setLevel(logging.ERROR)
    from layer_screen import run_layer
    vp,vpre,s,spre = run_layer(kv_scale=kv, ks_scale=ks, g_vs=2.3, tau_rec=100, arousal=a, seed=seed)
    return kv,ks,a,seed,vp,s

if __name__=='__main__':
    pairs=[]
    for kv,lo,hi in [(0.35,1.48,1.62),(0.45,1.88,2.02),(0.50,2.05,2.16),(0.55,2.25,2.38)]:
        k=lo
        while k<=hi+1e-9:
            pairs.append((kv,round(k,3))); k+=0.02
    tasks=[(kv,ks,a,seed) for kv,ks in pairs for a in [0,3.5,5] for seed in [90000,90001,90002]]
    t0=time.time()
    with mp.get_context('fork').Pool(8) as pool:
        res=pool.map(one,tasks)
    d={}
    for kv,ks,a,seed,vip,sst in res:
        d.setdefault((kv,ks),{}).setdefault(a,[]).append((vip,sst))
    out=[]
    for (kv,ks),ad in d.items():
        s0=np.mean([x[1] for x in ad[0]]); sp=np.mean([x[1] for x in ad[3.5]]); s5=np.mean([x[1] for x in ad[5]])
        v0=np.mean([x[0] for x in ad[0]]); vp=np.mean([x[0] for x in ad[3.5]]); v5=np.mean([x[0] for x in ad[5]])
        dip=100*(1-sp/s0); reb=100*(s5/s0-1); rng=100*(max(s0,sp,s5)-min(s0,sp,s5))/s0
        if sp<s0 and sp<s5 and dip>=1:
            out.append((rng,dip,reb,kv,ks,s0,sp,s5,v0,vp,v5))
    out.sort()
    for c in out[:30]:
        print(f"range={c[0]:4.1f}% dip={c[1]:4.1f}% reb={c[2]:+5.1f}% kv={c[3]:.2f} ks={c[4]:.2f} SST {c[5]:.2f}->{c[6]:.2f}->{c[7]:.2f} VIP {c[8]:.1f}->{c[9]:.1f}->{c[10]:.1f}")
    json.dump(out, open(_os.path.join(_OUT, 'scan_layer_refine_out.json'),'w'))
    print('time',time.time()-t0)
