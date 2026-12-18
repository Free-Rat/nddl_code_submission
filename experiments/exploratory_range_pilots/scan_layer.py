import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_OUT = _os.path.join(_HERE, '..', '..', 'results', 'exploratory_range_pilots_rerun')
_os.makedirs(_OUT, exist_ok=True)
import sys, os, json, itertools, time
sys.path.insert(0, _HERE)
sys.path.insert(0, _os.path.join(_HERE, '..', '..'))
import multiprocessing as mp
import numpy as np

def task(args):
    kv, ks, gv, tr, arousal = args
    import os, logging
    os.environ['NDDL_CODEGEN']='cython'
    logging.getLogger('brian2').setLevel(logging.ERROR)
    from layer_screen import run_layer
    vip, vip_pre, sst, sst_pre = run_layer(kv_scale=kv, ks_scale=ks, g_vs=gv, tau_rec=tr, arousal=arousal, seed=1234)
    return dict(kv=kv, ks=ks, gv=gv, tr=tr, a=arousal, vip=vip, sst=sst)

if __name__=='__main__':
    kvs=[0.3,0.4,0.5,0.6,0.8,1.0]
    kss=[1.5,1.75,2.0,2.25,2.5,2.75,3.0]
    arousals=[0,3.5,5]
    tasks=[(kv,ks,2.3,100.0,a) for kv in kvs for ks in kss for a in arousals]
    t0=time.time()
    with mp.get_context('fork').Pool(8) as pool:
        res=pool.map(task, tasks)
    out={}
    for r in res:
        key=(r['kv'],r['ks'])
        out.setdefault(str(key),{})[r['a']]=(r['vip'],r['sst'])
    # print sorted compact
    for kv in kvs:
        for ks in kss:
            d=out[str((kv,ks))]
            s0=d[0][1]; sp=d[3.5][1]; s5=d[5][1]
            dip=100*(1-sp/s0); rebound=100*(s5/s0-1)
            v0=d[0][0]; vp=d[3.5][0]; v5=d[5][0]
            flag='<<<' if (sp < s0 and sp < s5 and dip>2 and abs(rebound)<20) else ''
            print(f"kv={kv:.2f} ks={ks:.2f} | SST {s0:.2f}->{sp:.2f}->{s5:.2f} dip={dip:4.1f}% reb={rebound:+5.1f}% range={(max(s0,sp,s5)-min(s0,sp,s5))/s0*100:4.1f}% | VIP {v0:.1f}->{vp:.1f}->{v5:.1f} {flag}")
    json.dump(out, open(_os.path.join(_OUT, 'scan_layer_out.json'),'w'), indent=1)
    print('time',time.time()-t0)
