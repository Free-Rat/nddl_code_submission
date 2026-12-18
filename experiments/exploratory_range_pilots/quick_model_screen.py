import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
import os, sys, json, time, itertools
sys.path.insert(0, _os.path.join(_HERE, '..', '..'))
import multiprocessing as mp
import numpy as np

def run_one(task):
    try:
        import logging, brian2 as b2
        logging.getLogger('brian2').setLevel(logging.ERROR)
        b2.start_scope()
        import params as P
        from model import build_network
        from protocol import trial_readout
        P.runtime_config()
        prot = P.protocol_params()
        host_over = task.get('host_over', {})
        # handle Jp recompute Jm if provided
        if 'Jp' in host_over:
            jp = host_over['Jp']; fE = 0.15
            host_over = dict(host_over)
            host_over['Jm'] = 1.0 - fE*(jp-1.0)/(1.0-fE)
        # attach units to numeric host overrides
        unit_keys = {'gEEN':b2.nS,'gEEA':b2.nS,'gEIA':b2.nS,'gEIN':b2.nS,'gIE':b2.nS,'gII':b2.nS,
                     'gextE':b2.nS,'gextI':b2.nS,'gLeakE':b2.nS,'gLeakI':b2.nS,
                     'CmE':b2.nF,'CmI':b2.nF,'El':b2.mV,'Vt':b2.mV,'Vr':b2.mV,
                     'V_I':b2.mV,'V_E':b2.mV,'tau_AMPA':b2.ms,'tau_GABA':b2.ms,
                     'tau_NMDA_rise':b2.ms,'tau_NMDA_decay':b2.ms,'alpha':b2.kHz}
        host_over = {k: (v*unit_keys[k] if (k in unit_keys and isinstance(v,(int,float))) else v) for k,v in host_over.items()}
        cfg = P.host_config(
            seed=task['seed'], stim='unilateral',
            mu0=task['mu']*b2.Hz, sigma=task.get('sigma',0.0)*b2.Hz,
            stim_on=prot.stim_on, stim_off=prot.stim_off, runtime=prot.runtime,
            with_layer=task.get('with_layer',True),
            sfa_on=task.get('sfa_on',True), std_on=task.get('std_on',True),
            arousal=task['a'],
            kappa_v=P.KAPPA_V_AS_BUILT*task['kv_scale'],
            kappa_s=P.KAPPA_S_AS_BUILT*task['ks_scale'],
            g_se_scale=task['g_se'], g_vs_scale=task['g_vs']/1.5,
            u_std=task.get('u_std',None),
            tau_rec=None if task.get('tau_rec_ms') is None else task['tau_rec_ms']*b2.ms,
            tau_AHP_vip=None if task.get('tau_ahp_vip_ms') is None else task['tau_ahp_vip_ms']*b2.ms,
            dg_AHP_vip=None if task.get('dg_vip') is None else task['dg_vip']*b2.nS,
            r_bg_s=task.get('r_bg_s',6.124)*b2.Hz,
            r_bg_v=task.get('r_bg_v',0.75)*b2.Hz,
            record_spikes=False, record_layer_spikes=False,
            **host_over,
        )
        m = build_network(cfg)
        m.net.run(cfg.runtime)
        choice, rt = trial_readout(m.R1, m.R2, cfg.stim_on, window=50*b2.ms)
        def wrate(mon):
            r = mon.smooth_rate(window='flat', width=100*b2.ms); t=mon.t
            stim=(t>=cfg.stim_on)&(t<=cfg.stim_off)
            return float(np.mean(r[stim])/b2.Hz)
        out=dict(task=task, choice=int(choice), rt=None if rt is None else float(rt/b2.ms),
                 e1=wrate(m.R1), e2=wrate(m.R2))
        if task.get('with_layer',True):
            out['vip']=wrate(m.RV); out['sst']=wrate(m.RS)
        return out
    except Exception as e:
        return dict(task=task, error=f"{type(e).__name__}: {e}")

def run_tasks(tasks, nproc=8):
    t0=time.time()
    with mp.get_context('fork').Pool(nproc) as pool:
        res=pool.map(run_one, tasks)
    errs=[r for r in res if 'error' in r]
    if errs:
        print('ERR', errs[0]['error']); raise SystemExit(1)
    return res, time.time()-t0

def summarize(res):
    groups={}
    for r in res:
        t=r['task']
        key=json.dumps({k:v for k,v in t.items() if k not in ('seed','a')}, sort_keys=True)
        groups.setdefault(key,{}).setdefault(t['a'],[]).append(r)
    for key,ad in groups.items():
        parts=[]
        for a in sorted(ad):
            rs=ad[a]; n=len(rs); hit=sum(r['choice']==1 for r in rs)/n
            e1=np.mean([r['e1'] for r in rs]); sst=np.mean([r.get('sst',np.nan) for r in rs]); vip=np.mean([r.get('vip',np.nan) for r in rs])
            parts.append(f"a={a:g} hit={hit:.2f} E1={e1:.2f} SST={sst:.2f} VIP={vip:.2f}")
        print(key)
        print('   '+' | '.join(parts))
