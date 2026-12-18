import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
import sys, os, json, time
sys.path.insert(0, _os.path.join(_HERE, '..', '..'))
import numpy as np
import brian2 as b2
b2.prefs.codegen.target = os.environ.get('NDDL_CODEGEN','cython')
import params as P
from model import make_vip_group, make_sst_group

def run_layer(kv_scale=0.6, ks_scale=2.0, g_vs=2.3, g_se=0.3,
              r_bg_s=6.124, r_bg_v=0.75, dg_vip=1.3, tau_rec=100,
              u=0.55, arousal=0.0, seed=1, t_end=5000, t_on=2000, t_off=3500,
              std_on=True, sfa_on=True):
    b2.start_scope()
    b2.seed(seed)
    b2.defaultclock.dt = 0.1*b2.ms
    lpar = P.layer_params()
    popVIP = make_vip_group(sfa_on=sfa_on, dg=dg_vip*b2.nS, name="popVIP")
    popSST = make_sst_group(name="popSST")
    popVIP.I_input = (P.KAPPA_V_AS_BUILT*kv_scale*arousal)
    popSST.I_input = (P.KAPPA_S_AS_BUILT*ks_scale*arousal)
    if std_on:
        C_VS = b2.Synapses(popVIP, popSST,
            model="""w : siemens (constant)
                     u : 1 (constant)
                     tau_rec : second (constant)
                     dd/dt = (1-d)/tau_rec : 1 (clock-driven)""",
            on_pre="s_GABA_post += w*d; d -= u*d",
            delay=0.5*b2.ms, method='euler', name='C_VS')
        C_VS.connect(p=lpar.p_con_vs)
        C_VS.w = (1.5*b2.nS)*(g_vs/1.5)
        C_VS.u = u
        C_VS.tau_rec = tau_rec*b2.ms
        C_VS.d = 1.0
    else:
        C_VS = b2.Synapses(popVIP, popSST, model='w : siemens',
                           on_pre='s_GABA_post += w', delay=0.5*b2.ms,
                           method='euler', name='C_VS')
        C_VS.connect(p=lpar.p_con_vs)
        C_VS.w = (1.5*b2.nS)*(g_vs/1.5)
    bgV = b2.PoissonInput(popVIP, 's_bg', 100, r_bg_v*b2.Hz, 2.0*b2.nS)
    bgS = b2.PoissonInput(popSST, 's_bg', 100, r_bg_s*b2.Hz, 2.0*b2.nS)
    RV = b2.PopulationRateMonitor(popVIP, name='RV')
    RS = b2.PopulationRateMonitor(popSST, name='RS')
    net = b2.Network(popVIP, popSST, C_VS, bgV, bgS, RV, RS)
    net.run(t_end*b2.ms)
    def wrate(mon):
        r = np.asarray(mon.smooth_rate(window='flat', width=100*b2.ms)/b2.Hz)
        t = np.asarray(mon.t/b2.ms)
        m = (t>=t_on+100) & (t<=t_off)
        return float(np.mean(r[m])), float(np.mean(r[(t>=200)&(t<t_on)]))
    vip_stim, vip_pre = wrate(RV)
    sst_stim, sst_pre = wrate(RS)
    return vip_stim, vip_pre, sst_stim, sst_pre

if __name__ == '__main__':
    t0=time.time()
    for a in [0,2,3.5,5]:
        print(a, run_layer(arousal=a))
    print('time', time.time()-t0)
