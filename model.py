"""Network builder: Wang (2002) decision network (+ VIP/SST layer, Phase III).

The host is the Brian2 `frompapers.Wang_2002` example (Wimmer & Stimberg),
refactored from a flat script into a parameterized builder. The equations,
parameters, wiring, and the NMDA summed-variable trick are VERBATIM from
the example — see ../wang2002-brian2/Wang_2002.py (the untouched reference).

Mechanism flags (`sfa_on`, `std_on`, `with_layer`) define the bake-off arms.
The graft adds only ordinary Synapses objects plus a dormant SST->E state in
the host E equations (zero-initialized, so host-only behaviour is unchanged).

Known simplification (declared, PARAMETERS.md §12 #6): the VIP population is
homogeneous — the measured 60/30/10 firing-pattern census is NOT yet drawn
per cell. Planned for the Phase-IV sensitivity band; the prelim run uses the
validated homogeneous configuration.
"""
from types import SimpleNamespace

import numpy as np
import brian2 as b2

import params as P


def layer_ns():
    """Namespace of layer (VIP/SST) names for the equation strings.
    All values from params.vip_params/sst_params/layer_params (measured;
    see ../PARAMETERS.md §1-§4). GABA reversal from Xu 2013
    (measured E_IPSC = -76.1 mV)."""
    v, s, l = P.vip_params(), P.sst_params(), P.layer_params()
    return dict(
        VL_v=v.V_L, Vth_v=v.V_th,
        Vr_v=v.V_th - 5 * b2.mV,       # [Asm] reset 5 mV below threshold; not measured
        Cm_v=v.C_m,
        gL_v=v.g_L, EAHP_v=v.E_AHP, tauAHP_v=v.tau_AHP, ref_v=v.refractory,
        VL_s=s.V_L, Vth_s=s.V_th,
        Vr_s=s.V_th - 5 * b2.mV,       # [Asm] reset 5 mV below threshold; not measured
        Cm_s=s.C_m,
        gL_s=s.g_L, EAHP_s=s.E_AHP, tauAHP_s=s.tau_AHP, ref_s=s.refractory,
        VI_layer=-76 * b2.mV,          # [Txt] Xu 2013: measured E_IPSC
        VE_layer=0 * b2.mV,            # [Asm] excitatory reversal
        tauAMPA_layer=2 * b2.ms,       # [Asm] host AMPA time constant
        tauGABA_vs=l.tau_GABA_vs,      # [Txt] 18 ms (Pi et al.)
        tauGABA_se=l.tau_GABA_se,      # [Txt] 11.1 ms (Xu et al.)
        u_std=l.u_std, tau_rec=l.tau_rec,
    )


def make_vip_group(n_cells=None, sfa_on=True, dg=None, tau_AHP=None,
                   name="popVIP"):
    """VIP population (conductance-based LIF + per-spike AHP, ref 55).
    sfa_on=False sets dg_cell=0 for all cells: a counterfactual
    no-adaptation condition for the bake-off (the AHP is measured to
    exist; OFF is mechanism isolation, not a biological claim).
    dg overrides dg_AHP (exp3 sweeps the conversion band). `tau_AHP`
    overrides the duration-as-decay-constant assumption for sensitivity runs."""
    ns = layer_ns()
    if tau_AHP is not None:
        ns["tauAHP_v"] = tau_AHP
    v = P.vip_params()
    n = v.n if n_cells is None else n_cells
    eqs = """
       dV/dt = (- gL_v * (V - VL_v) - s_AHP * (V - EAHP_v) - I_GABA - I_bg + I_input) / Cm_v : volt (unless refractory)
       ds_AHP/dt = - s_AHP / tauAHP_v : siemens
       I_GABA = s_GABA * (V - VI_layer) : amp
       ds_GABA/dt = - s_GABA / tauGABA_vs : siemens
       I_bg = s_bg * (V - VE_layer) : amp
       ds_bg/dt = - s_bg / tauAMPA_layer : siemens
       I_input : amp
       dg_cell : siemens (constant)
    """
    g = b2.NeuronGroup(n, model=eqs, threshold="V > Vth_v",
                       reset="V = Vr_v; s_AHP += dg_cell",
                       refractory=v.refractory, method="euler",
                       name=name, namespace=ns)
    if sfa_on:
        g.dg_cell = v.dg_AHP if dg is None else dg
    else:
        g.dg_cell = 0 * b2.nS
    g.V = v.V_L
    return g


def make_sst_group(n_cells=None, dg=None, name="popSST"):
    """SST population (L2/3 Martinotti, Xu 2013; AHP always on — measured).
    dg overrides dg_AHP (exp3 sweeps the conversion band)."""
    ns = layer_ns()
    s = P.sst_params()
    n = s.n if n_cells is None else n_cells
    eqs = """
       dV/dt = (- gL_s * (V - VL_s) - s_AHP * (V - EAHP_s) - I_GABA - I_bg + I_input) / Cm_s : volt (unless refractory)
       ds_AHP/dt = - s_AHP / tauAHP_s : siemens
       I_GABA = s_GABA * (V - VI_layer) : amp
       ds_GABA/dt = - s_GABA / tauGABA_vs : siemens
       I_bg = s_bg * (V - VE_layer) : amp
       ds_bg/dt = - s_bg / tauAMPA_layer : siemens
       I_input : amp
       dg_cell : siemens (constant)
    """
    g = b2.NeuronGroup(n, model=eqs, threshold="V > Vth_s",
                       reset="V = Vr_s; s_AHP += dg_cell",
                       refractory=s.refractory, method="euler",
                       name=name, namespace=ns)
    g.dg_cell = s.dg_AHP if dg is None else dg   # measured AHP, always on
    g.V = s.V_L
    return g


def build_network(cfg):
    """Build the Wang 2002 network for one experiment.

    cfg fields (defaults from params.host_config()):
        dt, seed, stim ("coherence" | "unilateral"), coh, sigma, mu0, mu1,
        stim_interval, stim_on, stim_off, runtime,
        sfa_on, std_on, with_layer, arousal, kappa_v, kappa_s
        record_spikes (bool): record selective-pool rasters (exp1) or just
            counts (benchmark).

    Returns SimpleNamespace(net, popE, popI, popE1, popE2, monitors...)
    """
    b2.defaultclock.dt = cfg.dt
    b2.seed(cfg.seed)

    # unpack (names identical to the reference example)

    # ---- unpack (names identical to the reference example) ----
    NE, NI, subN = cfg.NE, cfg.NI, cfg.subN
    El, Vt, Vr = cfg.El, cfg.Vt, cfg.Vr
    CmE, CmI, gLeakE, gLeakI = cfg.CmE, cfg.CmI, cfg.gLeakE, cfg.gLeakI
    refE, refI = cfg.refE, cfg.refI
    V_E, V_I = cfg.V_E, cfg.V_I
    tau_AMPA, tau_GABA = cfg.tau_AMPA, cfg.tau_GABA
    tau_NMDA_rise, tau_NMDA_decay = cfg.tau_NMDA_rise, cfg.tau_NMDA_decay
    alpha, C = cfg.alpha, cfg.C
    gextE, gextI = cfg.gextE, cfg.gextI
    gEEA, gEIA, gEEN, gEIN = cfg.gEEA, cfg.gEIA, cfg.gEEN, cfg.gEIN
    gIE, gII = cfg.gIE, cfg.gII
    Jp, Jm = cfg.Jp, cfg.Jm
    sigma, mu0, mu1 = cfg.sigma, cfg.mu0, cfg.mu1
    coh = cfg.coh
    stim_interval, stim_on, stim_off = (cfg.stim_interval, cfg.stim_on,
                                        cfg.stim_off)
    N_ext, rate_ext_E, rate_ext_I = cfg.N_ext, cfg.rate_ext_E, cfg.rate_ext_I

    # Explicit resolution namespace: Brian2 resolves equation identifiers in
    # the frame that calls run(), which is outside this function — so we
    # pass the namespace explicitly (includes the units used in strings).
    ns = dict(locals())
    ns.update(mvolt=b2.mvolt, mmole=b2.mmole)
    ns.update(layer_ns())  # dormant-but-resolvable layer names (see eqsE)

    # ---- neuron equations (verbatim from the example) ----
    eqsE = """
       label : integer (constant)  # label for decision encoding populations
       dV/dt = (- gLeakE * (V - El) - I_AMPA - I_NMDA - I_GABA - I_GABA_sst - I_AMPA_ext + I_input) / CmE : volt (unless refractory)

       I_AMPA = s_AMPA * (V - V_E) : amp
       ds_AMPA / dt = - s_AMPA / tau_AMPA : siemens

       I_NMDA = gEEN * s_NMDA_tot * (V - V_E) / ( 1 + exp(-0.062 * V/mvolt) * (C/mmole / 3.57) ) : amp
       s_NMDA_tot : 1

       I_GABA = s_GABA * (V - V_I) : amp
       ds_GABA / dt = - s_GABA / tau_GABA : siemens

       # dormant unless the SST layer is grafted (Phase III): state stays 0,
       # adds zero current — additive, no host parameter touched. Synapse
       # kinetics measured (Xu 2013: tau 11.1 ms, E_IPSC -76 mV).
       I_GABA_sst = s_GABA_sst * (V - VI_layer) : amp
       ds_GABA_sst / dt = - s_GABA_sst / tauGABA_se : siemens

       I_AMPA_ext = s_AMPA_ext * (V - V_E) : amp
       ds_AMPA_ext / dt = - s_AMPA_ext / tau_AMPA : siemens

       I_input : amp

       ds_NMDA / dt = - s_NMDA / tau_NMDA_decay + alpha * x * (1 - s_NMDA) : 1
       dx / dt = - x / tau_NMDA_rise : 1
    """

    eqsI = """
       dV/dt = (- gLeakI * (V - El) - I_AMPA - I_NMDA - I_GABA - I_AMPA_ext) / CmI : volt (unless refractory)

       I_AMPA = s_AMPA * (V - V_E) : amp
       ds_AMPA / dt = - s_AMPA / tau_AMPA : siemens

       I_NMDA = gEIN * s_NMDA_tot * (V - V_E) / ( 1 + exp(-0.062 * V/mvolt) * (C/mmole / 3.57) ): amp
       s_NMDA_tot : 1

       I_GABA = s_GABA * (V - V_I) : amp
       ds_GABA / dt = - s_GABA / tau_GABA : siemens

       I_AMPA_ext = s_AMPA_ext * (V - V_E) : amp
       ds_AMPA_ext / dt = - s_AMPA_ext / tau_AMPA : siemens
    """

    # ---- populations ----
    popE = b2.NeuronGroup(NE, model=eqsE, threshold="V > Vt", reset="V = Vr",
                          refractory=refE, method="euler", name="popE",
                          namespace=ns)
    popI = b2.NeuronGroup(NI, model=eqsI, threshold="V > Vt", reset="V = Vr",
                          refractory=refI, method="euler", name="popI",
                          namespace=ns)
    popE1 = popE[:subN]
    popE2 = popE[subN:2 * subN]
    popE3 = popE[2 * subN:]
    popE1.label = 0
    popE2.label = 1
    popE3.label = 2

    # ---- recurrent synapses (verbatim structure from the example) ----
    # E -> E AMPA (all-to-all, Jp/Jm footprint, 0.5 ms delay)
    C_EE_AMPA = b2.Synapses(popE, popE, "w : siemens", on_pre="s_AMPA += w",
                            delay=0.5 * b2.ms, method="euler", name="C_EE_AMPA")
    C_EE_AMPA.connect()
    C_EE_AMPA.w[:] = gEEA
    C_EE_AMPA.w["label_pre == label_post and label_pre < 2"] = gEEA * Jp
    C_EE_AMPA.w["label_pre != label_post and label_post < 2"] = gEEA * Jm

    # E -> I AMPA
    C_EI_AMPA = b2.Synapses(popE, popI, on_pre="s_AMPA += gEIA", delay=0.5 * b2.ms,
                            method="euler", name="C_EI_AMPA", namespace=ns)
    C_EI_AMPA.connect()

    # E -> E NMDA via summed variables (the efficiency trick — do not modify)
    C_EE_NMDA = b2.Synapses(popE, popE, on_pre="x_pre += 1", delay=0.5 * b2.ms,
                            method="euler", name="C_EE_NMDA")
    C_EE_NMDA.connect(j="i")

    NMDA_sum_group = b2.NeuronGroup(3, "s : 1", name="NMDA_sum_group")
    NMDA_sum = b2.Synapses(popE, NMDA_sum_group, "s_post = s_NMDA_pre : 1 (summed)",
                           name="NMDA_sum")
    NMDA_sum.connect(j="label_pre")

    NMDA_set_total_E = b2.Synapses(NMDA_sum_group, popE,
                                   """w : 1 (constant)
                                      s_NMDA_tot_post = w*s_pre : 1 (summed)""",
                                   name="NMDA_set_total_E")
    NMDA_set_total_E.connect()
    NMDA_set_total_E.w = 1
    NMDA_set_total_E.w["i == label_post and label_post < 2"] = Jp
    NMDA_set_total_E.w["i != label_post and label_post < 2"] = Jm

    NMDA_set_total_I = b2.Synapses(NMDA_sum_group, popI,
                                   """s_NMDA_tot_post = s_pre : 1 (summed)""",
                                   name="NMDA_set_total_I")
    NMDA_set_total_I.connect()

    # I -> E and I -> I GABA
    C_IE = b2.Synapses(popI, popE, on_pre="s_GABA += gIE", delay=0.5 * b2.ms,
                       method="euler", name="C_IE", namespace=ns)
    C_IE.connect()
    C_II = b2.Synapses(popI, popI, on_pre="s_GABA += gII", delay=0.5 * b2.ms,
                       method="euler", name="C_II", namespace=ns)
    C_II.connect()

    # ---- external background (Poisson bombardment) ----
    extinputE = b2.PoissonInput(popE, "s_AMPA_ext", N_ext, rate_ext_E, gextE)
    extinputI = b2.PoissonInput(popI, "s_AMPA_ext", N_ext, rate_ext_I, gextI)

    # ---- stimulus ----
    # The example drives the stimulus via run_regularly (rates redrawn every
    # 50 ms with Gaussian noise). That mechanism resolves identifiers in the
    # run() frame, which does not survive the refactor into a builder
    # function. Equivalent implementation: precompute the per-bin rates in
    # numpy (same distribution, same gating semantics, seeded -> more
    # reproducible) and drive the Poisson groups via a TimedArray.
    nbins = int(round(float(cfg.runtime / cfg.stim_interval)))
    bin_t = np.arange(nbins) * cfg.stim_interval
    gate = ((bin_t > cfg.stim_on) & (bin_t < cfg.stim_off)).astype(float)
    rng = np.random.default_rng(cfg.seed)
    if cfg.stim == "coherence":
        # Wang's 2AFC task: +coh to pool 1, -coh to pool 2 (example verbatim)
        rates1 = gate * (cfg.mu0 + cfg.coh / 100.0 * cfg.mu1
                         + cfg.sigma * rng.standard_normal(nbins))
        rates2 = gate * (cfg.mu0 - cfg.coh / 100.0 * cfg.mu1
                         + cfg.sigma * rng.standard_normal(nbins))
    elif cfg.stim == "unilateral":
        # paper-1 protocol (Phase II): stimulus to pool 1 only; strength mu0.
        # NOTE: mu0 here is a Poisson *rate* (Hz), to be calibrated in Phase II
        # to give intermediate performance (the rate model's mu0 is a current).
        rates1 = gate * (cfg.mu0 + cfg.sigma * rng.standard_normal(nbins))
        rates2 = np.zeros(nbins) * b2.Hz  # units matter: PoissonGroup needs Hz
    else:
        raise ValueError(f"unknown stim mode: {cfg.stim}")
    ta1 = b2.TimedArray(rates1, dt=cfg.stim_interval)
    ta2 = b2.TimedArray(rates2, dt=cfg.stim_interval)

    stiminputE1 = b2.PoissonGroup(subN, rates="ta1(t)",
                                  namespace={"ta1": ta1}, name="stiminputE1")
    stiminputE2 = b2.PoissonGroup(subN, rates="ta2(t)",
                                  namespace={"ta2": ta2}, name="stiminputE2")

    C_stimE1 = b2.Synapses(stiminputE1, popE1, on_pre="s_AMPA_ext += gextE",
                           name="C_stimE1", namespace=ns)
    C_stimE1.connect(j="i")
    C_stimE2 = b2.Synapses(stiminputE2, popE2, on_pre="s_AMPA_ext += gextE",
                           name="C_stimE2", namespace=ns)
    C_stimE2.connect(j="i")

    # ---- the graft: VIP/SST layer (Phase III) ----
    # Everything measured (PARAMETERS.md §1-§4); the only
    # free scalars are kappa_V/kappa_S (cfg) and g_unit_vs (declared band).
    layer_objs = []
    if cfg.with_layer:
        lpar = P.layer_params()
        popVIP = make_vip_group(
            sfa_on=cfg.sfa_on,
            dg=getattr(cfg, "dg_AHP_vip", None),
            tau_AHP=getattr(cfg, "tau_AHP_vip", None),
            name="popVIP")
        popSST = make_sst_group(name="popSST")
        popVIP.I_input = (cfg.kappa_v * cfg.arousal
                          + getattr(cfg, "tonic_vip", 0.0 * b2.pA))
        popSST.I_input = (cfg.kappa_s * cfg.arousal
                          + getattr(cfg, "tonic_sst", 0.0 * b2.pA))
        layer_objs += [popVIP, popSST]

        # VIP -> SST (GABA, tau 18 ms; P_con 62.5%; TM depression if std_on)
        if cfg.std_on:
            C_VS = b2.Synapses(
                popVIP, popSST,
                model="""w : siemens (constant)
                         u : 1 (constant)
                         tau_rec : second (constant)
                         dd/dt = (1 - d) / tau_rec : 1 (clock-driven)""",
                on_pre="""s_GABA_post += w * d
                          d -= u * d""",
                delay=0.5 * b2.ms, method="euler", name="C_VS", namespace=ns)
            C_VS.connect(p=lpar.p_con_vs)
            C_VS.w = cfg.g_unit_vs * getattr(cfg, "g_vs_scale", 1.0)
            # None -> the measured fast-STD defaults; explicit values are
            # declared slow-STD / sensitivity arms, not the default model.
            C_VS.u = (lpar.u_std if getattr(cfg, "u_std", None) is None
                      else cfg.u_std)
            C_VS.tau_rec = (lpar.tau_rec if getattr(cfg, "tau_rec", None) is None
                            else cfg.tau_rec)
            C_VS.d = 1.0
        else:
            C_VS = b2.Synapses(popVIP, popSST, model="w : siemens",
                               on_pre="s_GABA_post += w",
                               delay=0.5 * b2.ms, method="euler",
                               name="C_VS", namespace=ns)
            C_VS.connect(p=lpar.p_con_vs)
            C_VS.w = cfg.g_unit_vs * getattr(cfg, "g_vs_scale", 1.0)
        layer_objs.append(C_VS)

        # SST -> E (GABA, tau 11.1 ms, 1.31 nS, P_con 63% — Xu 2013,
        # cross-checked vs Pfeffer charge; dormant host state does the rest).
        # Target set [Asm], declared (PARAMETERS.md §17):
        #   "selective" (default, all runs up to E26): E1 and E2 only — the
        #       480 selective cells; the 1120 non-selective E cells and the
        #       I pool receive NO SST inhibition.  Inherited from paper-1's
        #       rate model (which has no non-selective population), but in
        #       the spiking host it inhibits the selective pools relative to
        #       the rest of the network.
        #   "all_E": every E cell (selective + non-selective).  Biologically
        #       SST->PC connectivity is not stimulus-selective.
        sst_target = getattr(cfg, "sst_target", "selective")
        if sst_target == "selective":
            sst_targets = ((popE1, "C_S1"), (popE2, "C_S2"))
        elif sst_target == "all_E":
            sst_targets = ((popE1, "C_S1"), (popE2, "C_S2"), (popE3, "C_S3"))
        else:
            raise ValueError(f"unknown sst_target {sst_target!r}")
        for tgt, nm in sst_targets:
            C_S = b2.Synapses(popSST, tgt, model="w : siemens",
                              on_pre="s_GABA_sst_post += w",
                              delay=0.5 * b2.ms, method="euler",
                              name=nm, namespace=ns)
            C_S.connect(p=lpar.p_con_se)
            C_S.w = lpar.g_unit_se * getattr(cfg, "g_se_scale", 1.0)
            layer_objs.append(C_S)

        # background bombardment (spontaneous anchors; rates calibrated)
        bgV = b2.PoissonInput(popVIP, "s_bg", cfg.n_bg, cfg.r_bg_v, cfg.g_bg)
        bgS = b2.PoissonInput(popSST, "s_bg", cfg.n_bg, cfg.r_bg_s, cfg.g_bg)
        layer_objs += [bgV, bgS]

    # ---- initial conditions (example verbatim) ----
    popE.s_NMDA_tot = tau_NMDA_decay * 10 * b2.Hz * 0.2
    popI.s_NMDA_tot = tau_NMDA_decay * 10 * b2.Hz * 0.2
    popE.V = Vt - 2 * b2.mV
    popI.V = Vt - 2 * b2.mV

    # ---- monitors ----
    rec = getattr(cfg, "record_spikes", False)
    SME1 = b2.SpikeMonitor(popE1, record=rec, name="SME1")
    SME2 = b2.SpikeMonitor(popE2, record=rec, name="SME2")
    SME_all = b2.SpikeMonitor(popE, record=False, name="SME_all")   # counts only
    SMI_all = b2.SpikeMonitor(popI, record=False, name="SMI_all")   # counts only
    R1 = b2.PopulationRateMonitor(popE1, name="R1")
    R2 = b2.PopulationRateMonitor(popE2, name="R2")
    mons = [SME1, SME2, SME_all, SMI_all, R1, R2]
    if cfg.with_layer:
        # Layer spike monitors: counts by default; set record_layer_spikes to
        # keep per-cell spike indices (needed to ask "how many VIP cells fire",
        # not just "how many spikes"). The populations are small (39/57).
        layer_rec = getattr(cfg, "record_layer_spikes", False)
        RV = b2.PopulationRateMonitor(popVIP, name="RV")
        RS = b2.PopulationRateMonitor(popSST, name="RS")
        SMV = b2.SpikeMonitor(popVIP, record=layer_rec, name="SMV")
        SMS = b2.SpikeMonitor(popSST, record=layer_rec, name="SMS")
        mons += [RV, RS, SMV, SMS]
        # SST conductance actually arriving at the decision pools (the causal
        # variable; the SST population rate is only a proxy for it because
        # SST->E wiring is random and SST rates are heterogeneous across
        # cells).  A fixed sample of every 10th cell (24 per pool), 1 ms.
        if getattr(cfg, "record_sst_input", False):
            GS1 = b2.StateMonitor(popE1, "s_GABA_sst",
                                  record=np.arange(0, len(popE1), 10),
                                  dt=1 * b2.ms, name="GS1")
            GS2 = b2.StateMonitor(popE2, "s_GABA_sst",
                                  record=np.arange(0, len(popE2), 10),
                                  dt=1 * b2.ms, name="GS2")
            mons += [GS1, GS2]

    net = b2.Network(popE, popI,
                     C_EE_AMPA, C_EI_AMPA, C_EE_NMDA, NMDA_sum_group,
                     NMDA_sum, NMDA_set_total_E, NMDA_set_total_I,
                     C_IE, C_II, extinputE, extinputI,
                     stiminputE1, stiminputE2, C_stimE1, C_stimE2,
                     *layer_objs, *mons)

    out = SimpleNamespace(net=net, popE=popE, popI=popI, popE1=popE1,
                          popE2=popE2, popE3=popE3, cfg=cfg,
                          SME1=SME1, SME2=SME2, SME_all=SME_all,
                          SMI_all=SMI_all, R1=R1, R2=R2)
    if cfg.with_layer:
        out.popVIP = popVIP
        out.popSST = popSST
        out.RV = RV
        out.RS = RS
        out.SMV = SMV
        out.SMS = SMS
        if getattr(cfg, "record_sst_input", False):
            out.GS1 = GS1
            out.GS2 = GS2
    return out
