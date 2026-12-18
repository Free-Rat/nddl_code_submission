"""All model parameters, with provenance.

**Single source of truth for the numbers is `../PARAMETERS.md`** (provenance
tags [T]/[Txt]/[Fig]/[XL]/[Der]/[Asm], assumption ledger §12). This module is
the executable copy; if the two disagree, PARAMETERS.md wins.

  HOST : Wang (2002) Neuron 36:955-968, as implemented in the Brian2 example
         `frompapers.Wang_2002` (Wimmer & Stimberg). Values verbatim.
  VIP  : Badrinarayanan et al. (2021) Front Neural Circ 15:653116 —
         paper-1's own ref 55 (population, n=60, mean ± SEM).
  SST  : Xu et al. (2013) Neuron 77:155 (L2/3 Martinotti, n=24) +
         Hostetler 2023 (AHP amplitude) + Nigro 2018 (AHP duration) +
         Li 2015 (in-vivo baseline). See PARAMETERS.md §4.

Free parameters — the ONLY ones, by design:
  kappa_V, kappa_S : arousal-to-current gains (pA per arousal unit).
  kappa_V is a SCALE CHOICE, not a fit: 20 pA/unit = 100 pA at a=5 spans
  the measured f-I range. It is BOUNDED ABOVE by a PROXY (Goff & Goldberg
  2019: 5.48 mV nicotinic, 10-13 mV total -> 12-29 pA at the model
  R_in = 455 MOhm; 16-43 pA using Goff's own Rm 344-355 MOhm). The total
  includes a slow muscarinic component, so it is not a fast-current
  measurement. kappa_S is an ASSUMED, declared drive: the structure is
  paper-1's, but the magnitude is our choice (SST lacks a fast nicotinic
  response). See PARAMETERS.md §7 and §12.

  AUDIT NOTE (2026-12-14, PARAMETERS.md §17): "the ONLY free parameters" is
  no longer true of the E26 configuration.  E26 also uses a declared
  effective SST->E convergence (g_se_scale 0.30), a VIP->SST conductance
  (2.3 nS) above the data-consistent 0.21-0.50 nS, a VIP AHP increment at the
  edge of a convention band (1.3 nS), and a task strength mu=85 Hz — and
  kappa_S, g_se and mu were chosen after behavioural pilots (log P1).
"""
from types import SimpleNamespace

import brian2 as b2

# --- arousal drive arms (PARAMETERS.md §7) ---------------------------------
# as-built: 20 pA/unit -> 100 pA at a=5. A SCALE CHOICE that spans the
#           measured f-I range; 3.5-8x above the cholinergic proxy ceiling.
#           Used for the preliminary run.
# bounded:  5.6 pA/unit -> 28 pA at a=5 = the TOTAL cholinergic proxy
#           ceiling (Goff & Goldberg 2019; model-equivalent R_in = 455 MOhm).
#           It includes slow muscarinic effects, not a fast current. Phase IV.
# fast-only: 2.4 pA/unit -> 12 pA at a=5 = the nicotinic-only proxy ceiling.
KAPPA_V_AS_BUILT = 20.0 * b2.pA
KAPPA_V_BOUNDED = 5.6 * b2.pA
KAPPA_V_FAST = 2.4 * b2.pA
KAPPA_S_AS_BUILT = 20.0 * b2.pA   # structure from paper-1's alphaSST; magnitude assumed; declared gap

# --- VIP->SST unitary conductance: data-consistent values (PARAMETERS.md §2) --
# A synaptic conductance is a property of the synapse; the CHARGE depends on
# the voltage at which it was recorded.  Pfeffer 2013 recorded VIP->SST uIPSQ
# = 0.69 pC at +10 mV with E_inh = -67 +/- 2 mV (dV = 77 mV), and reports that
# charges at +10 mV are ~8.4x larger than at -45 mV (outward rectification).
#   g at +10 mV  = 0.69 pC / (77 mV x 18 ms)            = 0.50 nS
#   g at -45 mV  = (0.69/8.4) pC / (22 mV x 18 ms)      = 0.21 nS
# The earlier 1.1-2.3 nS "band" divided the +10 mV charge by the MODEL's
# driving force (rest/threshold), i.e. it held the charge fixed across
# voltage.  That is not a valid conversion; 1.1-2.3 nS is 2-11x above the data.
G_VS_DATA_HI = 0.50 * b2.nS      # ohmic estimate from the +10 mV recording
G_VS_DATA_LO = 0.21 * b2.nS      # rectification-corrected, near -45 mV


def runtime_config(dt=0.1 * b2.ms, target=None):
    """Set global Brian2 options. Call BEFORE any objects are created.

    Codegen target defaults to "numpy" (safe everywhere, no compiler
    needed). In a conda environment (which ships Python headers) export
    NDDL_CODEGEN=cython for a several-fold speedup; Brian2 falls back to
    numpy automatically if compilation fails.
    """
    import os
    target = target or os.environ.get("NDDL_CODEGEN", "numpy")
    b2.prefs.codegen.target = target
    b2.defaultclock.dt = dt          # Wang (2002) uses dt = 0.1 ms


def host_config(**overrides):
    """Host parameters — verbatim from the Wang_2002 Brian2 example."""
    p = SimpleNamespace(
        # --- stimulus & simulation (the example's 2AFC coherence protocol) ---
        coh=12.8,                        # % coherence of random dots
        sigma=4.0 * b2.Hz,               # std of stimulus input
        mu0=40.0 * b2.Hz,                # stimulus input at zero coherence
        mu1=40.0 * b2.Hz,                # selective stimulus input at full coherence
        stim_interval=50.0 * b2.ms,      # stimulus refresh
        stim_on=1000 * b2.ms,
        stim_off=3000 * b2.ms,
        runtime=4000 * b2.ms,
        # --- external background drive ---
        N_ext=1000,                     # number of external Poisson neurons
        rate_ext_E=2400 * b2.Hz / 1000,  # per-neuron rate (total 2400 Hz)
        rate_ext_I=2400 * b2.Hz / 1000,
        # --- network structure ---
        N=2000,
        f_inh=0.2,                      # NI = 400
        fE=0.15,                        # coding fraction; subN = 240
        # --- neuron parameters ---
        El=-70.0 * b2.mV,
        Vt=-50.0 * b2.mV,
        Vr=-55.0 * b2.mV,
        CmE=0.5 * b2.nF,
        CmI=0.2 * b2.nF,
        gLeakE=25.0 * b2.nS,
        gLeakI=20.0 * b2.nS,
        refE=2.0 * b2.ms,
        refI=1.0 * b2.ms,
        # --- synapse parameters ---
        V_E=0.0 * b2.mV,
        V_I=-70.0 * b2.mV,
        tau_AMPA=2.0 * b2.ms,
        tau_NMDA_rise=2.0 * b2.ms,
        tau_NMDA_decay=100.0 * b2.ms,
        tau_GABA=5.0 * b2.ms,
        alpha=0.5 * b2.kHz,             # NMDA saturation
        C=1 * b2.mmole,                 # extracellular Mg
        # --- synaptic conductances ---
        gextE=2.1 * b2.nS,
        gextI=1.62 * b2.nS,
        gEEA=0.05 * b2.nS / 1600 * 1600,
        gEIA=0.04 * b2.nS / 1600 * 1600,
        gEEN=0.165 * b2.nS / 1600 * 1600,
        gEIN=0.13 * b2.nS / 1600 * 1600,
        gIE=1.3 * b2.nS / 400 * 400,
        gII=1.0 * b2.nS / 400 * 400,
        # --- synaptic footprint ---
        Jp=1.7,                         # potentiation within selective pools
    )
    p.NE = int(p.N * (1.0 - p.f_inh))
    p.NI = int(p.N * p.f_inh)
    p.subN = int(p.fE * p.NE)
    p.Jm = 1.0 - p.fE * (p.Jp - 1.0) / (1.0 - p.fE)
    # --- experiment-control fields (not Wang-2002 parameters) ---
    p.dt = b2.defaultclock.dt
    p.seed = 1
    p.stim = "coherence"      # "coherence" (Wang's 2AFC) | "unilateral" (paper-1, Phase II)
    p.sfa_on = False         # mechanism flag (Phase III)
    p.std_on = False         # mechanism flag (Phase III)
    p.with_layer = False     # VIP/SST layer (Phase III)
    p.record_spikes = False
    p.record_layer_spikes = False   # keep per-cell VIP/SST spike indices (exp3d)
    # --- layer control fields (Phase III; see vip/sst/layer_params) ---
    p.arousal = 0.0           # dimensionless arousal level a; currents = kappa * a
    p.kappa_v = KAPPA_V_AS_BUILT   # arousal -> VIP current (drive arm; see module docstring)
    p.kappa_s = KAPPA_S_AS_BUILT   # arousal -> SST current (inherited, declared)
    p.g_unit_vs = 1.5 * b2.nS   # VIP->SST unitary GABA — NOMINAL reference only.
                                # exp4 passes absolute values via --g-vs-values,
                                # converted to g_vs_scale relative to this 1.5 nS,
                                # so this default is kept for reproducibility.
                                # It is NOT data-consistent: the measured charge
                                # (0.69 pC at +10 mV, dV = 77 mV) gives 0.50 nS,
                                # or 0.21 nS after the measured 8.4x rectification
                                # (G_VS_DATA_HI / G_VS_DATA_LO above).  1.5 and 2.3 nS
                                # are 3-11x above the data (audit 2026-12-14;
                                # PARAMETERS.md §2, §17).
    p.g_se_scale = 1.0          # declared sensitivity multiplier on SST->E (1.0 = measured).
                                # 0.5 = the 2x convergence-uncertainty contingency arm
                                # (PRELIM_RUN Step 4); NOT a default.
    p.g_vs_scale = 1.0          # declared sensitivity multiplier on VIP->SST (1.0 = measured)
    p.u_std = None              # None -> layer_params().u_std (0.55); override for STD arms
    p.tau_rec = None            # None -> layer_params().tau_rec (90 ms); override for slow-STD arms.
                                # NOTE: every run since E11 passes 100 ms explicitly
                                # (--tau-rec-ms-values 100); 90 ms is the old default.
    p.sst_target = "selective"  # [Asm] SST->E targets: "selective" = E1+E2 only (all runs
                                # up to E26; non-selective E and I receive no SST);
                                # "all_E" = every E cell.  See model.py / PARAMETERS.md §17.
    p.record_sst_input = False  # record s_GABA_sst on a 24-cell sample of E1 and E2
    p.g_bg = 2.0 * b2.nS        # [Asm] background Poisson quantum (exp3 calibration used 2 nS;
                                # kept independent of g_unit_vs on purpose)
    p.r_bg_v = 0.75 * b2.Hz    # [Asm] VIP background (exp3-calibrated to ~1.4 Hz;
                                # "< 2 Hz" is a plausibility bound, not a measurement)
    p.r_bg_s = 2.7 * b2.Hz     # [Asm] SST background. Gives ~2.2 Hz ISOLATED but only
                                # ~1.1 Hz IN-NETWORK (VIP inhibition) — below the Li 2015
                                # urethane anchor. E26+ use 6.124 Hz/source (awake target;
                                # achieved 7.0 Hz in-network, see PARAMETERS.md §14/§17).
    p.n_bg = 100               # [Asm] background Poisson sources per layer cell
    p.dg_AHP_vip = None        # None -> the as-built 3.1 nS (vip_params.dg_AHP);
                               # an explicit value is a declared sensitivity arm.
                               # 1.3 nS is the lower edge of the CONVENTION band
                               # [1.3, 3.1] (not a measured band); it matches the
                               # steady rate at 2x MODEL rheobase (100 pA) but no
                               # longer matches the measured AHP depth.  The
                               # measured SFA (2.62 +/- 14.45 %, mean +/- SEM,
                               # n=52) has a 95% CI of ~[-26, +31] %, so 3.1 nS
                               # (31 %) is at the CI edge, not clearly excluded.
    p.tau_AHP_vip = None       # None -> vip_params.tau_AHP (63 ms, a duration
                               # used as a decay constant) [Asm]
    # [Asm] Labeled-control baseline currents (E19 paper-baseline control).
    # Zero in the main model. These are NOT measured physiological drives; they
    # exist only to shift the operating point in explicitly labelled controls.
    p.tonic_vip = 0.0 * b2.pA
    p.tonic_sst = 0.0 * b2.pA
    for k, v in overrides.items():
        setattr(p, k, v)
    return p


def vip_params():
    """VIP parameters — MEASURED (Badrinarayanan et al. 2021, n=60;
    all source values are mean +/- SEM, not SD).
    Conversion notes in ../PARAMETERS.md §1. The AHP conductance increment
    is [Asm] SELECTED by two cell-level anchors (exp3, 2026-12-06): the
    trough depth below rest (~11.7 mV vs measured -11.76 mV) and the initial
    rate at 2x model rheobase (19.3 Hz vs measured ~19 Hz). It is not a
    single-formula conversion from the amplitude. `tau_AHP` is a measured
    AHP *duration* (threshold -> peak), used as a decay constant [Asm].
    The 60/30/10 firing-pattern census is measured but NOT yet drawn per
    cell; the current population is homogeneous.
    """
    return SimpleNamespace(
        n=39,                    # Pfeffer final VIP fraction (13%) x a 15% interneuron
                                 # fraction (300 of 2000) = 39; ratio VIP:SST = 0.68.
                                 # (Was 30 = Pi's 1.5% of all cells, mixed with
                                 # Pfeffer's raw 14% SST -> inconsistent ratio.)
        V_L=-60 * b2.mV,         # resting membrane potential
        V_th=-41.3 * b2.mV,      # firing threshold
        C_m=25.6 * b2.pF,        # [Der] tau_mem/R_in = 11.7 ms / 457 MOhm (PARAMETERS.md §1)
        g_L=2.2 * b2.nS,         # 1 / R_in (457.01 +/- 17.2 MOhm)
        tau_m=11.7 * b2.ms,     # measured membrane decay tau
        refractory=2.0 * b2.ms,
        # --- AHP (candidate A, flag sfa_on) — SELECTED BY exp3 (2026-12-06) ---
        # dg = 3.1 nS matches two independent anchors: AHP depth below rest
        # ~11.7 mV (measured -11.76 mV, threshold-to-trough incoherence
        # resolved: amplitude referenced to pre-spike baseline) AND
        # F_init at 2x model rheobase = 19.3 Hz (measured ~19 Hz).
        # Documented limitation: model F_ss (13.4 Hz) adapts more than the
        # measured population (27 Hz, which facilitates on average via
        # irregular/non-adapting cells' active properties) -> arm A is
        # GENEROUS: biased toward the paper's mechanism. If arm A still
        # fails, the conclusion is strengthened.
        E_AHP=-80 * b2.mV,       # [Asm] K+ reversal; not measured here
        dg_AHP=3.1 * b2.nS,      # [Asm] per-spike increment, selected by exp3 anchors
        tau_AHP=63 * b2.ms,      # [Asm] measured AHP *duration* used as a decay constant
        # --- f-I anchors (cell-level acceptance targets, Phase III) ---
        rheobase=30 * b2.pA,     # 29.92 +/- 2.62 pA
        rate_2x_initial=19 * b2.Hz,   # peak ISI 52 ms
        rate_2x_steady=27 * b2.Hz,    # steady ISI 37.6 ms
        # --- heterogeneity (60% irregular-spiking / 30% non-adapting / 10% adapting) ---
        frac_adapting=0.10,
        frac_irregular=0.60,
    )


def protocol_params():
    """Phase-II protocol (paper-1 unilateral detection task).

    mu=28 Hz is the BARE-HOST operating point, chosen from the calibration
    curve (results/exp2_results.json, 2026-12-06): hit 0.71 +/- 0.09 (n=24),
    no-choice 0.29. It is a task parameter, not a physiological measurement.
    With the measured layer present, the host is floored at mu=28; layer-present
    runs therefore use mu=85 Hz as a task-level RECALIBRATION (PRELIM_RUN),
    not a measured quantity and not a re-tune of behaviour. mu=27 is
    statistically indistinguishable from 28 on the bare host.
    """
    return SimpleNamespace(
        stim="unilateral",
        mu_stim=28.0 * b2.Hz,      # per-neuron stimulus Poisson rate
        sigma=0.0 * b2.Hz,          # constant stimulus (paper-1 fidelity)
        stim_on=2000 * b2.ms,      # 2.0 s warm-up (paper-1 timing). The stimulus is
                                   # drawn in 50 ms bins and model.build_network gates
                                   # them with a strict '>', so the first active bin
                                   # starts at 2050 ms: the stimulus runs 2.05-3.5 s.
        stim_off=3500 * b2.ms,     # ... 1.5 s stimulus ...
        runtime=5000 * b2.ms,      # ... 1.5 s post-stimulus decision window
        # Structural property (documented): E2-wins absent in this protocol;
        # behavioral channels are hit vs no-choice, matching paper-1's
        # FA convention (FA = no choice).
    )


def sst_params():
    """SST parameters — MEASURED. Motif cell: L2/3 Martinotti (targets PCs).
    Primary: Xu et al. 2013 Neuron 77:155-167, Table 1 (n=24), verified.
    AHP anchors: Hostetler 2023 (amplitude), Nigro 2018 (duration).
    See ../PARAMETERS.md §4.
    """
    return SimpleNamespace(
        n=57,                    # Pfeffer final SST fraction (19%) x 15% interneuron
                                 # fraction (300) = 57; same denominator as VIP (39).
                                 # Was 60 = 15% of the host's 400 I-cells, mixing a
                                 # different denominator and Pfeffer's raw 14%.
        V_L=-59.5 * b2.mV,       # Vrest (Xu L2/3 Martinotti)
        V_th=-42.3 * b2.mV,      # AP threshold
        g_L=4.0 * b2.nS,         # 1 / R_in (251 +/- 21 MOhm)
        C_m=70.5 * b2.pF,        # DERIVED tau_m/R_in (no paper reports Cm)
        tau_m=17.7 * b2.ms,      # measured
        rheobase=59 * b2.pA,     # f-I anchor
        refractory=1.5 * b2.ms,
        # --- AHP: SELECTED BY exp3 — dg = 2.3 nS (override of the script's
        # 4x-rheobase criterion, which fails for ALL band values: a single-
        # exponential AHP structurally over-adapts at extreme rates).
        # Honest selection: match where the model form can match — at 2x
        # rheobase, dg=2.3 gives Fss/Finit = 0.36 vs the measured 0.40
        # (Xu's L2/3 Martinotti). AHP depth at rest ~7.5 mV vs measured
        # 11.6 mV — behavioral anchor prioritized; SST's AHP is background
        # biology, not the mechanism under test.
        E_AHP=-80 * b2.mV,       # [Asm] K+ reversal
        dg_AHP=2.3 * b2.nS,      # [Asm] selected by the Fss/Finit anchor
        tau_AHP=117 * b2.ms,     # [Asm] Nigro AHP *duration* (fanning-out Martinotti) used as tau
        # --- in-vivo baseline anchor (calibration target) ---
        rate_spont=2.2 * b2.Hz,  # Li 2015, L2/3 auditory cortex, URETHANE (superseded as
                                 # the a=0 anchor by awake 6.3 Hz, S1, from
                                 # Urban-Ciecko & Barth 2016 T1; PARAMETERS.md §14)
    )


def layer_params():
    """Synapse parameters of the VIP/SST layer — MEASURED (Phase III).
    Charges from Pfeffer et al. 2013 (uIPSQ); tau_GABA(VIP->SOM) from
    Pi et al. 2013; TM depression from Pi et al. 2013 Fig. 2f (see
    ../PARAMETERS.md §2-3 for the derivation).
    """
    return SimpleNamespace(
        # VIP -> SST (GABA)
        tau_GABA_vs=18 * b2.ms,        # [Txt] Pi et al.: 18 +/- 2 ms
        charge_vs=0.69 * b2.pA * b2.second,        # [Txt] Pfeffer uIPSQ (n=10 pairs); measured invariant
        p_con_vs=0.625,                # [Txt] Pfeffer paired-recording P_con
        # NOTE: the implemented strength is g_unit_vs (in host_config), a
        # conductance derived from charge_vs at an ASSUMED dV=25 mV; charge_vs
        # itself is not used by the synapse objects.
        # STD on VIP->SST (candidate B, flag std_on)
        u_std=0.55,                    # [Der]/[Asm] with tau_rec 90 ms fits Pi PPR40 ~0.6 and d_ss 0.3-0.4
        tau_rec=90 * b2.ms,            # [Der]/[Asm] inside Pi 2013: PPR40 0.58, d_ss 0.37. u and tau_rec are inversely coupled by the PPR (PARAMETERS.md §0 C1)
        # SST -> E pools (GABA)
        tau_GABA_se=11.1 * b2.ms,   # [Txt] MEASURED: Xu 2013, L2/3 SOM->PC IPSC decay;
                                    # replaces the host's generic 5 ms.
        g_unit_se=1.31 * b2.nS,     # [Txt] Xu L2/3 SOM->PC unitary IPSG (cross-checked vs Pfeffer charge)
        p_con_se=0.63,             # [Txt] Xu L2/3 SOM->PC connection probability
        charge_se=1.51 * b2.pA * b2.second,    # [Txt] Pfeffer uIPSQ (SST -> pyramid, n=12); cross-check, not the implemented weight
        # VIP -> E: omitted (measured negligible: Pfeffer INC 0.06 pC; Pi ~10% responders)
        # free scalars (the ONLY free parameters)
        kappa_V=None,                  # unused placeholder; actual kappa in host_config
        kappa_S=None,                  # unused placeholder; actual kappa in host_config
    )
