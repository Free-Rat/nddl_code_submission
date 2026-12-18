"""
Python translation of the MATLAB code accompanying
Beerendonk, Mejias et al. (2024), PNAS 121(5), e2312898121
(original MATLAB code by Jorge Mejias: parameters.m, trial.m, bringparam.m).

Contents
--------
parameters() : builds the parameter set (parameters.m); returns a SimpleNamespace
trial()      : simulates one OR MANY independent trials in parallel (trial.m)

Notes on the translation
------------------------
* parameters.m forces Areas=1, so the "area" dimension of the MATLAB arrays
  (always size 1) is dropped here.
* trial() takes `ntrials`. MATLAB loops over trials one at a time; here the
  trials are simulated in parallel as a numpy batch dimension, which is
  mathematically the same (trials are independent) but far faster.
* Random numbers differ from MATLAB (numpy generator, not rng(938195)), so
  single-trial outputs will not match MATLAB trial-by-trial, only statistically.
* bringparam.m (copies struct fields into the caller's workspace) is not needed:
  use attribute access, e.g. par.dt.
"""
import numpy as np
from types import SimpleNamespace
from scipy.stats import norm  # norm.ppf == MATLAB norminv


def parameters():
    par = SimpleNamespace()
    Nareas = 1
    # parameters to scale mean firing rates properly (condition: SF1*SF2 = 1)
    SF1, SF2 = 0.5, 2.0

    par.dt = 2.0e-3
    par.triallength = 5.0
    par.transient = 1.0
    par.gamma = 0.641 * SF2
    par.gammai = SF2

    # time constants (s): tauNMDA = 60 ms, tauGABA = 5 ms
    taua = 0.002
    taur = taua
    taug = 0.005
    taun = 0.06
    par.tau = np.array([taur, taur, taur, taun, taun, taug])  # r1, r2, r3(=rI), S1, S2, S3
    par.tstep = (par.dt / par.tau)[:, None]                     # (6,1)
    sig = 1 * 0.03 * np.array([1, 1, 0, 0, 0, 0])               # noise on r1, r2
    par.tstep2 = np.sqrt(par.dt * sig * sig / par.tau)[:, None]  # (6,1)
    par.binx = 20
    par.eta = 0.5

    # SST and VIP parameters
    par.Rsstmax = 20
    par.Rvipmax = 20
    par.Jsst = -0.001
    par.Jvip = -0.1
    par.alphavip = 50.0
    par.betavip = 0
    par.alphasst = 20.0
    par.betasst = 32
    par.Jtdsst = 2.0

    # f-I curve parameters
    par.ae = SF1 * 270
    par.be = SF1 * 108
    par.de = SF2 * 0.154
    par.invgi = SF1 * 0.5
    par.c1 = 615
    par.c0 = 177
    par.r0 = SF1 * 11.0

    # local synaptic couplings
    Jas = 0.0   # AMPA EE self
    Jac = 0.0   # AMPA EE cross
    Jaie = 0.0  # AMPA E->I
    Jgei = -0.31  # GABA I->E
    Jgii = -0.12  # GABA I->I
    Jns = 0.49    # NMDA EE self
    Jnc = 0.0107  # NMDA EE cross
    gi = 1 / par.invgi
    c1 = par.c1
    gammai = par.gammai
    J0 = 0.2112
    zeta = c1 * Jgei * taug * gammai / (gi - Jgii * taug * gammai * c1)
    Jnie = 0.5 * (J0 - Jns - Jnc) / zeta  # NMDA E->I

    J = np.zeros((3, 6))
    J[0, :] = [Jas, Jac, 0, Jns, Jnc, Jgei]
    J[1, :] = [Jac, Jas, 0, Jnc, Jns, Jgei]
    J[2, :] = [Jaie, Jaie, 0, Jnie, Jnie, Jgii]
    par.J = J

    # background inputs
    I0e, I0i = 0.3294, 0.26
    par.inputbg = np.zeros((3, Nareas))
    par.inputbg[0:2, :] = I0e
    par.inputbg[2, :] = I0i

    par.threshold = 15  # decision threshold (spikes/s)
    return par


def trial(par, Iext, Ipupil, Imod, Tpulse, ntrials=1, rng=None,
          return_rate=False, stop_when_decided=None):
    """
    Simulate `ntrials` independent trials (MATLAB: [rate,choice,RT]=trial(...)).

    Iext   : length-3 array, external input to (E1, E2, I) during the pulse
    Ipupil : arousal signal (scalar; MATLAB uses its first element, Ipupil(1))
    Imod   : neuromodulation ('neurom') term
    Tpulse : stimulus duration (s); stimulus starts at t = 2 s

    Returns (choice, RT) arrays of length ntrials, and rate (6, N, ntrials) if
    return_rate=True (rate is (6, N) when ntrials == 1).
    choice: 0 = no choice, 1 or 2 = E1 or E2 crossed threshold first.
    RT: time of crossing relative to stimulus onset (default 1.5 s if no choice).
    """
    if rng is None:
        rng = np.random.default_rng()
    if stop_when_decided is None:
        stop_when_decided = not return_rate  # early exit cannot change choice/RT

    dt = par.dt
    N = int(round(par.triallength / dt))
    B = int(ntrials)
    tstep, tstep2 = par.tstep, par.tstep2
    gamma, gammai = par.gamma, par.gammai
    ae, be, de = par.ae, par.be, par.de
    invgi, c1, c0, r0 = par.invgi, par.c1, par.c0, par.r0
    J, inputbg = par.J, par.inputbg
    threshold = par.threshold
    taun, taug = par.tau[3], par.tau[5]
    Iext = np.asarray(Iext, dtype=float).reshape(3, 1)

    # Top-down input via VIP and SST (constant within a trial):
    drive = 0.1 * float(np.ravel(Ipupil)[0]) + Imod + 0.26
    Rvip = par.alphavip * drive + par.betavip
    if Rvip > par.Rvipmax:
        Rvip = par.Rvipmax
    Isst = par.Jvip * Rvip + par.Jtdsst * drive  # top-down to SST is stronger than to VIP
    Rsst = par.alphasst * Isst + par.betasst
    if Rsst < 0:
        Rsst = 0.0
    topdown = par.Jsst * Rsst  # added to E1 and E2

    # state: rows r1,r2,r3,S1,S2,S3
    rate_now = np.zeros((6, B))
    xi0 = rng.standard_normal((3, B))
    rate_now[0:3, :] = 5 * (1 + np.tanh(2.0 * xi0))  # r1,2,3 in [0,10] spikes/s
    if return_rate:
        rate = np.zeros((6, N, B))
        rate[:, 0, :] = rate_now

    ounoise = np.zeros((3, B))
    choice = np.zeros(B, dtype=int)
    RT = np.full(B, 1.5)

    n_on = int(round(2.0 / dt))                 # stimulus onset step (t = 2 s)
    n_off = int(round((2.0 + Tpulse) / dt))     # stimulus offset step

    for i in range(1, N):
        n = i + 1                  # MATLAB's i (1-based); time = n*dt
        time = n * dt
        irate = rate_now

        # noise (OU process)
        xi = rng.standard_normal((3, B))
        ounoise = ounoise + tstep[0:3] * (-ounoise) + tstep2[0:3] * xi

        # total feed-forward input to r1, r2, r3
        inp = inputbg + ounoise                 # (3,B)
        if n_on <= n < n_off:
            inp = inp + Iext
        inp[0:2, :] += topdown

        # local interactions
        totalinput = inp + J @ irate            # (3,B)

        # transfer functions
        x = ae * totalinput[0:2, :] - be
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            transfer_e = x / (1.0 - np.exp(-de * x))
        transfer_i = invgi * c1 * totalinput[2, :] - invgi * c0 + r0
        transfer_i = np.maximum(transfer_i, 0.0)

        new = np.empty_like(irate)
        new[0:2] = irate[0:2] + tstep[0:2] * (-irate[0:2] + transfer_e)
        new[2] = irate[2] + tstep[2] * (-irate[2] + transfer_i)
        # NMDA conductances
        new[3:5] = irate[3:5] + tstep[3:5] * (
            -irate[3:5] + gamma * taun * (1.0 - irate[3:5]) * irate[0:2])
        # GABA conductance
        new[5] = irate[5] + tstep[5] * (-irate[5] + taug * gammai * irate[2])

        # check for a decision (only if none made yet)
        undecided = choice == 0
        m1 = undecided & (new[0] > threshold)
        m2 = undecided & ~m1 & (new[1] > threshold)
        choice[m1] = 1
        choice[m2] = 2
        RT[m1 | m2] = time - 2

        rate_now = new
        if return_rate:
            rate[:, i, :] = new
        if stop_when_decided and not np.any(choice == 0):
            break

    if return_rate:
        if B == 1:
            rate = rate[:, :, 0]
        return rate, choice, RT
    return choice, RT


def dprime(hitrate, farate):
    """d' = z(hit) - z(FA)  (MATLAB: norminv(h) - norminv(fa))."""
    return norm.ppf(hitrate) - norm.ppf(farate)
