"""Set-based probabilities of causation on a restricted domain: a unified implementation.

The data are *stratified*: the population is split into strata v, and for each stratum the
distributions p_v(y) = P(V = v, Y_x = y) and q_v(y) = P(V = v, Y_x' = y) are known
(Section 4 of the paper).  This covers

  experimental data            one stratum,  p = P(Y_x),       q = P(Y_x')
  observational + exogeneity   one stratum,  p = P(Y | X = x), q = P(Y | X = x')
  experimental + observational strata X = x, X = x'
                                p_x = P(X=x, Y),  q_x = P(Y_x') - P(X=x', Y)
                                p_x' = P(Y_x) - P(X=x, Y),  q_x' = P(X=x', Y)
  covariates                   any number of strata

Quantities, for A within the domain Omega and B = Omega \\ A, on a population F of strata:
  PNS_F(A) = P(Y_x in A, Y_x' in B | V in F, Y_x in Omega, Y_x' in Omega)
  PN_F (A) = P(Y_x' in B | V in F, Y_x in A, Y_x' in Omega)
  PS_F (A) = P(Y_x in A  | V in F, Y_x' in B, Y_x in Omega)
PNS uses all strata.  PN and PS use all strata (population versions) for a single stratum,
and the strata X = x and X = x' (Pearl's versions) for combined data.

Implements the sharp lower bounds (Theorem 1), Algorithm 1 (Theorem 3), exhaustive search, a
linear program that computes the certified values directly, structural models for validity
checks, and finite-sample utilities (Section 6).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

TOL = 1e-12


# ----------------------------------------------------------------------
# Stratified data
# ----------------------------------------------------------------------
@dataclass
class Data:
    p: np.ndarray                  # (k, n): p_v(y) = P(V = v, Y_x  = y)
    q: np.ndarray                  # (k, n): q_v(y) = P(V = v, Y_x' = y)
    pn_strata: list = field(default=None)   # population F of PN (default: all strata)
    ps_strata: list = field(default=None)   # population F of PS (default: all strata)
    setting: str = "stratified"

    def __post_init__(self):
        self.p, self.q = np.atleast_2d(self.p).astype(float), np.atleast_2d(self.q).astype(float)
        k = self.p.shape[0]
        self.pn_strata = list(range(k)) if self.pn_strata is None else list(self.pn_strata)
        self.ps_strata = list(range(k)) if self.ps_strata is None else list(self.ps_strata)

    @property
    def k(self) -> int:
        return self.p.shape[0]

    @property
    def n(self) -> int:
        return self.p.shape[1]

    @property
    def e_x(self) -> np.ndarray:       # P(Y_x = y)
        return self.p.sum(0)

    @property
    def e_xp(self) -> np.ndarray:      # P(Y_x' = y)
        return self.q.sum(0)

    def swap(self) -> "Data":
        """Data for the reversed comparison (x', x)."""
        return Data(self.q, self.p, self.ps_strata, self.pn_strata, self.setting)

    # --- the three data settings ------------------------------------------------
    @staticmethod
    def experimental(e_x, e_xp) -> "Data":
        return Data(e_x, e_xp, setting="experimental")

    @staticmethod
    def exogenous(p_y_given_x, p_y_given_xp) -> "Data":
        """Observational data under exogeneity: P(Y_t) = P(Y | X = t)."""
        return Data(p_y_given_x, p_y_given_xp, setting="observational+exogeneity")

    @staticmethod
    def combined(e_x, e_xp, o_x, o_xp) -> "Data":
        """Experimental P(Y_x), P(Y_x') and observational P(X = x, Y), P(X = x', Y)."""
        p = np.vstack([o_x, e_x - o_x])
        q = np.vstack([e_xp - o_xp, o_xp])
        return Data(p, q, pn_strata=[0], ps_strata=[1], setting="combined")


def data_from_units(pi_x: np.ndarray, pi_xp: np.ndarray, p_obs=None,
                    weights: np.ndarray | None = None) -> Data:
    """Data from per-unit output distributions.

    p_obs = None gives experimental data; otherwise unit t receives x with probability
    p_obs[t] in the observational regime (confounding if p_obs varies), giving combined data.
    """
    T = pi_x.shape[0]
    w = np.full(T, 1.0 / T) if weights is None else weights / weights.sum()
    e_x, e_xp = w @ pi_x, w @ pi_xp
    if p_obs is None:
        return Data.experimental(e_x, e_xp)
    p_obs = np.broadcast_to(np.asarray(p_obs, float), (T,))
    return Data.combined(e_x, e_xp, (w * p_obs) @ pi_x, (w * (1 - p_obs)) @ pi_xp)


@dataclass
class Constants:
    alpha: float   # P(Y_x  not in Omega)
    beta: float    # P(Y_x' not in Omega)
    nu: float      # P(Y_x in Omega) + P(Y_x' in Omega) - 1
    alpha_v: np.ndarray
    beta_v: np.ndarray
    nu_v: np.ndarray


def constants(d: Data, omega: np.ndarray) -> Constants:
    a, b = d.p[:, ~omega].sum(1), d.q[:, ~omega].sum(1)
    nu_v = d.p.sum(1) - a - b
    return Constants(a.sum(), b.sum(), nu_v.sum(), a, b, nu_v)


# ----------------------------------------------------------------------
# Sharp lower bounds (Theorem 1)
# ----------------------------------------------------------------------
def _ratio(num, den):
    return min(1.0, num / den) if (num > TOL and den > TOL) else 0.0


def _pns_from_tau(tauA, K: Constants):
    """L_PNS from per-stratum tau_v(A) (arrays of shape (k,) or (k, C))."""
    u = tauA - K.beta_v.reshape(-1, *([1] * (np.ndim(tauA) - 1)))
    shp = (-1,) + (1,) * (np.ndim(tauA) - 1)
    num = np.maximum(u, 0).sum(0)
    den = (K.nu_v.reshape(shp) + np.minimum(np.minimum(K.alpha_v, K.beta_v).reshape(shp),
                                            np.maximum(-u, 0))).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((num > TOL) & (den > TOL), np.minimum(1.0, num / np.where(den > TOL, den, 1)), 0.0)


def bounds(d: Data, A: np.ndarray, omega: np.ndarray, K: Constants | None = None):
    """Sharp lower bounds (L_PN, L_PS, L_PNS) of A (boolean mask, A subset of omega)."""
    K = constants(d, omega) if K is None else K
    B = omega & ~A
    pA, qA, qB = d.p[:, A].sum(1), d.q[:, A].sum(1), d.q[:, B].sum(1)
    u = pA - qA - K.beta_v                       # u_v(A) = tau_v(A) - beta_v
    um = np.maximum(-u, 0)
    F, G = d.pn_strata, d.ps_strata
    num_pn = np.maximum(u[F], 0).sum()
    den_pn = (pA[F] - K.beta_v[F] + np.minimum(K.beta_v[F], um[F])).sum()
    num_ps = np.maximum(u[G], 0).sum()
    den_ps = (qB[G] - K.alpha_v[G] + np.minimum(K.alpha_v[G], um[G])).sum()
    return _ratio(num_pn, den_pn), _ratio(num_ps, den_ps), float(_pns_from_tau(pA - qA, K))


# ----------------------------------------------------------------------
# Algorithm 1 (Theorem 3): optimal events are threshold sets
# ----------------------------------------------------------------------
def _mask(idx, n):
    m = np.zeros(n, bool)
    m[np.asarray(idx, dtype=int)] = True
    return m


def ratio_order(p: np.ndarray, q: np.ndarray, om: np.ndarray, by: str = "p"):
    """Outputs om sorted by decreasing tau/p (by='p', PN) or tau/q (by='q', PS).

    Both orders are the order of the likelihood ratio r = p/q.  For PN, outputs with p = 0
    are dropped (they never help); for PS, q = 0 ranks first.
    """
    pp, qq = p[om], q[om]
    tau = pp - qq
    with np.errstate(divide="ignore", invalid="ignore"):
        if by == "p":
            keep = pp > 0
            return om[keep][np.argsort(-(tau[keep] / pp[keep]), kind="stable")]
        s = np.where(qq > 0, tau / np.where(qq > 0, qq, 1.0), np.where(pp > 0, np.inf, 0.0))
    return om[np.argsort(-s, kind="stable")]


def _pns_sweep(d: Data, omega: np.ndarray, K: Constants):
    """Two strata: evaluate every set A_theta = {theta tau_1 + (1 - theta) tau_2 > 0}."""
    om = np.flatnonzero(omega)
    m = len(om)
    t1, t2 = d.p[0, om] - d.q[0, om], d.p[1, om] - d.q[1, om]
    always = (t1 > 0) & (t2 > 0)
    enter = (t1 > 0) & (t2 <= 0)       # in A_theta iff theta > theta_y
    leave = (t1 <= 0) & (t2 > 0)       # in A_theta iff theta < theta_y
    with np.errstate(divide="ignore", invalid="ignore"):
        th = np.where(enter | leave, -t2 / (t1 - t2), np.nan)
    the = np.sort(th[enter]); ie = np.argsort(th[enter], kind="stable")
    thl = np.sort(th[leave]); il = np.argsort(th[leave], kind="stable")
    ts = np.unique(np.concatenate([[0.0, 1.0], the, thl]))
    cand = np.concatenate([ts, (ts[:-1] + ts[1:]) / 2])

    def csum(v):
        return np.concatenate([[0.0], np.cumsum(v)])
    e1, e2, ec = csum(t1[enter][ie]), csum(t2[enter][ie]), csum(np.ones(enter.sum()))
    l1, l2, lc = csum(t1[leave][il]), csum(t2[leave][il]), csum(np.ones(leave.sum()))
    a_e = np.searchsorted(the, cand, "left")          # theta_y < theta
    a_l = np.searchsorted(thl, cand, "right")         # theta_y <= theta  (excluded)
    T1 = t1[always].sum() + e1[a_e] + (l1[-1] - l1[a_l])
    T2 = t2[always].sum() + e2[a_e] + (l2[-1] - l2[a_l])
    size = always.sum() + ec[a_e] + (lc[-1] - lc[a_l])
    vals = _pns_from_tau(np.vstack([T1, T2]), K)
    vals = np.where((size > 0) & (size < m), vals, -1.0)
    j = int(np.argmax(vals))
    if vals[j] <= 0:
        return _mask(om[:1], d.n), 0.0
    theta = cand[j]
    inA = always | (enter & (th < theta)) | (leave & (th > theta))   # same rule as the sums
    return _mask(om[inA], d.n), float(vals[j])


def _prefix_scan(d: Data, omega: np.ndarray, K: Constants, which: str):
    """PN or PS on a single-stratum population: best prefix of the likelihood-ratio order."""
    s = (d.pn_strata if which == "PN" else d.ps_strata)[0]
    om = np.flatnonzero(omega)
    m = len(om)
    p, q = d.p[s], d.q[s]
    order = ratio_order(p, q, om, "p" if which == "PN" else "q")[: m - 1]
    if len(order) == 0:
        return _mask(om[:1], d.n), 0.0
    num = np.cumsum(p[order] - q[order]) - K.beta_v[s]
    if which == "PN":
        den = np.cumsum(p[order]) - K.beta_v[s]
    else:
        den = q[om].sum() - np.cumsum(q[order]) - K.alpha_v[s]
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.where((num > TOL) & (den > TOL), np.minimum(1.0, num / np.where(den > TOL, den, 1)), 0.0)
    j = int(np.argmax(vals))
    return (_mask(order[: j + 1], d.n), float(vals[j])) if vals[j] > 0 else (_mask(om[:1], d.n), 0.0)


def algorithm1(d: Data, omega: np.ndarray):
    """Exact maximizers of L_PNS, L_PN, L_PS over nonempty proper subsets of omega.

    One stratum: PNS = {r > 1}, PN and PS = prefixes of the r-order.
    Two strata: PNS = theta-sweep (at most m + 1 sets).
    Single-stratum populations for PN and PS: prefix scans.
    Otherwise (covariate strata) the candidates are cells of a hyperplane arrangement;
    this implementation falls back to exhaustive search for m <= 20.
    Returns dict Q -> (A* as boolean mask, L*_Q).
    """
    om = np.flatnonzero(omega)
    m = len(om)
    assert m >= 2, "domain must contain at least two outputs"
    K = constants(d, omega)
    out = {}
    if d.k == 1:
        S = om[d.p[0, om] > d.q[0, om]]
        v = float(_pns_from_tau(np.array([d.p[0, S].sum() - d.q[0, S].sum()]), K)) if 0 < len(S) < m else 0.0
        out["PNS"] = (_mask(S if v > 0 else om[:1], d.n), v)
    elif d.k == 2:
        out["PNS"] = _pns_sweep(d, omega, K)
    for q in ("PN", "PS"):
        if len(d.pn_strata if q == "PN" else d.ps_strata) == 1:
            out[q] = _prefix_scan(d, omega, K, q)
    missing = [q for q in ("PNS", "PN", "PS") if q not in out]
    if missing:
        if m > 20:
            raise NotImplementedError("covariate strata with m > 20: exhaustive search is too slow")
        bf = brute_force(d, omega)
        out.update({q: bf[q] for q in missing})
    return out


def best_single(d: Data, omega: np.ndarray, which: str = "PNS"):
    """Elementwise comparison: best single output in omega."""
    k = {"PN": 0, "PS": 1, "PNS": 2}[which]
    K = constants(d, omega)
    best = (-1.0, None)
    for y in np.flatnonzero(omega):
        v = bounds(d, _mask([y], d.n), omega, K)[k]
        if v > best[0]:
            best = (v, y)
    return _mask([best[1]], d.n), best[0]


def bounds_many(d: Data, M: np.ndarray, omega: np.ndarray, K: Constants | None = None):
    """Vectorized bounds for many events: M is (C, m), row c = event as a mask over omega's outputs.

    Returns an array (C, 3) with columns L_PN, L_PS, L_PNS.
    """
    K = constants(d, omega) if K is None else K
    om = np.flatnonzero(omega)
    Mf = M.astype(float)
    pA, qA = Mf @ d.p[:, om].T, Mf @ d.q[:, om].T            # (C, k)
    qB = d.q[:, om].sum(1) - qA
    u = pA - qA - K.beta_v
    um = np.maximum(-u, 0)

    def ratio(num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((num > TOL) & (den > TOL), np.minimum(1.0, num / np.where(den > TOL, den, 1)), 0.0)
    F, G = d.pn_strata, d.ps_strata
    pn = ratio(np.maximum(u[:, F], 0).sum(1),
               (pA[:, F] - K.beta_v[F] + np.minimum(K.beta_v[F], um[:, F])).sum(1))
    ps = ratio(np.maximum(u[:, G], 0).sum(1),
               (qB[:, G] - K.alpha_v[G] + np.minimum(K.alpha_v[G], um[:, G])).sum(1))
    pns = ratio(np.maximum(u, 0).sum(1),
                (K.nu_v + np.minimum(np.minimum(K.alpha_v, K.beta_v), um)).sum(1))
    return np.stack([pn, ps, pns], 1)


def brute_force(d: Data, omega: np.ndarray, chunk: int = 1 << 16):
    """Exhaustive search over all nonempty proper subsets of omega (vectorized reference)."""
    om = np.flatnonzero(omega)
    m = len(om)
    K = constants(d, omega)
    bits = np.arange(m)
    best = {q: (None, -1.0) for q in ("PN", "PS", "PNS")}
    for start in range(1, (1 << m) - 1, chunk):
        ints = np.arange(start, min(start + chunk, (1 << m) - 1), dtype=np.int64)
        M = ((ints[:, None] >> bits) & 1).astype(bool)
        V = bounds_many(d, M, omega, K)
        for j, q in enumerate(("PN", "PS", "PNS")):
            i = int(np.argmax(V[:, j]))
            if V[i, j] > best[q][1]:
                best[q] = (_mask(om[M[i]], d.n), float(V[i, j]))
    return best


def sharp_lp(d: Data, A: np.ndarray, omega: np.ndarray):
    """Certified values (inf over all compatible models) by linear programming.

    By Lemma 1 the model is a coupling of p_v and q_v in each stratum; the quantities depend on
    it only through the classes A, B = Omega \\ A, C = Omega^c, so a 3 x 3 coupling per stratum
    suffices (Charnes-Cooper transformation).  Returns 0 when some model leaves Q undefined.
    """
    from scipy.optimize import linprog
    cls = [A, omega & ~A, ~omega]
    k = d.k
    P = [[d.p[v, c].sum() for c in cls] for v in range(k)]
    Q = [[d.q[v, c].sum() for c in cls] for v in range(k)]
    ix = lambda v, i, j: 9 * v + 3 * i + j
    nz = 9 * k

    def margins(scale_col):
        Aeq, beq = [], []
        for v in range(k):
            for i in range(3):
                for M, cells in ((P, [ix(v, i, j) for j in range(3)]), (Q, [ix(v, j, i) for j in range(3)])):
                    r = np.zeros(nz + scale_col); r[cells] = 1
                    if scale_col:
                        r[-1] = -M[v][i]; beq.append(0)
                    else:
                        beq.append(M[v][i])
                    Aeq.append(r)
        return Aeq, beq

    def solve(num, den):
        Aq, bq = margins(0)
        c = np.zeros(nz); c[den] = 1
        if linprog(c, A_eq=np.array(Aq), b_eq=bq, bounds=[(0, None)] * nz, method="highs").fun < 1e-9:
            return 0.0                                   # Q undefined under some model
        Aeq, beq = margins(1)
        r = np.zeros(nz + 1); r[den] = 1; Aeq.append(r); beq.append(1)
        c = np.zeros(nz + 1); c[num] = 1
        res = linprog(c, A_eq=np.array(Aeq), b_eq=beq, bounds=[(0, None)] * (nz + 1), method="highs")
        return res.fun if res.status == 0 else np.nan    # nan: numerical failure of the solver
    F, G, H = d.pn_strata, d.ps_strata, range(k)
    pn = solve([ix(v, 0, 1) for v in F], [ix(v, 0, j) for v in F for j in (0, 1)])
    ps = solve([ix(v, 0, 1) for v in G], [ix(v, i, 1) for v in G for i in (0, 1)])
    pns = solve([ix(v, 0, 1) for v in H], [ix(v, i, j) for v in H for i in (0, 1) for j in (0, 1)])
    return pn, ps, pns


# ----------------------------------------------------------------------
# Structural models compatible with the data (for validity checks)
# ----------------------------------------------------------------------
def _poc_from_joint(j_AB, j_OO, j_AO, j_OB, w, p_obs=None):
    """PN, PS, PNS from per-unit joint probabilities.

    p_obs = None: population PN and PS; otherwise unit t receives x with probability p_obs[t],
    independently of the noise, and PN (PS) is taken over the units that received x (x').
    """
    T = len(w)
    wx = w if p_obs is None else w * np.broadcast_to(p_obs, (T,))
    wxp = w if p_obs is None else w * (1 - np.broadcast_to(p_obs, (T,)))

    def div(a, b):
        return a / b if b > 0 else np.nan
    return div(wx @ j_AB, wx @ j_AO), div(wxp @ j_AB, wxp @ j_OB), div(w @ j_AB, w @ j_OO)


def true_poc_gumbel(log_pi_x, log_pi_xp, p_obs, A, omega, n_noise=20000, rng=None):
    """PN, PS, PNS of A under the Gumbel-max SCM (shared noise across x and x')."""
    rng = np.random.default_rng(0) if rng is None else rng
    T, n = log_pi_x.shape
    B = omega & ~A
    J = np.zeros((4, T))
    for t in range(T):
        G = rng.gumbel(size=(n_noise, n))
        yx = np.argmax(log_pi_x[t] + G, axis=1)
        yxp = np.argmax(log_pi_xp[t] + G, axis=1)
        J[:, t] = [np.mean(A[yx] & B[yxp]), np.mean(omega[yx] & omega[yxp]),
                   np.mean(A[yx] & omega[yxp]), np.mean(omega[yx] & B[yxp])]
    return _poc_from_joint(*J, np.full(T, 1.0 / T), p_obs)


def true_poc_independent(pi_x, pi_xp, p_obs, A, omega):
    """PN, PS, PNS of A under the SCM with Y_x, Y_x' independent given the unit."""
    T = pi_x.shape[0]
    B = omega & ~A
    xA, xO = pi_x[:, A].sum(1), pi_x[:, omega].sum(1)
    pB, pO = pi_xp[:, B].sum(1), pi_xp[:, omega].sum(1)
    return _poc_from_joint(xA * pB, xO * pO, xA * pO, xO * pB, np.full(T, 1.0 / T), p_obs)


# ----------------------------------------------------------------------
# Finite-sample utilities (Section 6)
# ----------------------------------------------------------------------
def sample_data(d: Data, N: int, rng) -> Data:
    """Empirical Data from N samples of each source.

    Experimental (one stratum): N samples of Y_x and N of Y_x'.
    Combined: additionally N samples of (X, Y) from P(X = x, Y), P(X = x', Y).
    """
    e_x = rng.multinomial(N, d.e_x / d.e_x.sum()) / N
    e_xp = rng.multinomial(N, d.e_xp / d.e_xp.sum()) / N
    if d.setting != "combined":
        return Data(e_x, e_xp, setting=d.setting)
    joint = np.concatenate([d.p[0], d.q[1]])
    o = rng.multinomial(N, joint / joint.sum()) / N
    return Data.combined(e_x, e_xp, o[: d.n], o[d.n:])


def eps_subset(m: int, N: int, delta: float, sources: int = 2) -> float:
    """Uniform error of Lemma 2 over all events (sources = number of sampled distributions)."""
    return np.sqrt((m * np.log(2) + np.log(4 * sources / delta)) / (2 * N))


def eps_single(m: int, N: int, delta: float) -> float:
    """Uniform error over single-output events only."""
    return np.sqrt(np.log(8 * m / delta) / (2 * N))
