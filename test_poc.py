"""Checks for the unified implementation, in every data setting:
Algorithm 1 = exhaustive search; bounds = LP certified values (Theorem 1); nesting (one stratum);
more data never lowers the certified PNS (Proposition 3); compatible structural models never
fall below the bounds."""
import numpy as np

from poc import (Data, algorithm1, bounds, brute_force, data_from_units, sharp_lp,
                 true_poc_gumbel, true_poc_independent)

rng = np.random.default_rng(0)


def random_case(n_max=8, T_max=5):
    n = int(rng.integers(2, n_max + 1))
    T = int(rng.integers(1, T_max + 1))
    a = rng.choice([0.2, 1.0, 3.0])
    pi_x = rng.dirichlet(np.ones(n) * a, size=T)
    pi_xp = rng.dirichlet(np.ones(n) * a, size=T)
    k = int(rng.integers(2, n + 1))
    omega = np.zeros(n, bool); omega[rng.choice(n, k, replace=False)] = True
    p_obs = rng.uniform(0.05, 0.95, size=T)          # confounded treatment assignment
    return pi_x, pi_xp, omega, p_obs


def random_strata(n, k):
    """Covariate strata: k strata with random masses and output distributions."""
    w = rng.dirichlet(np.ones(k))
    p = w[:, None] * rng.dirichlet(np.ones(n) * 0.7, size=k)
    q = w[:, None] * rng.dirichlet(np.ones(n) * 0.7, size=k)
    F = sorted(rng.choice(k, int(rng.integers(1, k + 1)), replace=False))
    G = sorted(rng.choice(k, int(rng.integers(1, k + 1)), replace=False))
    return Data(p, q, F, G)


try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

for setting in ("experimental", "combined"):
    print(f"--- {setting} data")
    # 1. Algorithm 1 versus exhaustive search, and nesting PN <= PNS <= PS (one stratum)
    bad = nest = checked = 0
    for _ in range(1500):
        pi_x, pi_xp, omega, p_obs = random_case()
        d = data_from_units(pi_x, pi_xp, None if setting == "experimental" else p_obs)
        alg, bf = algorithm1(d, omega), brute_force(d, omega)
        for q in ("PN", "PS", "PNS"):
            A, v = alg[q]
            assert A[omega].any() and not A[omega].all() and not A[~omega].any()
            if not np.isclose(v, bf[q][1], atol=1e-10):
                bad += 1; print("mismatch", q, v, bf[q][1])
            if not np.isclose(bounds(d, A, omega)[{"PN": 0, "PS": 1, "PNS": 2}[q]], v, atol=1e-10):
                bad += 1; print("value mismatch", q)
        if setting == "experimental" and min(alg[q][1] for q in alg) > 0:
            checked += 1
            PN, PNS, PS = alg["PN"][0], alg["PNS"][0], alg["PS"][0]
            nest += not ((PN <= PNS).all() and (PNS <= PS).all())
    print("algorithm vs exhaustive search mismatches:", bad)
    if setting == "experimental":
        print(f"nesting PN <= PNS <= PS violated in {nest} of {checked} cases")

    # 2. Sharpness: closed-form bounds equal the infimum over all compatible models (LP)
    if HAVE_SCIPY:
        gap = 0.0
        for _ in range(1500):
            pi_x, pi_xp, omega, p_obs = random_case(6, 4)
            d = data_from_units(pi_x, pi_xp, None if setting == "experimental" else p_obs)
            om = np.flatnonzero(omega)
            A = np.zeros(d.n, bool); A[rng.choice(om, int(rng.integers(1, len(om))), replace=False)] = True
            gap = max(gap, np.nanmax(np.abs(np.array(bounds(d, A, omega)) - np.array(sharp_lp(d, A, omega)))))
        print("max |closed-form bound - LP certified value|:", f"{gap:.1e}")

    # 3. Validity: two compatible structural models never fall below the bounds
    worst = 0.0
    for _ in range(60):
        n = int(rng.integers(3, 7)); T = 4
        lx = np.log(rng.dirichlet(np.ones(n), size=T)); lxp = np.log(rng.dirichlet(np.ones(n), size=T))
        p_obs = None if setting == "experimental" else rng.uniform(0.1, 0.9, size=T)
        d = data_from_units(np.exp(lx), np.exp(lxp), p_obs)
        omega = np.ones(n, bool); omega[0] = rng.random() < 0.5
        A = np.zeros(n, bool); A[np.flatnonzero(omega)[:2]] = True
        L = bounds(d, A, omega)
        for tq in (true_poc_independent(np.exp(lx), np.exp(lxp), p_obs, A, omega),
                   true_poc_gumbel(lx, lxp, p_obs, A, omega, n_noise=4000, rng=rng)):
            worst = max(worst, max(L[i] - tq[i] for i in range(3) if not np.isnan(tq[i])))
    print("max violation of the bounds by compatible SCMs (should be <= MC noise):", round(worst, 4))

# 4. More data, stronger certificates: combined PNS >= experimental PNS; equal under randomization
print("--- comparing data settings")
lower = diff_rand = 0.0
for _ in range(1500):
    pi_x, pi_xp, omega, p_obs = random_case()
    om = np.flatnonzero(omega)
    A = np.zeros(pi_x.shape[1], bool); A[rng.choice(om, int(rng.integers(1, len(om))), replace=False)] = True
    e, c = data_from_units(pi_x, pi_xp), data_from_units(pi_x, pi_xp, p_obs)
    r = data_from_units(pi_x, pi_xp, np.full(len(p_obs), rng.uniform(0.05, 0.95)))
    lower = max(lower, bounds(e, A, omega)[2] - bounds(c, A, omega)[2])
    diff_rand = max(diff_rand, np.abs(np.array(bounds(e, A, omega)) - np.array(bounds(r, A, omega))).max())
print("max (experimental PNS - combined PNS), should be <= 0:", f"{lower:.1e}")
print("max |experimental - combined under randomization| (PN, PS, PNS):", f"{diff_rand:.1e}")

# 5. Covariate strata: bounds = LP certified values for any population of strata
if HAVE_SCIPY:
    gap = 0.0
    for _ in range(800):
        n, k = int(rng.integers(3, 7)), int(rng.integers(1, 5))
        d = random_strata(n, k)
        omega = np.zeros(n, bool); omega[rng.choice(n, int(rng.integers(2, n + 1)), replace=False)] = True
        om = np.flatnonzero(omega)
        A = np.zeros(n, bool); A[rng.choice(om, int(rng.integers(1, len(om))), replace=False)] = True
        gap = max(gap, np.nanmax(np.abs(np.array(bounds(d, A, omega)) - np.array(sharp_lp(d, A, omega)))))
    print("--- covariate strata (1-4 strata, random populations)")
    print("max |closed-form bound - LP certified value|:", f"{gap:.1e}")
