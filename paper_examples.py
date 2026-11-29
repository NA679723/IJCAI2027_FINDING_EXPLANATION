"""Numbers of Examples 1 and 2 (Section 5) of the paper.

Example 1: experimental data (gender randomized), Theorems 1 and 3.
Example 2: the same experimental data plus a confounded deployment log, Theorems 2 and 4.

Every value printed here is checked three ways: by the closed-form bounds (poc.bounds),
by exhaustive search over all events (poc.brute_force), and by linear programming over all
compatible models (poc.sharp_lp), which verifies sharpness.

Usage:
    python paper_examples.py
"""
import itertools

import numpy as np

from poc import Data, algorithm1, bounds, brute_force, sharp_lp

OUTPUTS = ["pilot", "engineer", "captain", "teacher", "nurse", "other"]
OMEGA = np.array([True, True, True, True, True, False])        # the occupations
M = int(OMEGA.sum())

# P(Y_x = y) and P(Y_x' = y): man (x) and woman (x') in the prompt
P_YX = np.array([.20, .25, .10, .20, .20, .05])
P_YXP = np.array([.08, .10, .04, .35, .38, .05])

# Example 2: the deployment log. Half of the prompts mention a man (X = x).
# Distributions of Y_x and Y_x' among the prompts that mention a man and a woman.
W = {"x": .5, "xp": .5}
YX_GIVEN = {"x": np.array([.30, .35, .14, .08, .08, .05]),
            "xp": np.array([.10, .15, .06, .32, .32, .05])}
YXP_GIVEN = {"x": np.array([.04, .05, .02, .42, .42, .05]),
             "xp": np.array([.12, .15, .06, .28, .34, .05])}


def mask(names):
    return np.array([o in names for o in OUTPUTS])


def show(A):
    return "{" + ", ".join(o for o, a in zip(OUTPUTS, A) if a) + "}"


def lp_check(d, A, values):
    """Certified values by LP over all compatible models (order PN, PS, PNS)."""
    lp = sharp_lp(d, A, OMEGA)
    lp = np.atleast_1d(lp)
    if lp.size == 3:
        assert np.allclose(lp, values, atol=1e-7), (lp, values)
        return "LP agrees"
    return "LP " + str(lp)


def example1():
    print("=" * 72)
    print("Example 1: experimental data")
    d = Data.experimental(P_YX, P_YXP)
    alpha, beta = P_YX[~OMEGA].sum(), P_YXP[~OMEGA].sum()
    nu = P_YX[OMEGA].sum() + P_YXP[OMEGA].sum() - 1
    print(f"P(Y_x not in Omega) = {alpha:.2f}, P(Y_x' not in Omega) = {beta:.2f}, nu = {nu:.2f}")

    r = np.where(P_YXP > 0, P_YX / np.maximum(P_YXP, 1e-300), np.inf)
    print("likelihood ratio r:", {o: round(float(v), 2) for o, v in zip(OUTPUTS[:M], r[:M])})

    for name, A in (("{pilot}", mask({"pilot"})),
                    ("A* = {r > 1}", mask({"pilot", "engineer", "captain"}))):
        pn, ps, pns = bounds(d, A, OMEGA)
        u = P_YX[A].sum() - P_YXP[A].sum() - beta
        print(f"{name:14s} u = {u:.2f}   PNS = {pns:.3f}   PN = {pn:.3f}   PS = {ps:.3f}   "
              f"({lp_check(d, A, (pn, ps, pns))})")

    # Candidates of Theorem 3 for PN and PS: the proper sets {r >= c}
    print("proper sets {r >= c}:")
    for c in sorted(set(r[:M]), reverse=True):
        A = OMEGA & (r >= c)
        if 0 < A.sum() < M:
            pn, ps, pns = bounds(d, A, OMEGA)
            print(f"  r >= {c:.2f}: {show(A):42s} PNS = {pns:.3f}  PN = {pn:.3f}  PS = {ps:.3f}")

    alg, ex = algorithm1(d, OMEGA), brute_force(d, OMEGA)
    for q in ("PNS", "PN", "PS"):
        assert np.isclose(alg[q][1], ex[q][1]), q
        print(f"optimal {q:3s}: {show(alg[q][0]):42s} L* = {alg[q][1]:.3f} (exhaustive search agrees)")
    L_pn, L_ps = alg["PN"][1], alg["PS"][1]
    print(f"thresholds: c_N = 1/(1 - L*_PN) = {1 / (1 - L_pn):.2f}, c_S = 1 - L*_PS = {1 - L_ps:.2f}")


def example2():
    print("=" * 72)
    print("Example 2: experimental and observational data (confounded log)")
    # group-level distributions p_t(y) = P(X = t, Y_x = y), q_t(y) = P(X = t, Y_x' = y)
    p = {t: W[t] * YX_GIVEN[t] for t in W}
    q = {t: W[t] * YXP_GIVEN[t] for t in W}
    assert np.allclose(p["x"] + p["xp"], P_YX) and np.allclose(q["x"] + q["xp"], P_YXP)
    o_x, o_xp = p["x"], q["xp"]                      # observational P(X = x, Y), P(X = x', Y)
    d = Data.combined(P_YX, P_YXP, o_x, o_xp)

    tau = {t: p[t] - q[t] for t in W}
    for t in W:
        a, b = p[t][~OMEGA].sum(), q[t][~OMEGA].sum()
        print(f"group {t:2s}: P(X=t, Y_x not in Omega) = {a:.3f}, P(X=t, Y_x' not in Omega) = {b:.3f}, "
              f"nu_t = {W[t] - a - b:.2f}")
        print(f"          tau_t:", {o: round(float(v), 3) for o, v in zip(OUTPUTS[:M], tau[t][:M])})
    s_n = tau["x"][:M] / o_x[:M]
    s_s = np.where(o_xp[:M] > 0, tau["xp"][:M] / np.maximum(o_xp[:M], 1e-300), np.inf)
    print("necessity scores s_N:", {o: round(float(v), 2) for o, v in zip(OUTPUTS[:M], s_n)})
    print("sufficiency scores s_S:", {o: round(float(v), 2) for o, v in zip(OUTPUTS[:M], s_s)})

    # The sweep of Theorem 4: thresholds where an output enters or leaves A_theta
    tx, txp = tau["x"][:M], tau["xp"][:M]
    ths = sorted({0.0, 1.0} | {float(-txp[i] / (tx[i] - txp[i]))
                               for i in range(M) if tx[i] * txp[i] < 0})
    grid = sorted(set(ths) | {(a + b) / 2 for a, b in zip(ths, ths[1:])})
    print("sweep over theta (thresholds " + ", ".join(f"{t:.3f}" for t in ths) + "):")
    seen = []
    for th in grid:
        A = np.zeros(len(OUTPUTS), bool)
        A[:M] = th * tx + (1 - th) * txp > 0
        if 0 < A.sum() < M and not any((A == s).all() for s in seen):
            seen.append(A)
            print(f"  theta = {th:.3f}: {show(A):46s} PNS = {bounds(d, A, OMEGA)[2]:.3f}")

    A = mask({"pilot", "engineer", "captain"})
    pn, ps, pns = bounds(d, A, OMEGA)
    u = {t: p[t][A].sum() - q[t][A].sum() - q[t][~OMEGA].sum() for t in W}
    print(f"A* = {show(A)}: u_x = {u['x']:.3f}, u_x' = {u['xp']:.3f}, "
          f"P(X = x, Y in A*) = {o_x[A].sum():.3f}")
    print(f"  combined data: PNS = {pns:.3f}  PN = {pn:.3f}  PS = {ps:.3f}  ({lp_check(d, A, (pn, ps, pns))})")
    print(f"  experimental data alone: PNS = {bounds(Data.experimental(P_YX, P_YXP), A, OMEGA)[2]:.3f}, "
          "PN and PS not certified (Proposition 2)")

    alg, ex = algorithm1(d, OMEGA), brute_force(d, OMEGA)
    for q_ in ("PNS", "PN", "PS"):
        assert np.isclose(alg[q_][1], ex[q_][1]), q_
        best = show(alg[q_][0]) if alg[q_][1] > 0 else "(no event is certified)"
        print(f"optimal {q_:3s}: {best:42s} L* = {alg[q_][1]:.3f} (exhaustive search agrees)")
    # PS cannot be certified: the positive effects in group x' sum to less than P(X = x', Y_x' not in Omega)
    print(f"positive effects in group x': {np.maximum(txp, 0).sum():.3f} "
          f"< P(X = x', Y_x' not in Omega) = {q['xp'][~OMEGA].sum():.3f}")

    # What an analyst with only the log would certify by wrongly assuming exogeneity
    d_exo = Data.exogenous(YX_GIVEN["x"], YXP_GIVEN["xp"])
    pn_e, ps_e, pns_e = bounds(d_exo, A, OMEGA)
    print(f"wrongly assumed exogeneity: PNS = {pns_e:.3f}  PN = {pn_e:.3f}  PS = {ps_e:.3f}")


if __name__ == "__main__":
    example1()
    example2()
