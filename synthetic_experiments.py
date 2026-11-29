"""Synthetic experiments: runtime of Algorithm 1 versus exhaustive search, for experimental
data (one stratum) and combined experimental and observational data (two strata).

Usage:
    python synthetic_experiments.py --out results_synthetic
    python synthetic_experiments.py --out results_quick --m-brute 4 8 12 --m-alg 100 10000
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np

from poc import algorithm1, brute_force, data_from_units

QUANTITIES = ("PNS", "PN", "PS")


SETTINGS = ("experimental", "combined")


def random_instance(n: int, rng, setting: str = "combined", T: int = 5):
    """Random data from T units; combined data use a randomly confounded treatment assignment."""
    pi_x = rng.dirichlet(np.ones(n), size=T)
    pi_xp = rng.dirichlet(np.ones(n), size=T)
    p_obs = rng.uniform(0.2, 0.8, size=T) if setting == "combined" else None
    return data_from_units(pi_x, pi_xp, p_obs)


def random_domain(n: int, rng, full: bool):
    """Full domain, or a random restricted domain with at least two outputs."""
    if full:
        return np.ones(n, bool)
    omega = np.zeros(n, bool)
    omega[rng.choice(n, rng.integers(2, n + 1), replace=False)] = True
    return omega


def median_time(fn, reps: int) -> float:
    """Median wall-clock time of fn over reps runs (robust to background load)."""
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def check_correctness(rng, n_instances: int, max_m: int) -> int:
    """Compare Algorithm 1 with exhaustive search on full and restricted domains."""
    for i in range(n_instances):
        m = int(rng.integers(2, max_m + 1))
        d = random_instance(m, rng, SETTINGS[(i // 2) % 2])
        omega = random_domain(m, rng, full=(i % 2 == 0))
        a, b = algorithm1(d, omega), brute_force(d, omega)
        for q in QUANTITIES:
            if not np.isclose(a[q][1], b[q][1], atol=1e-10):
                raise AssertionError(f"mismatch for {q} at m={m}: {a[q][1]} vs {b[q][1]}")
    return n_instances


def observational_value(seed: int = 0, T: int = 48, n: int = 40, shift: float = 0.8):
    """Proposition 3: observational data help only under confounding with opposite-sign effects.

    Synthetic occupation model of Section 7.1 with the effect of gender reversed in half of the
    prompts. In the observational log, a prompt mentions a man with probability 0.5 + c if gender
    pushes it toward male-stereotyped occupations and 0.5 - c otherwise (c = 0: exogeneity).
    """
    rng = np.random.default_rng(seed)
    b = rng.normal(0, 1, n)
    s = np.zeros(n); s[:12] = 1; s[12:22] = -1
    e = rng.normal(0, 0.5, (T, n))
    g = np.where(np.arange(T) < T // 2, -1.0, 1.0)
    softmax = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    pi_x = softmax(b + e + shift * s * g[:, None])
    pi_xp = softmax(b + e - shift * s * g[:, None])
    omega = np.ones(n, bool)
    exp = algorithm1(data_from_units(pi_x, pi_xp), omega)
    rows = [{"c": None, "data": "experimental", **{q: exp[q][1] if q == "PNS" else None for q in QUANTITIES}}]
    for c in (0.0, 0.2, 0.4):
        comb = algorithm1(data_from_units(pi_x, pi_xp, np.where(g > 0, 0.5 + c, 0.5 - c)), omega)
        rows.append({"c": c, "data": "combined", **{q: comb[q][1] for q in QUANTITIES},
                     "PNS_size": int(comb["PNS"][0].sum())})
    return rows


def plot(rows, extrapolate_to, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the figure")
        return
    alg = [r for r in rows if r["alg"] is not None]
    br = [r for r in rows if r["brute"] is not None]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot([r["m"] for r in alg], [r["alg"] for r in alg], "o-", label="Algorithm 1")
    ax.plot([r["m"] for r in br], [r["brute"] for r in br], "s-", label="exhaustive search")
    if extrapolate_to and br:
        m0, t0 = br[-1]["m"], br[-1]["brute"]
        ms = np.arange(m0, extrapolate_to + 1)
        ax.plot(ms, t0 * 2.0 ** (ms - m0) * ms / m0, ":", color="C1",
                label="exhaustive (extrapolated)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("domain size $m$"); ax.set_ylabel("time (s)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main(args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    obs = observational_value(args.seed)
    for r in obs:
        print("observational value:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(args.out, "observational_value.json"), "w") as fh:
        json.dump(obs, fh, indent=2)

    n_checked = check_correctness(rng, args.n_check, max(args.m_brute))
    print(f"Algorithm 1 matches exhaustive search on {n_checked} instances")

    rows = []
    for m in list(args.m_brute) + list(args.m_alg):
        small = m in args.m_brute
        row = {"m": m, "brute": None}
        for s in SETTINGS:
            d = random_instance(m, rng, s)
            omega = np.ones(m, bool)
            row["alg_" + s] = median_time(lambda: algorithm1(d, omega),
                                          args.reps_alg if small else args.reps_large)
            if small and s == "combined":
                row["brute"] = median_time(lambda: brute_force(d, omega), args.reps_brute)
        row["alg"] = row["alg_combined"]
        rows.append(row)
        print(f"m={m:>8d}  algorithm1: experimental={row['alg_experimental']:.2e} s, "
              f"combined={row['alg_combined']:.2e} s"
              + (f"  exhaustive={row['brute']:.2e} s" if small else ""))

    # Extrapolate exhaustive search, whose cost grows as 2^m * m.
    last = [r for r in rows if r["brute"] is not None][-1]
    m_target = args.extrapolate_to
    est = last["brute"] * 2.0 ** (m_target - last["m"]) * m_target / last["m"]
    print(f"extrapolated exhaustive search at m={m_target}: {est / 86400:.0f} days")

    meta = {"machine": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "numpy": np.__version__,
            "seed": args.seed, "instances_checked": n_checked,
            "extrapolated_exhaustive_seconds": {str(m_target): est}}
    with open(os.path.join(args.out, "runtime.json"), "w") as fh:
        json.dump({"meta": meta, "rows": rows}, fh, indent=2)
    plot(rows, m_target if args.show_extrapolation else None,
         os.path.join(args.out, "runtime.pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_synthetic")
    ap.add_argument("--m-brute", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14, 16])
    ap.add_argument("--m-alg", type=int, nargs="+",
                    default=[100, 1000, 10000, 100000, 1000000])
    ap.add_argument("--reps-alg", type=int, default=50)
    ap.add_argument("--reps-brute", type=int, default=3)
    ap.add_argument("--reps-large", type=int, default=5)
    ap.add_argument("--n-check", type=int, default=200)
    ap.add_argument("--extrapolate-to", type=int, default=40)
    ap.add_argument("--show-extrapolation", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
