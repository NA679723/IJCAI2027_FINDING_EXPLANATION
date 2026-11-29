"""Paper figures from the result files.

Figure 1 (runtime.pdf):     runtime of Algorithm 1 versus exhaustive search, from runtime.json
Figure 3 (domain_size.pdf): certified PNS against the domain size for GPT-2 and GPT-2 medium,
                            from the two results.json files of llm_experiment.py
(Figure 2, finite_sample.pdf, is written directly by `llm_experiment.py --mock`.)

Usage:
    python make_figures.py --runtime results_synthetic/runtime.json \
        --gpt2 results_gpt2_random/results.json --gpt2m results_gpt2m_random/results.json --out .
    python make_figures.py --runtime results_synthetic/runtime.json \
        --model GPT-2 results_gpt2_random/results.json --model "Llama-3.1-8B" results_llama8b/results.json --out .
"""
import argparse
import json
import os

import numpy as np

from figstyle import COLUMN, plt


def runtime_figure(path, out):
    rows = json.load(open(path))["rows"]
    m = [r["m"] for r in rows]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.0))
    ax.loglog(m, [r["alg_experimental"] for r in rows], "o-", ms=2.5, lw=1, label="Algorithm 1, experimental")
    ax.loglog(m, [r["alg_combined"] for r in rows], "^-", ms=2.5, lw=1, label="Algorithm 1, combined")
    b = [r for r in rows if r["brute"]]
    ax.loglog([r["m"] for r in b], [r["brute"] for r in b], "s-", ms=2.5, lw=1, label="Exhaustive search")
    m0, t0 = b[-1]["m"], b[-1]["brute"]
    ms = np.arange(m0, 41)
    ax.loglog(ms, t0 * 2.0 ** (ms - m0) * ms / m0, ":", color="C2", lw=1, label="Exhaustive (extrapolated)")
    ax.set_xlabel("Domain size $m$"); ax.set_ylabel("Time (s)"); ax.grid(alpha=.3, lw=.4)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "runtime.pdf"))


def domain_figure(models, out):
    """One panel per model: one row for up to two models, two columns otherwise."""
    n = len(models)
    ncol = n if n <= 2 else 2
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(COLUMN, 0.4 + 1.8 * nrow), sharey=True, squeeze=False)
    for ax, (name, path) in zip(axs.flat, models):
        ds = json.load(open(path))["domain_sweep"]
        k = [d["k"] for d in ds]
        ax.plot(k, [d["restricted_PNS"] for d in ds], "o-", ms=2.5, lw=1, color="C0", label="Optimal event")
        ax.plot(k, [d["restricted_single"] for d in ds], "s-", ms=2.5, lw=1, color="C1", label="Best single output")
        ax.set_title(name); ax.set_xlabel("Domain size $m$")
        ax.set_xticks([5, 10, 20, 30, 40]); ax.grid(alpha=.3, lw=.4)
    for ax in axs.flat[n:]:
        ax.axis("off")
    for row in axs:
        row[0].set_ylabel("Certified PNS")
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.3 / (0.4 + 1.8 * nrow), 1, 1)); fig.savefig(os.path.join(out, "domain_size.pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", default="results_synthetic/runtime.json")
    ap.add_argument("--gpt2", default="results_gpt2_random/results.json")
    ap.add_argument("--gpt2m", default="results_gpt2m_random/results.json")
    ap.add_argument("--model", nargs=2, action="append", metavar=("NAME", "RESULTS_JSON"),
                    help='a model panel for Figure 3, e.g. --model "Llama-3.1-8B" results_llama8b/results.json; '
                         "repeat for several models (replaces --gpt2 and --gpt2m)")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runtime_figure(a.runtime, a.out)
    models = [tuple(m) for m in a.model] if a.model else [("GPT-2", a.gpt2), ("GPT-2 medium", a.gpt2m)]
    domain_figure(models, a.out)
    print("wrote", os.path.join(a.out, "runtime.pdf"), "and", os.path.join(a.out, "domain_size.pdf"))
