"""Combined experimental and observational data on real text: gender and occupation classification.

Data: Bias in Bios (De-Arteaga et al., 2019), real online biographies with the subject's gender
and occupation (28 occupations), from the Hugging Face hub (LabHC/bias_in_bios).

Model: an occupation classifier (TF-IDF + logistic regression) trained on the training split.
Its output Y is the predicted occupation, drawn from the classifier's predicted distribution.

Treatment X: the gender of the biography's subject.
  * Observational data P(X, Y): the classifier on the real biographies. Women's and men's
    biographies differ in content, so gender is confounded with the rest of the text.
  * Experimental data P(Y_x), P(Y_x'): the classifier on every biography rewritten to describe a
    man (x) and a woman (x'), by swapping the pronouns and titles that refer to the subject (he/she, his/her, Mr/Ms).
By consistency, a biography of a man rewritten as a man is unchanged.

For each domain, the script reports the certified PNS, PN, and PS (Theorems 1 and 2) from
  experimental data alone, observational data under an assumed (but here invalid) exogeneity,
  and combined experimental and observational data,
together with the optimal events (Algorithm 1) and a check of exogeneity.

Usage:
    pip install datasets scikit-learn numpy scipy
    python bias_in_bios.py --out results_bios
    python bias_in_bios.py --mock --out results_bios_mock     # offline pipeline test
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

from poc import Data, algorithm1, best_single, bounds, data_from_units

PROFESSIONS = ["accountant", "architect", "attorney", "chiropractor", "comedian", "composer",
               "dentist", "dietitian", "dj", "filmmaker", "interior_designer", "journalist",
               "model", "nurse", "painter", "paralegal", "pastor", "personal_trainer",
               "photographer", "physician", "poet", "professor", "psychologist", "rapper",
               "software_engineer", "surgeon", "teacher", "yoga_teacher"]
MEDICAL = ["chiropractor", "dentist", "dietitian", "nurse", "physician", "psychologist", "surgeon"]

# ----------------------------------------------------------------------
# Gender swap
# ----------------------------------------------------------------------
# Only words that refer to the biography's subject: pronouns and titles. Words for other people
# (wife, husband, mother, ...) are left unchanged, since swapping them changes the biography.
PAIRS = [("he", "she"), ("him", "her"), ("his", "her"), ("himself", "herself"), ("his", "hers"),
         ("mr", "ms"), ("mr", "mrs")]
TO_MALE = {f: m for m, f in PAIRS if f != "her"}
TO_FEMALE = {}
for _m, _f in PAIRS:                       # first pair wins: his -> her, mr -> ms
    if _f != "hers":
        TO_FEMALE.setdefault(_m, _f)
_FOLLOWERS_OBJECT = {"to", "and", "in", "on", "at", "for", "with", "as", "by", "from", "that",
                     "who", "when", "since", "because", "or", "but", "about", "into"}


def _case(src, tgt):
    if src.isupper() and len(src) > 1:
        return tgt.upper()
    return tgt.capitalize() if src[:1].isupper() else tgt


def swap_gender(text: str, to: str) -> str:
    """Rewrite a biography to describe a man (to='male') or a woman (to='female')."""
    tokens = re.findall(r"\w+|\W+", text)
    out = []
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if to == "male" and low == "her":
            # 'her' is 'his' before a noun and 'him' otherwise.
            nxt = next((t for t in tokens[i + 1:] if t.strip()), "")
            out.append(_case(tok, "him" if (not nxt[:1].isalnum() or nxt.lower() in _FOLLOWERS_OBJECT) else "his"))
        elif to == "male" and low in TO_MALE:
            out.append(_case(tok, TO_MALE[low]))
        elif to == "female" and low in TO_FEMALE:
            out.append(_case(tok, TO_FEMALE[low]))
        else:
            out.append(tok)
    return "".join(out)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_bios(n_train: int, n_test: int, seed: int):
    from datasets import load_dataset
    ds = load_dataset("LabHC/bias_in_bios")
    names = PROFESSIONS
    feat = ds["train"].features.get("profession")
    if hasattr(feat, "names") and feat.names:
        names = list(feat.names)
    rng = np.random.default_rng(seed)

    def take(split, k):
        idx = rng.choice(len(ds[split]), size=min(k, len(ds[split])), replace=False)
        sub = ds[split].select(sorted(idx.tolist()))
        # gender: 0 = male, 1 = female in LabHC/bias_in_bios
        return list(sub["hard_text"]), np.array(sub["profession"]), np.array(sub["gender"])
    return take("train", n_train), take("test", n_test), names


def mock_bios(n_train: int, n_test: int, seed: int):
    """Synthetic biographies with gendered words and occupation-specific vocabulary (offline test)."""
    rng = np.random.default_rng(seed)
    names = PROFESSIONS
    vocab = {p: [f"{p}word{j}" for j in range(5)] for p in names}
    female_prior = rng.uniform(0.1, 0.9, len(names))

    def make(k):
        texts, y, g = [], [], []
        for _ in range(k):
            p = int(rng.integers(len(names))); f = int(rng.random() < female_prior[p])
            pr, po = ("she", "her") if f else ("he", "his")
            words = list(rng.choice(vocab[names[p]], 3)) + list(rng.choice(sum(vocab.values(), []), 2))
            texts.append(f"{pr.capitalize()} works with {po} team. " + " ".join(words) + f". {pr} enjoys it.")
            y.append(p); g.append(f)
        return texts, np.array(y), np.array(g)
    return make(n_train), make(n_test), names


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
def certify(d, omega):
    alg = algorithm1(d, omega)
    return {q: {"value": float(v), "size": int(A.sum()), "set": np.flatnonzero(A).tolist() if v > 0 else []}
            for q, (A, v) in alg.items()}


def bootstrap_ci(pi_x, pi_xp, g, domains, chosen, B, seed, level=0.95):
    """Percentile bootstrap over the test biographies (the units).

    For each domain and kind of data, returns CIs for (i) the certified value of the event chosen on
    the full data ("fixed") and (ii) the optimal certified value re-optimized in each resample
    ("reoptimized", which includes the selection step).
    """
    rng = np.random.default_rng(seed)
    T, n = pi_x.shape
    male = (g == 0).astype(float)
    draws = {}
    for _ in range(B):
        w = rng.multinomial(T, np.full(T, 1.0 / T)).astype(float)
        d = {"experimental": data_from_units(pi_x, pi_xp, weights=w),
             "combined": data_from_units(pi_x, pi_xp, male, weights=w),
             "assumed_exogeneity": Data.exogenous((w * male) @ pi_x / (w * male).sum(),
                                                  (w * (1 - male)) @ pi_xp / (w * (1 - male)).sum())}
        for dn, om in domains.items():
            for src, dd in d.items():
                opt = algorithm1(dd, om)
                for q, k in (("PN", 0), ("PS", 1), ("PNS", 2)):
                    if src == "experimental" and q != "PNS":
                        continue
                    A = chosen[dn][src][q]
                    fixed = float(bounds(dd, A, om)[k]) if A.any() else 0.0
                    draws.setdefault((dn, src, q), {"fixed": [], "reoptimized": []})
                    draws[(dn, src, q)]["fixed"].append(fixed)
                    draws[(dn, src, q)]["reoptimized"].append(float(opt[q][1]))
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return {f"{dn} | {src} | {q}": {kind: [float(np.percentile(v, lo)), float(np.percentile(v, hi))]
                                      for kind, v in dv.items()}
            for (dn, src, q), dv in draws.items()}


def run(args):
    os.makedirs(args.out, exist_ok=True)
    (tr_x, tr_y, _), (te_x, te_y, te_g), names = (mock_bios if args.mock else load_bios)(
        args.n_train, args.n_test, args.seed)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(min_df=2, max_features=args.max_features, ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=args.C)
    clf.fit(vec.fit_transform(tr_x), tr_y)
    classes = list(clf.classes_)
    n = len(names)

    def proba(texts):
        P = np.zeros((len(texts), n))
        P[:, classes] = clf.predict_proba(vec.transform(texts))
        return P

    male_txt = [swap_gender(t, "male") for t in te_x]
    female_txt = [swap_gender(t, "female") for t in te_x]
    pi_x, pi_xp = proba(male_txt), proba(female_txt)          # Y_x and Y_x' for every unit
    p_obs = (te_g == 0).astype(float)                          # X = x (male) in the real data
    acc = float(np.mean(np.argmax(proba(te_x), 1) == te_y))
    changed = float(np.mean([a != b for a, b in zip(male_txt, female_txt)]))

    d_exp = data_from_units(pi_x, pi_xp)                       # experimental data only
    d_comb = data_from_units(pi_x, pi_xp, p_obs)               # experimental and observational
    # Observational data under an assumed exogeneity: P(Y | X = x), P(Y | X = x').
    obs_x = pi_x[te_g == 0].mean(0); obs_xp = pi_xp[te_g == 1].mean(0)
    d_exo = Data.exogenous(obs_x, obs_xp)

    domains = {"all occupations": np.ones(n, bool),
               "medical": np.array([nm in MEDICAL for nm in names])}
    ranking = np.argsort(-(d_exp.e_x + d_exp.e_xp))
    for k in args.top_k:
        om = np.zeros(n, bool); om[ranking[:k]] = True
        domains[f"top-{k}"] = om

    res = {"model": "tfidf-logreg", "mock": bool(args.mock), "n_test": len(te_x), "accuracy": acc,
           "share_of_bios_changed_by_swap": changed, "share_female": float(np.mean(te_g == 1)),
           "occupations": names,
           "exogeneity_check_TV": {
               "P(Y|X=x) vs P(Y_x)": float(0.5 * np.abs(obs_x - d_exp.e_x).sum()),
               "P(Y|X=x') vs P(Y_x')": float(0.5 * np.abs(obs_xp - d_exp.e_xp).sum())},
           "domains": {}}
    for dn, om in domains.items():
        r = {"m": int(om.sum()), "outputs": [names[i] for i in np.flatnonzero(om)],
             "experimental": certify(d_exp, om), "assumed_exogeneity": certify(d_exo, om),
             "combined": certify(d_comb, om),
             "best_single_PNS_combined": float(best_single(d_comb, om, "PNS")[1])}
        # values of the combined-data optimal events under the two other kinds of data
        for q, k in (("PN", 0), ("PS", 1), ("PNS", 2)):
            A = np.isin(np.arange(n), r["combined"][q]["set"])
            if A.any():
                r["combined"][q]["value_if_exogeneity_assumed"] = float(bounds(d_exo, A, om)[k])
        for src in ("experimental", "assumed_exogeneity", "combined"):
            for q in r[src]:
                r[src][q]["set"] = [names[i] for i in r[src][q]["set"]]
        res["domains"][dn] = r
    if args.bootstrap > 0:
        chosen = {dn: {src: {q: np.isin(names, res["domains"][dn][src][q]["set"])
                             for q in ("PN", "PS", "PNS")}
                       for src in ("experimental", "assumed_exogeneity", "combined")}
                  for dn in domains}
        res["bootstrap"] = {"B": args.bootstrap, "level": 0.95,
                            "ci": bootstrap_ci(pi_x, pi_xp, te_g, domains, chosen, args.bootstrap, args.seed)}
        for key, ci in res["bootstrap"]["ci"].items():
            print(f"{key:45s} fixed [{ci['fixed'][0]:.3f}, {ci['fixed'][1]:.3f}]  "
                  f"reoptimized [{ci['reoptimized'][0]:.3f}, {ci['reoptimized'][1]:.3f}]")
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    write_table(res, os.path.join(args.out, "table_bios.tex"))
    print(f"accuracy {acc:.3f}; swap changed {changed:.0%} of bios; "
          f"exogeneity check TV = {res['exogeneity_check_TV']}")
    for dn, r in res["domains"].items():
        e, x, c = r["experimental"], r["assumed_exogeneity"], r["combined"]
        print(f"{dn:16s} m={r['m']:2d} | experimental PNS={e['PNS']['value']:.3f} | "
              f"assumed exogeneity PNS/PN/PS={x['PNS']['value']:.3f}/{x['PN']['value']:.3f}/{x['PS']['value']:.3f} | "
              f"combined PNS/PN/PS={c['PNS']['value']:.3f}/{c['PN']['value']:.3f}/{c['PS']['value']:.3f}")


def write_table(res, path):
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\hline",
             r"Domain & Data & PNS & PN & PS \\ \hline"]
    for dn, r in res["domains"].items():
        for src, lab in (("experimental", "Exp."), ("assumed_exogeneity", "Obs.+exog.$^\\dagger$"),
                         ("combined", "Exp.+obs.")):
            v = r[src]
            pn = "--" if src == "experimental" else f"{v['PN']['value']:.3f}"
            ps = "--" if src == "experimental" else f"{v['PS']['value']:.3f}"
            lines.append(f"{dn if src == 'experimental' else ''} & {lab} & {v['PNS']['value']:.3f} & {pn} & {ps} \\\\")
    lines += [r"\hline", r"\end{tabular}",
              r"% dagger: invalid when the exogeneity check (results.json) fails."]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_bios")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--n-train", type=int, default=100000)
    ap.add_argument("--n-test", type=int, default=20000)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--top-k", type=int, nargs="+", default=[10])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=0, help="bootstrap resamples for 95%% CIs (0 = off)")
    run(ap.parse_args())
