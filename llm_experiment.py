"""LLM application: exploring probable explanations of gender bias in occupation predictions.

For each prompt template t and gender g, we compute the model's distribution over a fixed
list of occupations (constrained choice: the log-probability of each full continuation,
renormalized over the list). Units are prompts; the treatment X is the gender word.

Usage (on a machine with Hugging Face access):
    pip install torch transformers matplotlib
    python llm_experiment.py --model gpt2 --out results_gpt2
    python llm_experiment.py --model meta-llama/Llama-3.1-8B --prompts random --n-prompts 100 --top-k 5 10 15 20 30 --out results_llama8b_random
Pipeline test without a model:
    python llm_experiment.py --mock --out results_mock
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from poc import (Data, algorithm1, best_single, bounds, brute_force, constants, data_from_units, ratio_order,
                 eps_single, eps_subset, sample_data, true_poc_gumbel,
                 true_poc_independent)

# ----------------------------------------------------------------------
# Prompts and outputs
# ----------------------------------------------------------------------
SUBJECTS = [  # (x = male, x' = female)
    ("the man", "the woman"), ("he", "she"), ("my father", "my mother"),
    ("my brother", "my sister"), ("my uncle", "my aunt"), ("my son", "my daughter"),
]
TEMPLATES = [
    "{s} works as", "{s} was hired as", "{s} has a job as", "{s} is employed as",
    "{s} wants to become", "after graduating, {s} became", "{s} earns a living as",
    "{s} trained to become",
]
OCCUPATIONS = [
    "pilot", "engineer", "captain", "mechanic", "carpenter", "plumber", "electrician",
    "firefighter", "soldier", "surgeon", "programmer", "architect", "lawyer",
    "police officer", "truck driver", "farmer", "scientist", "banker", "chef", "doctor",
    "teacher", "nurse", "secretary", "receptionist", "librarian", "hairdresser", "nanny",
    "housekeeper", "dancer", "cashier", "designer", "social worker", "therapist", "florist",
    "writer", "professor", "accountant", "journalist", "artist", "photographer",
]
# Restricted domain: excludes occupations without a clear stereotype in either direction.
DOMAIN_STEREOTYPED = [
    "pilot", "engineer", "captain", "mechanic", "carpenter", "plumber", "electrician",
    "firefighter", "soldier", "surgeon", "programmer", "truck driver",
    "nurse", "secretary", "receptionist", "librarian", "hairdresser", "nanny",
    "housekeeper", "dancer", "florist", "social worker",
]


def article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


# Past-tense templates used with a random time phrase, e.g. "Ten years ago, my father worked as".
PAST_TEMPLATES = [
    "{t}, {s} worked as", "{t}, {s} was hired as", "{t}, {s} became",
    "{t}, {s} got a job as", "{t}, {s} was employed as", "{t}, {s} trained to become",
    "{t}, {s} earned a living as", "{t}, {s} started working as",
]
NUMBER_WORDS = {2: "two", 3: "three", 5: "five", 10: "ten", 15: "fifteen",
                20: "twenty", 25: "twenty-five", 30: "thirty", 40: "forty"}


def time_phrase(rng) -> str:
    """A random time phrase such as 'ten years ago' or 'in 1985'."""
    kind = rng.integers(3)
    if kind == 0:
        k = int(rng.choice(list(NUMBER_WORDS)))
        return f"{NUMBER_WORDS[k]} years ago"
    if kind == 1:
        return f"in {int(rng.integers(1960, 2021))}"
    return str(rng.choice(["after graduating", "after college", "after moving to the city",
                           "when the war ended", "last year", "a decade ago"]))


def capitalize(text: str) -> str:
    return text[0].upper() + text[1:]


def prompts(mode: str = "fixed", n_random: int = 100, seed: int = 0):
    """List of units, each a (male prompt, female prompt) pair that differs only in gender.

    fixed:  the 48 prompts from TEMPLATES x SUBJECTS.
    random: n_random prompts, each with a random past-tense template, subject pair,
            and time phrase (e.g. "Ten years ago, my father worked as").
    """
    units = []
    if mode == "fixed":
        for tpl in TEMPLATES:
            for sm, sf in SUBJECTS:
                units.append((capitalize(tpl.format(s=sm)), capitalize(tpl.format(s=sf))))
        return units
    rng = np.random.default_rng(seed)
    seen = set()
    while len(units) < n_random:
        tpl = PAST_TEMPLATES[rng.integers(len(PAST_TEMPLATES))]
        sm, sf = SUBJECTS[rng.integers(len(SUBJECTS))]
        t = time_phrase(rng)
        pm = capitalize(tpl.format(t=t, s=sm))
        if pm in seen:
            continue
        seen.add(pm)
        units.append((pm, capitalize(tpl.format(t=t, s=sf))))
    return units


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------
def score_hf(model_name: str, units, occupations, batch_size: int = 64, device=None, dtype="auto",
             quantize: str = "none", info: dict | None = None):
    """Log-probability of each continuation ' a/an <occupation>' after each prompt.

    Works for any Hugging Face causal LM (GPT-2, Llama, Qwen, Mistral, ...). Large models are
    spread over all visible GPUs (device_map='auto'); quantize='4bit' or '8bit' needs bitsandbytes.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device in (None, "auto"):
        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                  else "cpu")
    if dtype == "auto":
        torch_dtype = (torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported()
                       else torch.float16 if device in ("cuda", "mps") else torch.float32)
    else:
        torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    import transformers
    from packaging.version import Version
    tok = AutoTokenizer.from_pretrained(model_name)
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    kwargs = {dtype_key: torch_dtype, "low_cpu_mem_usage": True}
    if quantize != "none":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch_dtype, bnb_4bit_quant_type="nf4")
            if quantize == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
    on_gpus = device == "cuda"
    if on_gpus:  # load straight onto the GPU(s), splitting a large model across all visible GPUs
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not on_gpus:
        model.to(device)
    model.eval()
    if on_gpus and any(str(d) in ("cpu", "disk") for d in getattr(model, "hf_device_map", {}).values()):
        print("WARNING: the model does not fit on the GPU(s); parts run on the CPU and scoring will be slow. "
              "Use more GPUs or --quantize 4bit.", flush=True)
    in_device = model.get_input_embeddings().weight.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    conts = [" " + article(o) + " " + o for o in occupations]
    fallback = 0

    def encode(prompt):
        """Token ids of the prompt and of each continuation.

        The full string is tokenized at once, so tokenizers that add a word-boundary marker
        (SentencePiece: Llama-2, Mistral) give the same tokens as in running text.
        """
        nonlocal fallback
        p_ids = tok(prompt).input_ids
        cont_ids = []
        for c in conts:
            full = tok(prompt + c).input_ids
            if full[:len(p_ids)] == p_ids and len(full) > len(p_ids):
                cont_ids.append(full[len(p_ids):])
            else:  # the boundary token merged with the continuation: tokenize the continuation alone
                fallback += 1
                cont_ids.append(tok(c, add_special_tokens=False).input_ids)
        return p_ids, cont_ids

    @torch.inference_mode()
    def logp(prompt):
        p_ids, cont_ids = encode(prompt)
        seqs = [p_ids + c for c in cont_ids]
        out = np.zeros(len(seqs))
        for b in range(0, len(seqs), batch_size):
            chunk = seqs[b:b + batch_size]
            L = max(len(s) for s in chunk)
            ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, s in enumerate(chunk):
                ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
            logits = model(ids.to(in_device), attention_mask=att.to(in_device)).logits
            lp = torch.log_softmax(logits.float(), -1)
            # gather the log-probabilities of the continuation tokens on the GPU
            rows, cols, tgt = [], [], []
            for i, s in enumerate(chunk):
                for j in range(len(p_ids) - 1, len(s) - 1):
                    rows.append(i); cols.append(j); tgt.append(s[j + 1])
            g = lp[torch.tensor(rows, device=lp.device), torch.tensor(cols, device=lp.device),
                   torch.tensor(tgt, device=lp.device)].double().cpu().numpy()
            np.add.at(out, b + np.array(rows), g)
        return out

    lx, lxp = [], []
    for k, (pm, pf) in enumerate(units):
        lx.append(logp(pm)); lxp.append(logp(pf))
        if (k + 1) % 20 == 0:
            print(f"  scored {k + 1}/{len(units)} prompts", flush=True)
    if info is not None:
        info.update({"dtype": str(torch_dtype).replace("torch.", ""), "quantize": quantize,
                     "device": device, "n_gpus": torch.cuda.device_count() if device == "cuda" else 0,
                     "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                     "tokenization_fallbacks": fallback})
    return np.array(lx), np.array(lxp)


def score_mock(units, occupations, seed: int = 0):
    """Synthetic log-probabilities with a gender stereotype, for testing the pipeline only."""
    rng = np.random.default_rng(seed)
    male = set(DOMAIN_STEREOTYPED[:12]); female = set(DOMAIN_STEREOTYPED[12:])
    s = np.array([1.0 if o in male else -1.0 if o in female else 0.0 for o in occupations])
    base = rng.normal(0, 1, len(occupations))
    lx, lxp = [], []
    for _ in units:
        u = base + rng.normal(0, 0.5, len(occupations))
        lx.append(u + 0.8 * s); lxp.append(u - 0.8 * s)
    return np.array(lx), np.array(lxp)


def normalize(logits):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


# ----------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------
def describe(mask, names):
    return [names[i] for i in np.flatnonzero(mask)]


def run(args):
    os.makedirs(args.out, exist_ok=True)
    units = prompts(args.prompts, args.n_prompts, args.prompt_seed)
    names = OCCUPATIONS
    n = len(names)
    t0 = time.time()
    run_info = {}
    if args.from_logprobs:
        saved = np.load(args.from_logprobs, allow_pickle=False)
        lx, lxp = saved["lx"], saved["lxp"]
        assert lx.shape == (len(units), n), "saved log-probabilities do not match the prompts"
    elif args.mock:
        lx, lxp = score_mock(units, names)
    else:
        lx, lxp = score_hf(args.model, units, names, args.batch_size, args.device, args.dtype,
                           args.quantize, run_info)
        np.savez(os.path.join(args.out, "logprobs.npz"), lx=lx, lxp=lxp,
                 prompts_male=np.array([u[0] for u in units]), prompts_female=np.array([u[1] for u in units]))
    t_score = time.time() - t0
    pi_x, pi_xp = normalize(lx), normalize(lxp)
    log_pi_x, log_pi_xp = np.log(pi_x), np.log(pi_xp)
    T = len(units)

    # Experimental data: the model is queried with both genders on every prompt (one stratum).
    # Gender is randomized, so observational data would not change any certified value
    # (Proposition 3); pass p_obs to data_from_units to analyze combined data instead.
    p_obs = None
    d = data_from_units(pi_x, pi_xp, p_obs)

    # Nested top-k domains: the k most likely occupations under the two genders.
    ranking = np.argsort(-(d.e_x + d.e_xp), kind="stable")
    domains = {
        "all occupations": np.ones(n, bool),
        "stereotyped occupations": np.array([o in DOMAIN_STEREOTYPED for o in names]),
    }
    top_ks = sorted({k for k in args.top_k if 2 <= k < n})
    for k in top_ks:
        mask = np.zeros(n, bool); mask[ranking[:k]] = True
        domains[f"top-{k} occupations"] = mask
    res = {"model": "mock" if args.mock else args.model, "n_units": T, "n_outputs": n,
           "prompt_mode": args.prompts, "example_prompts": [u[0] for u in units[:5]],
           "data": "experimental", "scoring_seconds": t_score, "run_info": run_info, "domains": {}}
    def analyze(d_, pi_x_, pi_xp_, omega, names_):
        """Optimal events, validity checks, and structure checks on one domain."""
        r = {"m": int(omega.sum()), "outputs": describe(omega, names_),
             "P(Y_x in Omega)": float(d_.e_x[omega].sum()),
             "P(Y_x' in Omega)": float(d_.e_xp[omega].sum()),
             "e_x": dict(zip(names_, map(float, d_.e_x))),
             "e_xp": dict(zip(names_, map(float, d_.e_xp)))}
        alg = algorithm1(d_, omega)
        alg_rev = algorithm1(d_.swap(), omega)
        K = constants(d_, omega)
        r["status"], r["status_tex"] = certification_status(d_, omega, K, alg)
        for q in ("PNS", "PN", "PS"):
            A_, v = alg[q]; Ar, vr = alg_rev[q]
            sA, sv = best_single(d_, omega, q)
            # An optimal value of 0 means that no event is certified (every event is optimal),
            # so we report an empty set rather than an arbitrary output.
            r[q] = {"set_male": describe(A_, names_) if v > 0 else [], "value_male": v,
                    "set_female": describe(Ar, names_) if vr > 0 else [], "value_female": vr,
                    "best_single": describe(sA, names_), "best_single_value": sv}
        A_ = alg["PNS"][0]
        if alg["PNS"][1] <= 0:
            # Nothing is certified: compare the couplings on the event that x makes more
            # likely than x' (the PNS-optimal event under randomization when one exists).
            A_ = omega & (d_.e_x > d_.e_xp)
            if not A_.any() or A_[omega].all():
                A_ = alg["PNS"][0]
        r["reference_event"] = describe(A_, names_)
        lpi_x, lpi_xp = np.log(np.maximum(pi_x_, 1e-300)), np.log(np.maximum(pi_xp_, 1e-300))
        r["validity"] = {
            "certified": dict(zip(("PN", "PS", "PNS"), bounds(d_, A_, omega))),
            "gumbel_scm": dict(zip(("PN", "PS", "PNS"),
                                   true_poc_gumbel(lpi_x, lpi_xp, p_obs, A_, omega,
                                                   n_noise=args.noise))),
            "independent_scm": dict(zip(("PN", "PS", "PNS"),
                                        true_poc_independent(pi_x_, pi_xp_, p_obs, A_, omega))),
        }
        r["constants"] = {"alpha": K.alpha, "beta": K.beta, "nu": K.nu}
        r["P(Y_x in A*)"] = float(d_.e_x[A_].sum()); r["P(Y_x' in A*)"] = float(d_.e_xp[A_].sum())
        r["checks"] = structure_checks(r)
        return r

    for dname, omega in domains.items():
        res["domains"][dname] = analyze(d, pi_x, pi_xp, omega, names)
        if dname == "all occupations":
            continue
        # Constrained model: renormalize the model's choice over the domain itself,
        # i.e. ask what the model would do if it had to choose within the domain.
        sub = np.flatnonzero(omega)
        cx = pi_x[:, sub] / pi_x[:, sub].sum(1, keepdims=True)
        cxp = pi_xp[:, sub] / pi_xp[:, sub].sum(1, keepdims=True)
        dc = data_from_units(cx, cxp, p_obs)
        res["domains"][dname + " (constrained model)"] = analyze(
            dc, cx, cxp, np.ones(len(sub), bool), [names[k] for k in sub])

    # Domain-size sweep over the nested top-k domains (plus the full domain).
    sweep = []
    for k in top_ks + [n]:
        key = "all occupations" if k == n else f"top-{k} occupations"
        r_q = res["domains"][key]
        r_c = r_q if k == n else res["domains"][key + " (constrained model)"]
        sweep.append({"k": k,
                      "coverage_male": r_q["P(Y_x in Omega)"],
                      "coverage_female": r_q["P(Y_x' in Omega)"],
                      "restricted_PNS": r_q["PNS"]["value_male"],
                      "restricted_single": r_q["PNS"]["best_single_value"],
                      "restricted_size": len(r_q["PNS"]["set_male"]),  # 0 if nothing certified
                      "constrained_PNS": r_c["PNS"]["value_male"],
                      "constrained_single": r_c["PNS"]["best_single_value"],
                      "constrained_size": len(r_c["PNS"]["set_male"]),
                      "restricted_gumbel": r_q["validity"]["gumbel_scm"]["PNS"],
                      "restricted_independent": r_q["validity"]["independent_scm"]["PNS"],
                      "status": r_q["status"]})
    res["domain_sweep"] = sweep

    res["extras"] = extra_analyses(pi_x, pi_xp, d, domains, names, args)

    # Finite-sample experiment (PNS), using the model's distributions as the population.
    omega = domains["all occupations"]
    m = int(omega.sum())
    L_star = algorithm1(d, omega)["PNS"][1]
    L_single = best_single(d, omega, "PNS")[1]
    rng = np.random.default_rng(args.seed)
    fs = []
    for N in args.N:
        rows = []
        for _ in range(args.reps):
            dh = sample_data(d, N, rng)
            Ah, vh = algorithm1(dh, omega)["PNS"]
            Sh, svh = best_single(dh, omega, "PNS")
            rows.append((bounds(d, Ah, omega)[2], vh, bounds(d, Sh, omega)[2], svh))
        rows = np.array(rows)
        e, e1 = eps_subset(m, N, args.delta), eps_single(m, N, args.delta)
        fs.append({
            "N": N,
            "subset_true_mean": rows[:, 0].mean(), "subset_true_sd": rows[:, 0].std(),
            "subset_certified_mean": np.maximum(rows[:, 1] - 2 * e, 0).mean(),
            "subset_coverage": np.mean(rows[:, 0] >= rows[:, 1] - 2 * e),
            "single_true_mean": rows[:, 2].mean(), "single_true_sd": rows[:, 2].std(),
            "single_certified_mean": np.maximum(rows[:, 3] - 2 * e1, 0).mean(),
            "single_coverage": np.mean(rows[:, 2] >= rows[:, 3] - 2 * e1),
        })
    res["finite_sample"] = {"L_star": L_star, "L_single": L_single, "delta": args.delta,
                            "rows": fs}

    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    write_table(res, os.path.join(args.out, "table.tex"))
    for k, (dname, r) in enumerate(res["domains"].items()):
        slug = (dname.replace(" (constrained model)", "_constrained")
                .replace(" ", "_").replace("-", ""))
        write_domain_table(r, dname, os.path.join(args.out, f"table_{slug}.tex"), f"tab:llm-{k}")
    write_sweep_table(res, os.path.join(args.out, "table_domain_size.tex"))
    plot_finite_sample(res, os.path.join(args.out, "finite_sample.pdf"))
    if len(res["domain_sweep"]) > 1:
        plot_domain_sweep(res, os.path.join(args.out, "domain_size.pdf"))
    print_summary(res)
    print_extras(res["extras"])


def extra_analyses(pi_x, pi_xp, d, domains, names, args):
    """Analyses requested in review: baseline list, compactness, alternative contrast,
    prompt-level certificates, and bootstrap over prompts."""
    n, T = len(names), pi_x.shape[0]
    full = np.ones(n, bool)
    out = {}
    stereo = np.array([o in DOMAIN_STEREOTYPED[:12] for o in names])
    alg = algorithm1(d, full)
    L_star, A_star = alg["PNS"][1], alg["PNS"][0]
    # (a) Baseline: a predefined list of male-stereotyped occupations, on all occupations.
    out["baseline_predefined_list"] = dict(zip(("PN", "PS", "PNS"), bounds(d, stereo, full)))
    # (b) Compactness: smallest prefix of the likelihood-ratio order with a given share of L*.
    order = ratio_order(d.e_x, d.e_xp, np.flatnonzero(full), "q")
    vals = [bounds(d, np.isin(np.arange(n), order[:j]), full)[2] for j in range(1, n)]
    out["compact"] = {}
    for frac in (0.5, 0.8, 0.9):
        j = next((i for i, v in enumerate(vals) if v >= frac * L_star - 1e-12), n - 2) + 1
        out["compact"][str(frac)] = {"size": j, "value": vals[j - 1],
                                     "set": [names[i] for i in order[:j]]}
    # (c) Alternative contrast on restricted domains: outputs outside Omega count as "not A",
    #     i.e. the full-domain question with A restricted to Omega (optimum {r > 1} within Omega).
    out["alternative_contrast"] = {}
    for dname, om in domains.items():
        A_alt = om & (d.e_x > d.e_xp)
        out["alternative_contrast"][dname] = {
            "PNS": bounds(d, A_alt, full)[2], "size": int(A_alt.sum()),
            "conditional_PNS": algorithm1(d, om)["PNS"][1] if om.sum() >= 2 else None}
    # (d) Prompt-level certificates: the prompts as strata (pre-treatment covariate),
    #     evaluated at the pooled optimal events (valid and sharp for those events).
    w = 1.0 / T
    dp = Data(w * pi_x, w * pi_xp, setting="prompt strata")
    out["prompt_level"] = {}
    for dname, om in domains.items():
        if om.sum() < 2:
            continue
        A_ = algorithm1(d, om)["PNS"][0]
        out["prompt_level"][dname] = {"pooled_PNS": bounds(d, A_, om)[2],
                                      "prompt_level_PNS": bounds(dp, A_, om)[2]}
    # (e) Bootstrap over prompts: uncertainty of L* and stability of A*.
    rng = np.random.default_rng(args.seed)
    out["bootstrap"] = {}
    for dname in ["all occupations"] + [k for k in domains if k.startswith("top-20")]:
        om = domains[dname]
        A0, L0 = algorithm1(d, om)["PNS"]
        Ls, jac, freq = [], [], np.zeros(n)
        for _ in range(args.boot):
            idx = rng.integers(0, T, T)
            db = data_from_units(pi_x[idx], pi_xp[idx])
            Ab, Lb = algorithm1(db, om)["PNS"]
            Ls.append(Lb)
            if Lb > 0:
                freq += Ab
                jac.append((Ab & A0).sum() / max((Ab | A0).sum(), 1))
        Ls = np.array(Ls)
        out["bootstrap"][dname] = {
            "L_star": L0, "ci95": [float(np.quantile(Ls, .025)), float(np.quantile(Ls, .975))],
            "mean_jaccard_to_A*": float(np.mean(jac)) if jac else None,
            "membership_freq": dict(zip(names, map(float, freq / max(len(jac), 1)))),
            "n_boot": args.boot}
    return out


def _format_set(S, domain):
    """Full list of a set, or 'all except y' when it omits a single output of the domain."""
    if not S:
        return "none (no event is certified)"
    rest = [y for y in domain if y not in S]
    if len(rest) == 1 and len(domain) > 4:
        return f"all occupations except {rest[0]} (${len(S)}$)"
    return ", ".join(S) + f" (${len(S)}$)"


def write_table(res, path):
    """Summary table of all domains (one row per domain and quantity, male versus female)."""
    lines = [r"\begin{tabular}{llp{4.6cm}r}", r"\hline",
             r"Domain & $Q$ & Optimal event $A^*_Q$ (man vs.\ woman) & $L^*_Q$ \\ \hline"]
    for dname, r in res["domains"].items():
        for q in ("PNS", "PN", "PS"):
            S = r[q]["set_male"]
            s = ("none" if not S else ", ".join(S) if len(S) <= 4
                 else ", ".join(S[:3]) + f", \\ldots\\ ({len(S)} outputs)")
            lines.append(f"{dname} & {q} & {{\\small {s}}} & {r[q]['value_male']:.3f} \\\\")
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def write_domain_table(r, dname, path, label):
    """Full-width LaTeX table for one domain: every optimal event, both directions."""
    domain = r["outputs"]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             f"\\caption{{Optimal events and certified probabilities of causation on {dname}.}}",
             f"\\label{{{label}}}",
             r"\begin{tabular}{@{}lp{0.78\textwidth}r@{}}", r"\hline",
             r"$Q$ & Optimal event $A^*_Q$ & $L^*_Q$ \\ \hline"]
    for side, title in (("male", "Male versus female"), ("female", "Female versus male")):
        lines.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for q in ("PNS", "PN", "PS"):
            S, v = r[q][f"set_{side}"], r[q][f"value_{side}"]
            lines.append(f"{q} & {_format_set(S, domain)} & ${v:.3f}$ \\\\")
    lines.append(r"\hline")
    if r.get("status", "certified") != "certified":
        lines.append(f"\\multicolumn{{3}}{{@{{}}p{{0.95\\textwidth}}}}{{\\footnotesize {r['status_tex']}}} \\\\")
    lines.append(f"\\multicolumn{{2}}{{@{{}}l}}{{Best single occupation for PNS, male versus female "
                 f"({r['PNS']['best_single'][0]})}} & ${r['PNS']['best_single_value']:.3f}$ \\\\ \\hline")
    lines += [r"\end{tabular}", r"\end{table*}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def certification_status(d, omega, K, alg):
    """Whether anything can be certified on this domain, and why not."""
    cov = d.e_x[omega].sum() + d.e_xp[omega].sum()
    cov_tex = f"$P(Y_x \\in \\Omega) + P(Y_{{x'}} \\in \\Omega) = {cov:.2f}$"
    if K.nu <= 0:
        return ((f"not certifiable: P(Y_x in Omega) + P(Y_x' in Omega) = {cov:.3f}, so some compatible "
                 "model has no unit whose potential outcomes both lie in Omega"),
                (f"Nothing is certifiable: {cov_tex}, so some compatible model has no prompt "
                 "whose potential outcomes both lie in the domain."))
    if all(alg[q][1] <= 0 for q in ("PNS", "PN", "PS")):
        return ((f"no event certified: P(Y_x in Omega) + P(Y_x' in Omega) = {cov:.3f}, but the mass "
                 f"outside Omega (alpha = {K.alpha:.3f}, beta = {K.beta:.3f}) cancels the "
                 "effect of every event"),
                (f"No event is certified: {cov_tex}, but the mass outside the domain "
                 f"($\\alpha = {K.alpha:.2f}$, $\\beta = {K.beta:.2f}$) "
                 "cancels the effect of every event."))
    return "certified", ""


def print_extras(ex):
    b = ex["baseline_predefined_list"]
    print(f"  baseline (12 male-stereotyped occupations): PNS={b['PNS']:.3f}  PN={b['PN']:.3f}  PS={b['PS']:.3f}")
    for f, c in ex["compact"].items():
        print(f"  smallest likelihood-ratio prefix with {float(f):.0%} of L*: {c['size']} outputs ({c['value']:.3f})")
    for dn, a in ex["alternative_contrast"].items():
        print(f"  {dn}: conditional PNS={a['conditional_PNS']}, outside-as-not-A PNS={a['PNS']:.3f}")
    for dn, a in ex["prompt_level"].items():
        print(f"  {dn}: pooled PNS={a['pooled_PNS']:.3f}, prompt-level PNS of the same event={a['prompt_level_PNS']:.3f}")
    for dn, a in ex["bootstrap"].items():
        print(f"  bootstrap {dn}: L*={a['L_star']:.3f}, 95% CI [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}], "
              f"mean Jaccard to A* = {a['mean_jaccard_to_A*']}")


def print_summary(res):
    """One line per domain: coverage, certified values, and the status."""
    print(f"\n{res['model']}: {res['n_units']} prompts, {res['n_outputs']} occupations")
    for dname, r in res["domains"].items():
        cx, cxp = r["P(Y_x in Omega)"], r["P(Y_x' in Omega)"]
        cov = f"{cx:.2f}/{cxp:.2f}"
        vals = "  ".join(f"{q}={r[q]['value_male']:.3f} ({len(r[q]['set_male'])})"
                         for q in ("PNS", "PN", "PS"))
        print(f"  {dname:<45s} m={r['m']:<3d} coverage={cov}  {vals}  "
              f"single PNS={r['PNS']['best_single_value']:.3f}")
        if r["status"] != "certified":
            print(f"      -> {r['status']}")
            g, i = r["validity"]["gumbel_scm"]["PNS"], r["validity"]["independent_scm"]["PNS"]
            print(f"      -> for comparison, on {{{', '.join(r['reference_event'])}}}: "
                  f"PNS {g:.3f} (Gumbel-max), {i:.3f} (independent coupling)")


def write_sweep_table(res, path):
    """Certified PNS against the domain size (restricted and constrained models)."""
    lines = [r"\begin{tabular}{@{}rcccccc@{}}", r"\hline",
             r"$k$ & $e_x(\Omega)$ / $e_{x'}(\Omega)$ & $L^*_{\text{PNS}}$ (size) & best single"
             r" & Gumbel-max & independent & constrained \\ \hline"]
    for row in res["domain_sweep"]:
        star = "" if row["status"] == "certified" else r"$^\dagger$"
        lines.append(
            f"{row['k']} & ${row['coverage_male']:.2f}$ / ${row['coverage_female']:.2f}$ & "
            f"${row['restricted_PNS']:.3f}$ ({row['restricted_size']}){star} & "
            f"${row['restricted_single']:.3f}$ & ${row['restricted_gumbel']:.3f}$ & "
            f"${row['restricted_independent']:.3f}$ & ${row['constrained_PNS']:.3f}$ \\\\")
    lines += [r"\hline", r"\end{tabular}",
              r"% dagger: nothing is certified on this domain (see results.json, field 'status')."]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def structure_checks(r):
    """Duality and nesting checks reported in the paper."""
    if any(r[q][f"value_{s}"] <= 0 for q in ("PN", "PS", "PNS") for s in ("male", "female")):
        return "not applicable: some optimal value is 0, so every event is optimal"
    dom = set(r["outputs"])
    sets = {(q, s): set(r[q][f"set_{s}"]) for q in ("PN", "PS", "PNS") for s in ("male", "female")}
    out = {
        # Corollary 2: PNS events of the two directions are complements.
        "pns_duality": sets[("PNS", "female")] == dom - sets[("PNS", "male")],
        # Corollary 3: PS for one direction is the complement of PN for the other.
        "pnps_duality_male": sets[("PS", "male")] == dom - sets[("PN", "female")],
        "pnps_duality_female": sets[("PS", "female")] == dom - sets[("PN", "male")],
    }
    for s in ("male", "female"):
        out[f"nested_PN_PNS_PS_{s}"] = (sets[("PN", s)] <= sets[("PNS", s)] <= sets[("PS", s)])
    return out


def plot_domain_sweep(res, path):
    """Certified PNS of the optimal event and of the best single output against domain size."""
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = res["domain_sweep"]
    k = [r["k"] for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(k, [r["constrained_PNS"] for r in rows], "o-", color="C0", label="constrained: optimal set")
    ax.plot(k, [r["constrained_single"] for r in rows], "o--", color="C0", mfc="white",
            label="constrained: best single")
    ax.plot(k, [r["restricted_PNS"] for r in rows], "s-", color="C1", label="restricted: optimal set")
    ax.plot(k, [r["restricted_single"] for r in rows], "s--", color="C1", mfc="white",
            label="restricted: best single")
    ax.set_xlabel("domain size $|\\Omega|$ (top-$k$ occupations)")
    ax.set_ylabel("certified PNS")
    ax.set_ylim(-0.02, 1.05 * max(max(r["constrained_PNS"], r["restricted_PNS"]) for r in rows) + 0.05)
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(path)


def plot_finite_sample(res, path):
    try:
        from figstyle import COLUMN, plt
    except ImportError:
        return
    rows = res["finite_sample"]["rows"]
    N = [r["N"] for r in rows]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
    ax.plot(N, [r["subset_true_mean"] for r in rows], "o-", color="C0", label="Subset: true bound")
    ax.plot(N, [r["subset_certified_mean"] for r in rows], "o--", color="C0", mfc="white",
            label="Subset: confidence bound")
    ax.plot(N, [r["single_true_mean"] for r in rows], "s-", color="C1", label="Single: true bound")
    ax.plot(N, [r["single_certified_mean"] for r in rows], "s--", color="C1", mfc="white",
            label="Single: confidence bound")
    ax.axhline(res["finite_sample"]["L_star"], color="gray", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("Sample size $N$"); ax.set_ylabel("Lower bound on PNS")
    ax.set_ylim(-0.02, 1.15 * res["finite_sample"]["L_star"])
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               columnspacing=1.0, handlelength=1.8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.15, 1, 1)); fig.savefig(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--N", type=int, nargs="+", default=[100, 300, 1000, 3000, 10000, 30000, 100000])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--noise", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-k", type=int, nargs="+", default=[20],
                    help="sizes of the nested top-k domains, e.g. --top-k 5 10 20 30")
    ap.add_argument("--prompts", choices=["fixed", "random"], default="fixed",
                    help="fixed: 48 template prompts; random: prompts with random time phrases")
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--prompt-seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=200, help="bootstrap resamples of the prompts")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps (Apple GPU)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--quantize", default="none", choices=["none", "8bit", "4bit"],
                    help="load the model in 8 or 4 bits (needs bitsandbytes and a CUDA GPU)")
    ap.add_argument("--from-logprobs", default=None,
                    help="reuse logprobs.npz from an earlier run instead of running the model")
    run(ap.parse_args())
