#!/usr/bin/env python3
"""
Experiment B, step 3 -- is the English stage needed? A causal ablation test.

The logit lens reads an English stage in layers 30-90% deep. This script removes exactly what the lens
reads there and measures whether the model still produces the Tamil answer.

For every concept and layer in the window, the residual stream at the answer positions is projected
onto the orthogonal complement of the English word's readout directions: the output-matrix rows of the
word's whole-word tokens (as in Experiment B's strict measure), scaled by the final normalization gain.
After the projection the lens gives those tokens a logit of zero at every ablated layer.

Conditions (same prompts as latent_language.py, same seed, teacher forcing):
  none        no intervention (should reproduce Experiment B's accuracy exactly)
  english     remove the concept's English word directions
  unrelated   remove the directions of an unrelated English word (same kind and number of directions)
  tamil       remove the directions of the Tamil answer's first token (positive control: should hurt)

Per item: word correct (every target token is the model's top-1), mean log-probability of the target
tokens, and the English peak that the lens reads in the window. The key comparison is english vs.
unrelated (paired Wilcoxon on log-probability; exact binomial test on items that change correctness).

Usage (NVIDIA GPU recommended):
  python causal_ablation.py --models sarvamai/sarvam-1 google/gemma-3-1b-pt meta-llama/Llama-3.2-3B
  python causal_ablation.py --models google/gemma-3-4b-pt --offload
Outputs (in --out, default results_causal): causal_items.csv, causal_summary.csv, run_info.json
"""
import argparse
import csv
import json
import os
import random
import re
import time

import numpy as np
import torch

import latent_language as ll  # same word list, prompts and tokenization (also applies its Windows fixes)

CONDITIONS = ["none", "english", "unrelated", "tamil"]
TASKS = ["cloze", "translation", "repetition"]


def find_layers(model, n_layers):
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == n_layers:
            size = sum(p.numel() for p in mod.parameters())
            if best is None or size > best[1]:
                best = (mod, size, name)
    if best is None:
        raise RuntimeError("could not find the list of decoder layers")
    return best[0]


def norm_gain(norm, d):
    w = getattr(norm, "weight", None)
    if w is None:
        return torch.ones(d)
    if w.device.type == "meta":
        raise RuntimeError("final normalization weights were offloaded; rerun without --offload or with a larger --gpu_gb")
    w = w.detach().float().cpu()
    if "gemma" in type(norm).__name__.lower():  # Gemma RMSNorm scales by (1 + weight)
        w = 1.0 + w
    return w


def offload_map(model_id, args, dtype):
    """Device map for --offload: middle layers may go to CPU RAM, but the embeddings, the final
    normalization and the output layer stay on the GPU, because their weights are read directly."""
    from accelerate import infer_auto_device_map, init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(model_id)
    with init_empty_weights():
        empty = AutoModelForCausalLM.from_config(cfg)
    dm = infer_auto_device_map(empty, max_memory={0: f"{args.gpu_gb}GiB", "cpu": f"{args.cpu_gb}GiB"},
                               no_split_module_classes=getattr(empty, "_no_split_modules", None), dtype=dtype)
    for name in list(dm):
        last = name.split(".")[-1]
        if "lm_head" in name or "embed_tokens" in name or (last.endswith("norm") and ".layers." not in name):
            dm[name] = 0
    for name in ("lm_head",):
        dm.setdefault(name, 0)
    print(f"[offload] {sum(1 for v in dm.values() if v == 'cpu')} module groups in CPU RAM", flush=True)
    return dm


@torch.no_grad()
def run_model(model_id, words, args, info):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\n=== {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    kw = {"dtype": torch.bfloat16 if device == "cuda" else torch.float32}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = "auto"
    elif args.offload and device == "cuda":
        kw["device_map"] = offload_map(model_id, args, kw["dtype"])
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if "device_map" not in kw:
        model.to(device)
    model.eval()
    dev = next(model.parameters()).device
    cfg = model.config
    tcfg = getattr(cfg, "text_config", None) or cfg
    n_layers = tcfg.num_hidden_layers
    layers = find_layers(model, n_layers)
    norm = ll.find_final_norm(model)
    head = model.get_output_embeddings()
    W = head.weight
    d = W.shape[1]
    gain = norm_gain(norm, d)
    softcap = getattr(cfg, "final_logit_softcapping", None) or getattr(tcfg, "final_logit_softcapping", None)
    logit_scale = getattr(cfg, "logit_scale", None) or getattr(tcfg, "logit_scale", None)

    def lens(h):
        logits = head(h.to(W.dtype)).float()
        if logit_scale:
            logits = logits * logit_scale
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return torch.softmax(logits, -1)

    lo = max(1, int(round(args.window[0] * n_layers)))   # hidden_states index (output of layer idx-1)
    hi = int(round(args.window[1] * n_layers))
    ablate_layers = list(range(lo - 1, hi))                # module indices whose outputs are projected
    print(f"[ablate] layers {lo}..{hi} of {n_layers} (window {args.window[0]:.0%}-{args.window[1]:.0%})", flush=True)

    def basis(token_ids):
        if not token_ids:
            return None
        V = W[token_ids].detach().float().cpu() * gain          # readout directions in residual space
        Q, _ = torch.linalg.qr(V.T)                             # [d, k], orthonormal columns
        return Q

    state = {"Q": None, "start": 0, "cache": {}}

    def hook(_mod, _inp, out):
        Q = state["Q"]
        if Q is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        key = (id(Q), h.device)
        if key not in state["cache"]:
            state["cache"] = {key: Q.to(h.device)}
        q = state["cache"][key]
        s = state["start"]
        x = h[:, s:, :].float()
        h[:, s:, :] = (x - (x @ q) @ q.T).to(h.dtype)
        return out

    handles = [layers[i].register_forward_hook(hook) for i in ablate_layers]

    def first_ids(prompt, forms, english=False, strict=False):  # identical to latent_language.py
        ids = set()
        for w in forms:
            _, c, _ = ll.continuation_ids(tok, prompt, w)
            if not c:
                continue
            piece = tok.decode([c[0]]).strip()
            if not piece:
                continue
            if english and not w.strip().lower().startswith(piece.lower()):
                continue
            if english and strict:
                word = w.strip().lower()
                if not (piece.lower() == word or (len(piece) >= 3 and len(piece) >= 0.6 * len(word))):
                    continue
            ids.add(c[0])
        return sorted(ids)

    rows = []
    try:
        for task in args.tasks:
            rng = random.Random(args.seed)
            pool = [i for i, w in enumerate(words) if (w["cloze"] if task == "cloze" else True)]
            items = []
            for i in pool:
                prompt, target = ll.build_prompt(words, i, task, args.n_shots, rng, pool)
                p_ids, t_ids, _ = ll.continuation_ids(tok, prompt, target)
                w = words[i]
                en = first_ids(prompt, [w["en"], " " + w["en"]], english=True, strict=True)
                u = words[(i + 37) % len(words)]["en"]
                un = [t for t in first_ids(prompt, [u, " " + u], english=True, strict=True) if t not in en]
                items.append((i, p_ids, t_ids, en, un))
            for n, (i, p_ids, t_ids, en, un) in enumerate(items):
                if not en or not un or not t_ids:
                    continue
                un = un[:len(en)] if len(un) >= len(en) else un
                bos = [tok.bos_token_id] if tok.bos_token_id is not None and args.add_bos else []
                seq = torch.tensor([bos + p_ids + t_ids], device=dev)
                start = len(bos) + len(p_ids) - 1
                k = len(t_ids)
                tgt = torch.tensor(t_ids, device=dev)
                dirs = {"none": None, "english": basis(en), "unrelated": basis(un), "tamil": basis([t_ids[0]])}
                rec = {"model": model_id, "task": task, "en": words[i]["en"], "ta": words[i]["ta"],
                       "n_target_tokens": k, "n_dirs": len(en)}
                for cond in CONDITIONS:
                    state["Q"], state["start"] = dirs[cond], start
                    out = model(input_ids=seq, output_hidden_states=True)
                    logits = out.logits[0, start:start + k].float()
                    lp = torch.log_softmax(logits, -1).gather(-1, tgt.to(logits.device).view(k, 1)).squeeze(-1)
                    rec[f"correct_{cond}"] = bool((logits.argmax(-1) == tgt.to(logits.device)).all().item())
                    rec[f"logp_{cond}"] = float(lp.mean().item())
                    hs = torch.stack([out.hidden_states[L][0, start:start + k] for L in range(lo, hi + 1)])
                    pe = lens(norm(hs))[..., en].sum(-1)           # [layers, k]
                    rec[f"en_peak_{cond}"] = float(pe.max().item())
                state["Q"] = None
                rows.append(rec)
                if (n + 1) % 25 == 0 or n + 1 == len(items):
                    print(f"  [{task}] {n + 1}/{len(items)} concepts", flush=True)
    finally:
        for h in handles:
            h.remove()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def summarize(rows):
    from scipy.stats import binomtest, wilcoxon
    out = []
    keys = sorted({(r["model"], r["task"]) for r in rows})
    for m, t in keys:
        R = [r for r in rows if r["model"] == m and r["task"] == t]
        s = {"model": m, "task": t, "n": len(R)}
        for c in CONDITIONS:
            s[f"acc_{c}"] = float(np.mean([r[f"correct_{c}"] for r in R]))
            s[f"logp_{c}"] = float(np.mean([r[f"logp_{c}"] for r in R]))
            s[f"en_peak_{c}"] = float(np.mean([r[f"en_peak_{c}"] for r in R]))
        diff = [r["logp_english"] - r["logp_unrelated"] for r in R]
        s["dlogp_english_vs_unrelated"] = float(np.mean(diff))
        try:
            s["p_logp"] = float(wilcoxon(diff).pvalue) if any(diff) else 1.0
        except ValueError:
            s["p_logp"] = float("nan")
        lost = sum(1 for r in R if r["correct_unrelated"] and not r["correct_english"])
        gained = sum(1 for r in R if r["correct_english"] and not r["correct_unrelated"])
        s["items_lost_vs_unrelated"], s["items_gained_vs_unrelated"] = lost, gained
        s["p_acc"] = float(binomtest(lost, lost + gained).pvalue) if lost + gained else 1.0
        base_ok = [r for r in R if r["correct_none"]]
        s["share_of_correct_lost_english"] = (float(np.mean([not r["correct_english"] for r in base_ok]))
                                              if base_ok else float("nan"))
        s["share_of_correct_lost_unrelated"] = (float(np.mean([not r["correct_unrelated"] for r in base_ok]))
                                                if base_ok else float("nan"))
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["sarvamai/sarvam-1", "google/gemma-3-1b-pt"])
    ap.add_argument("--words", default="words_en_ta.csv")
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--window", nargs=2, type=float, default=[0.3, 0.9], help="relative depth of ablated layers")
    ap.add_argument("--n_shots", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7, help="same as latent_language.py so the prompts are identical")
    ap.add_argument("--out", default="results_causal")
    ap.add_argument("--no_bos", dest="add_bos", action="store_false")
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--gpu_gb", type=float, default=6.5)
    ap.add_argument("--cpu_gb", type=float, default=20)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    words = ll.load_words(args.words)
    info = {"date": time.strftime("%Y-%m-%d %H:%M"), "window": args.window, "seed": args.seed,
            "n_shots": args.n_shots, "torch": torch.__version__, "failures": []}
    path_items = os.path.join(args.out, "causal_items.csv")
    rows = []
    if os.path.exists(path_items):  # keep earlier models, replace those rerun now
        with open(path_items, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["model"] in args.models:
                    continue
                for k, v in r.items():
                    if k.startswith("correct_"):
                        r[k] = v == "True"
                    elif k.startswith(("logp_", "en_peak_")):
                        r[k] = float(v)
                rows.append(r)
    for m in args.models:
        t0 = time.time()
        try:
            rows += run_model(m, words, args, info)
            print(f"[done] {m} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            info["failures"].append({"model": m, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"[skip] {m}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            print("\n".join(traceback.format_exc().strip().splitlines()[-10:]), flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if not rows:
        raise SystemExit("no results")
    with open(path_items, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    summ = summarize(rows)
    with open(os.path.join(args.out, "causal_summary.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        wr.writeheader()
        wr.writerows(summ)
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print("\nAccuracy under each condition (english = English stage removed; unrelated / tamil = controls):")
    for s in summ:
        print(f"  {s['model'][:24]:24s} {s['task']:11s} n={s['n']:3d}  acc none={s['acc_none']:.2f} "
              f"english={s['acc_english']:.2f} unrelated={s['acc_unrelated']:.2f} tamil={s['acc_tamil']:.2f} | "
              f"logp eng-unrel={s['dlogp_english_vs_unrelated']:+.3f} (p={s['p_logp']:.1e}) | "
              f"lost/gained vs unrel {s['items_lost_vs_unrelated']}/{s['items_gained_vs_unrelated']} "
              f"(p={s['p_acc']:.1e}) | EN peak {s['en_peak_none']:.2f}->{s['en_peak_english']:.2f}", flush=True)
    print(f"\nSaved to {args.out}/")


if __name__ == "__main__":
    main()
