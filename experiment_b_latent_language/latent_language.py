#!/usr/bin/env python3
"""
Experiment B -- Does the model "think in English" while producing Tamil?

Logit-lens analysis in the style of Wendler et al. (2024). For each concept the prompt is followed by
the target word (teacher forcing); at every layer and every target position the hidden state is
decoded through the model's final norm and output matrix.

Tasks (few-shot prompts built from words_en_ta.csv):
  translation  English word -> Tamil word            (English source word is in the prompt)
  repetition   Tamil word   -> the same Tamil word   (Tamil only; answer is in the prompt)
  cloze        Tamil description -> Tamil word       (Tamil only; answer is NOT in the prompt) <- key test
  en_control   English word -> the same English word (baseline: how readable English is in this model)

Per layer (mean over concepts, 95% CI):
  p_en        P(first token of the English word) at the first answer position
  p_en_any    max over answer positions of P(first token of the English word); catches the English
              concept appearing later while a multi-token Tamil word is being produced
  p_ta        P(first token of the Tamil word, or of an accepted alternative) at the first position
  p_ta_word   per-token geometric mean of P(each correct Tamil token), i.e. whole-word probability;
              fair for byte-level tokenizers whose Tamil words share their first token
  top1_latin / top1_tamil  share of concepts whose top-1 decoded token is Latin / Tamil script
Summary per task: word accuracy (every target token is the final-layer top-1), the peak English signal
in layers 30-90% deep, and that peak relative to the en_control peak (comparable across models).

Usage (NVIDIA GPU recommended):
  python latent_language.py --models google/gemma-3-1b-pt --out results_logit_lens
  python latent_language.py --models google/gemma-3-4b-pt abhinand/tamil-llama-7b-base-v0.1 --load_4bit
"""
import argparse
import csv
import json
import os
import random
import re
import time

import numpy as np
import platform as _platform
_orig_libc_ver = _platform.libc_ver
def _safe_libc_ver(*a, **k):  # Microsoft Store Python: python.exe alias cannot be opened (Errno 22)
    try:
        return _orig_libc_ver(*a, **k)
    except OSError:
        return ("", "")
_platform.libc_ver = _safe_libc_ver
os.environ.setdefault("USE_HUB_KERNELS", "0")
import torch

TAMIL = re.compile(r"[஀-௿]")
LATIN = re.compile(r"^[\sA-Za-z]+$")
DEFAULT_MODELS = ["google/gemma-3-1b-pt", "meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B",
                  "Qwen/Qwen2.5-1.5B", "sarvamai/sarvam-1"]
TASKS = ["translation", "repetition", "cloze", "en_control"]
TITLES = {"translation": "English → Tamil", "repetition": "Tamil → Tamil",
          "cloze": "Tamil description → Tamil", "en_control": "English → English"}


def load_words(path):
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("en") and r.get("ta")]
    out = []
    for r in rows:
        alts = [a.strip() for a in (r.get("alt") or "").split("|") if a.strip()]
        out.append({"en": r["en"].strip(), "ta": r["ta"].strip(), "alts": alts,
                    "cloze": (r.get("cloze_ta") or "").strip()})
    return out


def build_prompt(words, i, task, n_shots, rng, pool):
    others = [j for j in pool if j != i]
    shots = rng.sample(others, min(n_shots, len(others)))
    if task == "cloze":
        parts = [f'விளக்கம்: {words[j]["cloze"]}\nபதில்: "{words[j]["ta"]}"' for j in shots]
        parts.append(f'விளக்கம்: {words[i]["cloze"]}\nபதில்: "')
        return "\n\n".join(parts), words[i]["ta"]
    src, tgt, sf, tf = {"translation": ("English", "தமிழ்", "en", "ta"),
                        "repetition": ("தமிழ்", "தமிழ்", "ta", "ta"),
                        "en_control": ("English", "English", "en", "en")}[task]
    lines = [f'{src}: "{words[j][sf]}" - {tgt}: "{words[j][tf]}"' for j in shots]
    lines.append(f'{src}: "{words[i][sf]}" - {tgt}: "')
    return "\n".join(lines), words[i][tf]


def continuation_ids(tok, prompt, word):
    """Token ids of `word` as the model would produce it right after `prompt`."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    full = tok(prompt + word, add_special_tokens=False)["input_ids"]
    if full[: len(p)] == p and len(full) > len(p):
        return p, full[len(p):], True
    return p, tok(word, add_special_tokens=False)["input_ids"], False  # boundary merged: fall back


def find_final_norm(model):
    for path in ("model.norm", "model.model.norm", "model.language_model.norm", "model.model.language_model.norm",
                 "language_model.model.norm", "transformer.ln_f", "model.final_layernorm",
                 "gpt_neox.final_layer_norm"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not find the final normalisation layer for this architecture")


def script_of(tok, tid, cache):
    if tid not in cache:
        s = tok.decode([tid])
        cache[tid] = "tamil" if TAMIL.search(s) else ("latin" if s.strip() and LATIN.match(s) else "other")
    return cache[tid]


def mean_ci(x):
    x = np.asarray([v for v in x if v == v], float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m = x.mean()
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return float(m), float(m - h), float(m + h)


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
        # no bitsandbytes: bf16 weights, layers that do not fit on the GPU are kept in CPU RAM
        kw["device_map"] = "auto"
        kw["max_memory"] = {0: f"{args.gpu_gb}GiB", "cpu": f"{args.cpu_gb}GiB"}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if "device_map" not in kw:
        model.to(device)
    model.eval()
    dev = next(model.parameters()).device
    norm = find_final_norm(model)
    head = model.get_output_embeddings()
    cfg = model.config
    softcap = getattr(cfg, "final_logit_softcapping", None) or \
        getattr(getattr(cfg, "text_config", None), "final_logit_softcapping", None)

    logit_scale = getattr(cfg, "logit_scale", None) or getattr(getattr(cfg, "text_config", None), "logit_scale", None)

    def lens(h):  # h: [..., d] -> probabilities [..., vocab]
        logits = head(h.to(head.weight.dtype)).float()
        if logit_scale:  # Cohere/Aya multiply the output logits by a constant
            logits = logits * logit_scale
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return torch.softmax(logits, dim=-1)

    translators = None
    if args.tuned_lens:
        safe_m = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
        tl_path = os.path.join(args.tuned_lens, safe_m, "translators.pt")
        if not os.path.exists(tl_path):
            raise FileNotFoundError(f"{tl_path} not found: run train_tuned_lens.py --model {model_id} first")
        ck = torch.load(tl_path, map_location="cpu")
        translators = torch.nn.ModuleList([torch.nn.Linear(ck["d"], ck["d"]) for _ in range(ck["n_layers"])])
        translators.load_state_dict(ck["state_dict"])
        translators = translators.to(dev).float().eval()
        print(f"[lens]  tuned lens loaded from {tl_path}", flush=True)

    def translate(hs):  # hs: [L+1, k, d]; adds the tuned-lens translator to layers 0..L-1
        if translators is None:
            return hs
        out = [hs[l] + translators[l](hs[l].float()).to(hs.dtype) for l in range(hs.shape[0] - 1)]
        return torch.stack(out + [hs[-1]])

    def first_ids(prompt, forms, english=False, strict=False):
        """First-token ids for each surface form, keeping only tokens that really start the word
        (never a bare space or punctuation token, which would add unrelated probability)."""
        ids = set()
        for w in forms:
            _, c, _ = continuation_ids(tok, prompt, w)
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
                    continue  # drop fragments such as "d" for "dog"
            ids.add(c[0])
        return sorted(ids)

    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    renorm_last = None
    script_cache, rows_tok, per_task = {}, [], {}
    for task in args.tasks:
        rng = random.Random(args.seed)
        pool = [i for i, w in enumerate(words) if (w["cloze"] if task == "cloze" else True)]
        if len(pool) < args.n_shots + 2:
            print(f"  [{task}] skipped: not enough concepts", flush=True)
            continue
        items = []
        for i in pool:
            prompt, target = build_prompt(words, i, task, args.n_shots, rng, pool)
            p_ids, t_ids, clean = continuation_ids(tok, prompt, target)
            w = words[i]
            en_first = first_ids(prompt, [w["en"], " " + w["en"]], english=True)
            en_strict = first_ids(prompt, [w["en"], " " + w["en"]], english=True, strict=True)
            # control: an unrelated English word (fixed offset), measured the same way
            u = words[(i + 37) % len(words)]["en"]
            en_rand = [t for t in first_ids(prompt, [u, " " + u], english=True) if t not in en_first]
            en_rand_strict = [t for t in first_ids(prompt, [u, " " + u], english=True, strict=True) if t not in en_strict]
            ta_forms = [w["ta"]] + (w["alts"] if task == "cloze" else [])
            ta_first = first_ids(prompt, ta_forms) if task != "en_control" else []
            items.append((i, p_ids, t_ids, en_first, ta_first, clean, en_rand, en_strict, en_rand_strict))
        first_tok_count = {}
        for it in items:
            if it[2]:
                first_tok_count[it[2][0]] = first_tok_count.get(it[2][0], 0) + 1
        curves = []
        for n, (i, p_ids, t_ids, en_first, ta_first, clean, en_rand, en_strict, en_rand_strict) in enumerate(items):
            bos = [tok.bos_token_id] if tok.bos_token_id is not None and args.add_bos else []
            seq = bos + p_ids + t_ids
            start = len(bos) + len(p_ids) - 1            # position that predicts the first target token
            k = len(t_ids)
            out = model(input_ids=torch.tensor([seq], device=dev), output_hidden_states=True)
            hs = torch.stack([h[0, start:start + k] for h in out.hidden_states])   # [L+1, k, d]
            if renorm_last is None:  # self-check: lens on the last layer must reproduce the real logits
                real = torch.softmax(out.logits[0, start].float(), -1)
                renorm_last = (real - lens(hs[-1, 0])).abs().max().item() > 2e-2
                if renorm_last and (real - lens(norm(hs[-1:])[0, 0])).abs().max().item() > 2e-2:
                    raise RuntimeError("logit lens does not reproduce the model's output; results would be invalid")
                if renorm_last:
                    print("[warn] last hidden state is not normalised in this model; normalising it", flush=True)
                    info.setdefault("warnings", []).append(f"{model_id}: last layer renormalised")
            hs = translate(hs)
            normed = norm(hs) if renorm_last else torch.cat([norm(hs[:-1]), hs[-1:]], 0)
            probs = lens(normed)                                                    # [L+1, k, V]
            tgt = torch.tensor(t_ids, device=probs.device)
            p_tgt = probs.gather(-1, tgt.view(1, k, 1).expand(probs.shape[0], k, 1)).squeeze(-1)  # [L+1, k]
            p_en_pos = probs[:, :, en_first].sum(-1)                                  # [L+1, k]
            nanL = [float("nan")] * probs.shape[0]
            p_strict_pos = probs[:, :, en_strict].sum(-1) if en_strict else None
            p_rs = probs[:, :, en_rand_strict].sum(-1).max(1).values.tolist() if en_rand_strict else nanL
            top1 = probs[:, 0].argmax(-1).tolist()
            word_ok = bool((probs[-1].argmax(-1) == tgt).all().item())
            curves.append({
                "p_en": p_en_pos[:, 0].tolist(),
                "p_en_any": p_en_pos.max(1).values.tolist(),
                "p_en_rand_any": (probs[:, :, en_rand].sum(-1).max(1).values.tolist() if en_rand
                                  else [float("nan")] * probs.shape[0]),
                "p_en_strict": p_strict_pos[:, 0].tolist() if p_strict_pos is not None else nanL,
                "p_en_strict_any": p_strict_pos.max(1).values.tolist() if p_strict_pos is not None else nanL,
                "p_en_rand_strict_any": p_rs,
                "p_ta": probs[:, 0, ta_first].sum(-1).tolist() if ta_first else [float("nan")] * probs.shape[0],
                "p_ta_word": torch.exp(torch.log(p_tgt.clamp_min(1e-12)).mean(1)).tolist(),
                "top1_latin": [script_of(tok, t, script_cache) == "latin" for t in top1],
                "top1_tamil": [script_of(tok, t, script_cache) == "tamil" for t in top1],
                "correct": word_ok, "n_tokens": k, "en": words[i]["en"], "ta": words[i]["ta"],
                "unique_first": first_tok_count.get(t_ids[0], 0) == 1 if t_ids else False,
            })
            w = words[i]
            rows_tok.append({"task": task, "en": w["en"], "ta": w["ta"], "target_tokens": k,
                             "target_pieces": " | ".join(tok.decode([t]) for t in t_ids),
                             "en_first_tokens": " | ".join(tok.decode([t]) for t in en_first),
                             "en_strict_tokens": " | ".join(tok.decode([t]) for t in en_strict),
                             "boundary_clean": clean, "final_word_correct": word_ok})
            if (n + 1) % 25 == 0 or n + 1 == len(items):
                print(f"  [{task}] {n + 1}/{len(items)} concepts", flush=True)
        per_task[task] = curves

    # ---- aggregate ----
    n_layers = len(next(iter(per_task.values()))[0]["p_en"])
    out_rows, summary = [], []
    for task, curves in per_task.items():
        for L in range(n_layers):
            r = {"model": model_id, "task": task, "layer": L, "rel_depth": L / (n_layers - 1)}
            for key in ("p_en", "p_en_any", "p_en_rand_any", "p_en_strict", "p_en_strict_any",
                        "p_en_rand_strict_any", "p_ta", "p_ta_word"):
                r[key], r[key + "_lo"], r[key + "_hi"] = mean_ci([c[key][L] for c in curves])
            r["top1_latin"] = float(np.mean([c["top1_latin"][L] for c in curves]))
            r["top1_tamil"] = float(np.mean([c["top1_tamil"][L] for c in curves]))
            for grp, flag in (("correct", True), ("wrong", False)):
                sel = [c["p_en_any"][L] for c in curves if c["correct"] == flag]
                r[f"p_en_any_{grp}"] = float(np.mean(sel)) if sel else float("nan")
            out_rows.append(r)
    concept_rows = []
    lo_i = max(1, int(round(0.3 * (n_layers - 1))))
    hi_i = int(round(0.9 * (n_layers - 1)))
    for task, curves in per_task.items():
        for c in curves:
            win = c["p_en_strict_any"][lo_i:hi_i + 1]
            win_r = c["p_en_rand_strict_any"][lo_i:hi_i + 1]
            concept_rows.append({"model": model_id, "task": task, "en": c["en"], "ta": c["ta"],
                                 "correct": c["correct"], "n_tokens": c["n_tokens"],
                                 "has_strict_token": not all(v != v for v in win),
                                 "peak_en_strict": max((v for v in win if v == v), default=float("nan")),
                                 "peak_unrelated_strict": max((v for v in win_r if v == v), default=float("nan")),
                                 "peak_layer": (lo_i + int(np.nanargmax(win))) if not all(v != v for v in win) else -1})

    def mw(task):
        """Mann-Whitney U test: is the (strict) English peak higher for correct than wrong answers?"""
        a = [r["peak_en_strict"] for r in concept_rows if r["task"] == task and r["correct"] and r["peak_en_strict"] == r["peak_en_strict"]]
        b = [r["peak_en_strict"] for r in concept_rows if r["task"] == task and not r["correct"] and r["peak_en_strict"] == r["peak_en_strict"]]
        if len(a) < 5 or len(b) < 5:
            return float("nan"), len(a), len(b)
        from scipy.stats import mannwhitneyu
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue), len(a), len(b)

    def wilcoxon_vs_control(task):
        """Is the English peak above the unrelated-word control, concept by concept?"""
        pairs = [(r["peak_en_strict"], r["peak_unrelated_strict"]) for r in concept_rows if r["task"] == task
                 and r["peak_en_strict"] == r["peak_en_strict"] and r["peak_unrelated_strict"] == r["peak_unrelated_strict"]]
        if len(pairs) < 10:
            return float("nan")
        from scipy.stats import wilcoxon
        d = [x - y for x, y in pairs]
        if all(v == 0 for v in d):
            return 1.0
        return float(wilcoxon(d, alternative="greater").pvalue)

    ctrl = [r for r in out_rows if r["task"] == "en_control" and 0.3 <= r["rel_depth"] <= 0.9]
    ctrl_peak = max((r["p_en"] for r in ctrl), default=float("nan"))
    for task, curves in per_task.items():
        tr = [r for r in out_rows if r["task"] == task]
        mid = [r for r in tr if 0.3 <= r["rel_depth"] <= 0.9]
        pk = max(mid, key=lambda r: r["p_en_any"]) if mid else None
        summary.append({
            "model": model_id, "task": task, "concepts": len(curves), "layers": n_layers - 1,
            "word_accuracy": float(np.mean([c["correct"] for c in curves])),
            "mean_target_tokens": float(np.mean([c["n_tokens"] for c in curves])),
            "unique_first_token_share": float(np.mean([c["unique_first"] for c in curves])),
            "peak_mid_p_en_any": pk["p_en_any"] if pk else float("nan"),
            "unrelated_en_at_peak": pk["p_en_rand_any"] if pk else float("nan"),
            "excess_over_unrelated": (pk["p_en_any"] - pk["p_en_rand_any"]) if pk else float("nan"),
            "peak_mid_layer": pk["layer"] if pk else -1,
            "peak_mid_rel_depth": round(pk["rel_depth"], 2) if pk else float("nan"),
            "en_control_peak": ctrl_peak,
            # (English signal - unrelated-word control) / English-control peak: ~0 means no English
            # effect, ~1 means as strong as when the model is actually producing English
            "relative_english": ((pk["p_en_any"] - pk["p_en_rand_any"]) / ctrl_peak)
            if pk and ctrl_peak == ctrl_peak and ctrl_peak > 0 and pk["p_en_rand_any"] == pk["p_en_rand_any"]
            else float("nan"),
            "peak_mid_top1_latin": max((r["top1_latin"] for r in mid), default=float("nan")),
            "final_p_ta_word": tr[-1]["p_ta_word"],
            "peak_mid_p_en_strict_any": max((r["p_en_strict_any"] for r in mid), default=float("nan")),
            "relative_english_strict": ((max((r["p_en_strict_any"] for r in mid), default=float("nan")) -
                                         max((r["p_en_rand_strict_any"] for r in mid), default=0.0)) /
                                        max((r["p_en_strict"] for r in ctrl), default=float("nan"))),
            "share_with_strict_token": float(np.mean([r["has_strict_token"] for r in concept_rows if r["task"] == task])),
            "p_above_unrelated": wilcoxon_vs_control(task),
            "mean_peak_strict_correct": float(np.nanmean([r["peak_en_strict"] for r in concept_rows if r["task"] == task and r["correct"]] or [float("nan")])),
            "mean_peak_strict_wrong": float(np.nanmean([r["peak_en_strict"] for r in concept_rows if r["task"] == task and not r["correct"]] or [float("nan")])),
            "p_correct_vs_wrong": mw(task)[0], "n_correct": mw(task)[1], "n_wrong": mw(task)[2],
            "peak_en_correct": max((r["p_en_any_correct"] for r in mid), default=float("nan")),
            "peak_en_wrong": max((r["p_en_any_wrong"] for r in mid), default=float("nan")),
        })
    os.makedirs(args.out, exist_ok=True)
    for name, rows in ((f"layers_{safe}.csv", out_rows), (f"token_check_{safe}.csv", rows_tok),
                       (f"concepts_{safe}.csv", concept_rows)):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    plot(model_id, out_rows, args, safe)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def plot(model_id, rows, args, safe):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = [t for t in TASKS if any(r["task"] == t for r in rows)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.0 * len(tasks), 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, task in zip(axes, tasks):
        rr = [r for r in rows if r["task"] == task and r["layer"] > 0]  # layer 0 omitted (input echo)
        x = [r["rel_depth"] for r in rr]
        series = [("p_en_strict", "#257de0", "-", "English word (first position, whole-word tokens)"),
                  ("p_en_strict_any", "#257de0", "--", "English word (any position)"),
                  ("p_en_rand_strict_any", "#8a8a8a", ":", "Unrelated English word (control)")]
        if task != "en_control":
            series += [("p_ta_word", "#f47230", "-", "Tamil word (whole word)"),
                       ("p_ta", "#f47230", ":", "Tamil word (first token)")]
        for key, col, ls, lab in series:
            ax.plot(x, [r[key] for r in rr], color=col, lw=2 if ls == "-" else 1.5, ls=ls, label=lab)
            if ls == "-":
                ax.fill_between(x, [r[key + "_lo"] for r in rr], [r[key + "_hi"] for r in rr],
                                color=col, alpha=0.18, lw=0)
        ax.set_title(TITLES[task], fontsize=9)
        ax.set_xlabel("relative layer depth", fontsize=8)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("probability (logit lens)", fontsize=8)
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.suptitle(model_id, fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(args.out, f"plot_{safe}.png"), dpi=200)
    fig.savefig(os.path.join(args.out, f"plot_{safe}.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--words", default="words_en_ta.csv")
    ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    ap.add_argument("--n_shots", type=int, default=4)
    ap.add_argument("--out", default="results_logit_lens")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no_bos", dest="add_bos", action="store_false", help="do not prepend the BOS token")
    ap.add_argument("--load_4bit", action="store_true", help="4-bit loading (pip install bitsandbytes)")
    ap.add_argument("--offload", action="store_true", help="bf16 without bitsandbytes; overflow layers in CPU RAM (slower)")
    ap.add_argument("--gpu_gb", type=float, default=6.5, help="GPU memory to use with --offload")
    ap.add_argument("--cpu_gb", type=float, default=20, help="CPU RAM to use with --offload")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tuned_lens", default=None, help="folder from train_tuned_lens.py; uses the tuned lens instead of the logit lens")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    words = load_words(args.words)
    print(f"[words] {len(words)} pairs, {sum(1 for w in words if w['cloze'])} with Tamil descriptions", flush=True)
    print(f"[gpu]   {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)'}", flush=True)
    info = {"date": time.strftime("%Y-%m-%d"), "words": len(words), "n_shots": args.n_shots, "seed": args.seed,
            "torch": torch.__version__, "lens": "tuned" if args.tuned_lens else "logit", "failures": []}
    summary = []
    for m in args.models:
        try:
            t0 = time.time()
            summary += run_model(m, words, args, info)
            print(f"[done] {m} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            info["failures"].append({"model": m, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"[skip] {m}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            import traceback
            tb = traceback.format_exc()
            print("        --- where it failed (last lines) ---\n" + "\n".join(tb.strip().splitlines()[-12:]), flush=True)
            with open(os.path.join(args.out, "error_log.txt"), "a", encoding="utf-8") as f:
                f.write(f"\n=== {m} ===\n{tb}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    path = os.path.join(args.out, "summary.csv")
    old = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["model"] not in {s["model"] for s in summary}]
    allrows = old + [{k: str(v) for k, v in s.items()} for s in summary]
    if allrows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
            wr.writeheader()
            wr.writerows(allrows)
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print("\nSummary (English peak in layers 30-90% deep; relative = (English - unrelated) / English-control peak):")
    for s in summary:
        print(f"  {s['model']:30s} {s['task']:11s} acc={s['word_accuracy']:.2f}  "
              f"EN strict peak={s['peak_mid_p_en_strict_any']:.3f} rel={s['relative_english_strict']:.2f} "
              f"(p>control={s['p_above_unrelated']:.1e})  correct {s['mean_peak_strict_correct']:.2f} vs wrong "
              f"{s['mean_peak_strict_wrong']:.2f} (p={s['p_correct_vs_wrong']:.1e}, n={s['n_correct']}/{s['n_wrong']})")
    print(f"\nSaved to {args.out}/ (summary.csv, layers_*.csv, plot_*.png, token_check_*.csv)")


if __name__ == "__main__":
    main()