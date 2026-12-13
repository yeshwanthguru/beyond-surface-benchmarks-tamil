#!/usr/bin/env python3
"""
Experiment A, step 2 -- robustness of the Tamil tokenizer audit.

Re-evaluates the same tokenizers on several kinds of Tamil text and adds 95% bootstrap
confidence intervals:

  wiki        the held-out Tamil Wikipedia test set from Experiment A (results/test_tamil.txt)
  wikisource  Tamil Wikisource pages (classical & literary; public domain / CC BY-SA)
  kural       the 1,330 original Tirukkural couplets (public domain)
  flores      FLORES-200 dev+devtest Tamil sentences (CC BY-SA 4.0), plus their English
              translations, giving a true PARALLEL Tamil/English token ratio
  NAME=PATH   any extra plain-text file via --extra

Usage (from the expA folder, after Experiment A has been run into results/):
  python robustness_experiment.py --sets wiki wikisource kural flores --contact you@example.com

Outputs (in --out, default results_robustness/):
  robustness_results.csv   one row per tokenizer x set, with 95% CIs
  table_robustness.tex     fertility [95% CI] per set, ready for the paper
  table_parallel.tex       FLORES parallel Tamil/English token ratios
  fertility_by_set.png     figure
  sets/                    the evaluation texts + sources
  run_info.json            sizes, sources, dates, seed, failures
"""
import argparse
import csv
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import unicodedata

import regex

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fertility_experiment as fe  # noqa: E402  (tokenizer wrappers and metrics are shared)

TAMIL = re.compile(r"[\u0B80-\u0BFF]")
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
KURAL_URL = "https://raw.githubusercontent.com/tk120404/thirukkural/master/thirukkural.json"


def ua(contact):
    return "TamilTokenizerResearch/1.2 (academic" + (f"; {contact})" if contact else ")")


def keep_tamil_lines(lines, min_words=3, max_words=80, min_ratio=0.8):
    seen, out = set(), []
    for s in lines:
        s = unicodedata.normalize("NFC", s).replace("\u200c", "").replace("\u200d", "")
        s = " ".join(s.split())
        n = len(s.split())
        if min_words <= n <= max_words and fe.tamil_ratio(s) >= min_ratio and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Evaluation sets
# ---------------------------------------------------------------------------
def set_wiki(args):
    path = os.path.join(args.exp_a, "test_tamil.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run Experiment A into {args.exp_a}/ first")
    with open(path, encoding="utf-8") as f:
        return [l for l in f.read().split("\n") if l.strip()], None, "Tamil Wikipedia (Experiment A test set)"


def set_kural(args):
    import requests
    cache = os.path.join(args.out, "sets", "kural_source.json")
    if not os.path.exists(cache):
        r = requests.get(KURAL_URL, timeout=60, headers={"User-Agent": ua(args.contact)})
        r.raise_for_status()
        with open(cache, "w", encoding="utf-8") as f:
            f.write(r.text)
    with open(cache, encoding="utf-8") as f:
        data = json.load(f)
    items = data["kural"] if isinstance(data, dict) else data
    # Only the original couplet lines (public domain); translations and commentaries are not used.
    lines = [f"{k['Line1'].strip()} {k['Line2'].strip()}" for k in items if k.get("Line1") and k.get("Line2")]
    return keep_tamil_lines(lines, min_words=2), None, "Tirukkural, 1,330 original couplets (Line1+Line2)"


def set_flores(args):
    """FLORES-200 dev + devtest; returns Tamil sentences and the aligned English sentences."""
    d = args.flores_dir
    if not d:
        import requests
        d = os.path.join(args.out, "sets", "flores200")
        tgz = os.path.join(args.out, "sets", "flores200_dataset.tar.gz")
        if not os.path.isdir(os.path.join(d, "flores200_dataset")):
            if not os.path.exists(tgz):
                print(f"[flores] downloading {FLORES_URL} (~25 MB) ...", flush=True)
                with requests.get(FLORES_URL, stream=True, timeout=120,
                                  headers={"User-Agent": ua(args.contact)}) as r:
                    r.raise_for_status()
                    with open(tgz + ".part", "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                os.replace(tgz + ".part", tgz)
            with tarfile.open(tgz) as t:
                members = [m for m in t.getmembers()
                           if re.search(r"(tam_Taml|eng_Latn)\.(dev|devtest)$", m.name)]
                t.extractall(d, members=members)
    ta, en = [], []
    for split in ("dev", "devtest"):
        found = None
        for root, _, files in os.walk(d):
            if f"tam_Taml.{split}" in files and f"eng_Latn.{split}" in files:
                found = root
                break
        if not found:
            raise FileNotFoundError(f"tam_Taml.{split} / eng_Latn.{split} not found under {d}")
        with open(os.path.join(found, f"tam_Taml.{split}"), encoding="utf-8") as f:
            t_lines = f.read().rstrip("\n").split("\n")
        with open(os.path.join(found, f"eng_Latn.{split}"), encoding="utf-8") as f:
            e_lines = f.read().rstrip("\n").split("\n")
        if len(t_lines) != len(e_lines):
            raise ValueError(f"FLORES {split}: Tamil and English line counts differ")
        for t, e in zip(t_lines, e_lines):
            t = unicodedata.normalize("NFC", t).replace("\u200c", "").replace("\u200d", "").strip()
            if t and e.strip():
                ta.append(t)
                en.append(e.strip())
    return ta, en, "FLORES-200 dev+devtest (parallel Tamil-English)"


def clean_wikitext(t):
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<(noinclude|pages|section)[^>]*>.*?</\1>|<(pages|section)[^>]*/>", " ", t, flags=re.S | re.I)
    for _ in range(6):  # nested templates, innermost first
        new = re.sub(r"\{\{[^{}]*\}\}", " ", t)
        if new == t:
            break
        t = new
    t = re.sub(r"\{\|.*?\|\}", " ", t, flags=re.S)                       # tables
    t = re.sub(r"\[\[(?:File|Image|படிமம்|Category|பகுப்பு)[^\]]*\]\]", " ", t, flags=re.I)
    t = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", t)                    # [[target|label]]
    t = re.sub(r"\[\[([^\]]*)\]\]", r"\1", t)                             # [[target]]
    t = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", t)                  # external links
    t = re.sub(r"'{2,}", "", t)                                          # bold/italic
    t = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", t, flags=re.M)             # headings
    t = re.sub(r"<[^>]+>", " ", t)                                       # remaining tags
    t = re.sub(r"^[*#:;]+\s*", "", t, flags=re.M)                        # list markers
    return t


def set_wikisource(args):
    """Random Tamil Wikisource pages from the main and Page (proofread scan) namespaces,
    fetched politely in batches of 20 and cached so reruns are identical."""
    import requests
    cache = os.path.join(args.out, "sets", "wikisource_ta_raw.txt")
    texts = []
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            texts = [t for t in f.read().split("\n\n\n") if t.strip()]
        print(f"[wikisource] cache: {len(texts)} pages already saved", flush=True)
    api = "https://ta.wikisource.org/w/api.php"
    s = requests.Session()
    s.headers.update({"User-Agent": ua(args.contact)})

    def get(params):
        for attempt in range(8):
            try:
                r = s.get(api, params={**params, "format": "json", "maxlag": 5}, timeout=60,
                          headers={"Connection": "close"})
                if r.status_code == 429 or "maxlag" in r.text[:200]:
                    wait = int(r.headers.get("Retry-After", 0) or 0) or min(30 * 2 ** attempt, 300)
                    print(f"[wikisource] asked to slow down; waiting {wait}s", flush=True)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as e:  # noqa: BLE001
                print(f"[wikisource] network error ({type(e).__name__}); retry in 10s", flush=True)
                time.sleep(10)
        raise RuntimeError("Wikisource API kept failing")

    if len(texts) < args.ws_pages:
        info = get({"action": "query", "meta": "siteinfo", "siprop": "namespaces"})
        ns = ["0"] + [k for k, v in info["query"]["namespaces"].items() if v.get("canonical") == "Page"]
        print(f"[wikisource] sampling namespaces {ns}", flush=True)
        empty_batches = 0
        while len(texts) < args.ws_pages and empty_batches < 50:
            js = get({"action": "query", "generator": "random", "grnnamespace": "|".join(ns), "grnlimit": 20,
                      "prop": "revisions", "rvprop": "content", "rvslots": "main"})
            new = []
            for pg in js.get("query", {}).get("pages", {}).values():
                rev = (pg.get("revisions") or [{}])[0]
                raw = rev.get("slots", {}).get("main", {}).get("*") or rev.get("*") or ""
                txt = clean_wikitext(raw).strip()
                if len(TAMIL.findall(txt)) >= 100:  # skip near-empty / transclusion-only pages
                    new.append(txt.replace("\n\n\n", "\n\n"))
            empty_batches = 0 if new else empty_batches + 1
            texts.extend(new)
            with open(cache, "a", encoding="utf-8") as f:
                for t in new:
                    f.write(t + "\n\n\n")
            if len(texts) // 20 % 5 == 0 and new:
                print(f"[wikisource] {len(texts)}/{args.ws_pages} pages", flush=True)
            time.sleep(args.api_delay)
    lines = []
    for t in texts:
        for para in t.split("\n"):
            lines.extend(x for x in re.split(r"(?<=[.!?।])\s+", para) if x.strip())
    lines = keep_tamil_lines(lines)
    return lines, None, f"Tamil Wikisource, {len(texts)} random pages (main + Page namespaces)"


def set_extra(path):
    with open(path, encoding="utf-8") as f:
        return keep_tamil_lines(f.read().split("\n")), None, f"user file {os.path.basename(path)}"


# ---------------------------------------------------------------------------
# Metrics with bootstrap confidence intervals
# ---------------------------------------------------------------------------
def bootstrap_ratio(num, den, B, seed):
    import numpy as np
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    vals = num[idx].sum(1) / den[idx].sum(1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_set(tok, sents, en_sents, args):
    nan = float("nan")
    words = [len(fe.words_of(s, tamil_only=False)) for s in sents]
    chars = [len(s.replace(" ", "")) for s in sents]
    res = {}
    if hasattr(tok, "count_batch"):  # API counter: totals only
        n_tok = tok.count_batch(sents, "Tamil")
        res.update(fertility=n_tok / sum(words), fert_lo=nan, fert_hi=nan, CPT=sum(chars) / n_tok,
                   WFR_pct=nan, akshara_split_pct=nan, roundtrip_pct=nan, tokens=n_tok)
        if en_sents is not None:
            res.update(parallel_ratio=n_tok / tok.count_batch(en_sents, "English"), par_lo=nan, par_hi=nan)
        return res
    toks = [len(tok.encode_text(s)) for s in sents]
    lo, hi = bootstrap_ratio(toks, words, args.bootstrap, args.seed)
    res.update(fertility=sum(toks) / sum(words), fert_lo=lo, fert_hi=hi, CPT=sum(chars) / sum(toks),
               tokens=sum(toks))
    wl = [w for s in sents for w in fe.words_of(s)]
    random.Random(args.seed).shuffle(wl)
    wl = wl[: args.max_words]
    split = sum(1 for w in wl if len(tok.word_tokens(w)) > 1)
    checked = aks = 0
    for w in wl:
        r = fe.splits_inside_akshara(w, tok.word_boundaries(w))
        if r is not None:
            checked += 1
            aks += int(r)
    res.update(WFR_pct=100 * split / max(len(wl), 1), akshara_split_pct=100 * aks / checked if checked else nan)
    if hasattr(tok, "decode"):
        norm = lambda x: unicodedata.normalize("NFC", re.sub(r"\s+", "", x))  # noqa: E731
        sample = sents[:1000]
        ok = sum(1 for s in sample if norm(tok.decode(tok.encode_text(s))) == norm(s))
        res["roundtrip_pct"] = 100 * ok / len(sample)
    else:
        res["roundtrip_pct"] = nan
    if en_sents is not None:
        en_toks = [len(tok.encode_text(e)) for e in en_sents]
        lo, hi = bootstrap_ratio(toks, en_toks, args.bootstrap, args.seed)
        res.update(parallel_ratio=sum(toks) / sum(en_toks), par_lo=lo, par_hi=hi)
    return res


# ---------------------------------------------------------------------------
# Tokenizers: the released ones from Experiment A + the trained Tamil-only baselines
# ---------------------------------------------------------------------------
def rebuild_train_split(args):
    """Reproduce Experiment A's exact training split (same cache, filters and seed)."""
    random.seed(args.seed)
    src = fe.load_wikipedia_api("ta", args.api_articles, args.seed, args.exp_a, args.contact, args.api_delay)
    ta = list(fe.clean_tamil(src))
    random.shuffle(ta)
    test, train = ta[: args.n_test], ta[args.n_test: args.n_test + 200_000]
    saved = os.path.join(args.exp_a, "test_tamil.txt")
    if os.path.exists(saved):
        with open(saved, encoding="utf-8") as f:
            if f.read().split("\n")[:50] != test[:50]:
                print("[warn] rebuilt split differs from Experiment A's test set; check --seed/--n_test", flush=True)
    return train


def tokenizer_specs(args):
    specs = []
    gated = ("meta-llama/", "meta-models/", "google/gemma", "mistralai/", "sarvamai/", "CohereLabs/")
    for name, kind, ident in fe.DEFAULT_TOKENIZERS:
        if args.only and not any(o.lower() in name.lower() for o in args.only):
            continue
        if args.skip_gated and ident.startswith(gated):
            continue
        if "IndicBERT" in name:  # failed the round-trip check in Experiment A
            continue
        fam = "OpenAI" if kind == "tiktoken" else "Hugging Face"
        specs.append((name, fam, (lambda i=ident: fe.HFTok(i)) if kind == "hf" else (lambda i=ident: fe.TiktokenTok(i))))
    for spec in args.local:
        name, _, path = spec.partition("=")
        specs.append((name.strip(), "Hugging Face", lambda p=os.path.expanduser(path.strip()): fe.HFTok(p)))
    for m in args.gemini:
        specs.append((f"Gemini {m} (API count)", "API count", lambda m=m: fe.APICountTok("gemini", m)))
    if not args.skip_baselines and not args.only:
        bdir = os.path.join(args.exp_a, "baselines")
        for v in (16, 32):
            for mt in ("bpe", "unigram"):
                p = os.path.join(bdir, f"spm_{mt}_{v}k.model")
                if os.path.exists(p):
                    specs.append((f"Tamil-only SPM-{mt.upper()} {v}k", "Trained baseline", lambda p=p: fe.SPMTok(p)))
        specs.append(("Morfessor (morphological)", "Trained baseline",
                      lambda: fe.MorfessorTok(fe.train_morfessor(rebuild_train_split(args)))))
    return specs


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["wiki", "wikisource", "kural", "flores"])
    ap.add_argument("--extra", nargs="*", default=[], metavar="NAME=PATH")
    ap.add_argument("--exp_a", default="results", help="Experiment A output folder")
    ap.add_argument("--out", default="results_robustness")
    ap.add_argument("--flores_dir", help="folder containing tam_Taml.dev/devtest and eng_Latn.dev/devtest")
    ap.add_argument("--contact", default="")
    ap.add_argument("--api_delay", type=float, default=1.0)
    ap.add_argument("--api_articles", type=int, default=12000)
    ap.add_argument("--ws_pages", type=int, default=2000, help="Wikisource pages to sample")
    ap.add_argument("--max_sents", type=int, default=10000, help="cap per set (random sample)")
    ap.add_argument("--max_words", type=int, default=30000, help="words checked for WFR/akshara per set")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--local", nargs="*", default=[])
    ap.add_argument("--gemini", nargs="*", default=[])
    ap.add_argument("--skip_gated", action="store_true")
    ap.add_argument("--skip_baselines", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "sets"), exist_ok=True)
    t0 = time.time()

    loaders = {"wiki": set_wiki, "wikisource": set_wikisource, "kural": set_kural, "flores": set_flores}
    sets, failures = {}, []
    for name in args.sets:
        if name not in loaders:
            sys.exit(f"unknown set '{name}'; choose from {list(loaders)} or use --extra NAME=PATH")
    jobs = [(n, (lambda n=n: loaders[n](args))) for n in args.sets]
    jobs += [(sp.partition("=")[0], (lambda p=sp.partition("=")[2]: set_extra(p))) for sp in args.extra]
    for name, load in jobs:
        try:
            ta, en, desc = load()
            if len(ta) > args.max_sents:
                idx = sorted(random.Random(args.seed).sample(range(len(ta)), args.max_sents))
                ta = [ta[i] for i in idx]
                en = [en[i] for i in idx] if en is not None else None
            sets[name] = (ta, en, desc)
            with open(os.path.join(args.out, "sets", f"{name}_eval.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(ta))
            if en is not None:
                with open(os.path.join(args.out, "sets", f"{name}_eval_en.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(en))
            nw = sum(len(fe.words_of(s, tamil_only=False)) for s in ta)
            print(f"[set]  {name:11s} {len(ta):6,} sentences, {nw:8,} words -- {desc}", flush=True)
        except Exception as e:  # noqa: BLE001
            failures.append({"set": name, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"[skip] set {name}: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if not sets:
        sys.exit("No evaluation set could be loaded.")

    rows = []
    for tname, fam, factory in tokenizer_specs(args):
        try:
            tok = factory()
        except Exception as e:  # noqa: BLE001
            failures.append({"tokenizer": tname, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"[skip] {tname}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        line = []
        for sname, (ta, en, _) in sets.items():
            try:
                r = evaluate_set(tok, ta, en, args)
            except Exception as e:  # noqa: BLE001
                failures.append({"tokenizer": tname, "set": sname, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                continue
            valid = not (r.get("roundtrip_pct") == r.get("roundtrip_pct") and r["roundtrip_pct"] < 95)
            rows.append({"tokenizer": tname, "family": fam, "set": sname, "valid": valid, **r})
            line.append(f"{sname}={r['fertility']:.2f}")
        print(f"[ok]   {tname:38s} " + "  ".join(line), flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "robustness_results.csv"), index=False)
    good = df[df["valid"]]

    # fertility [CI] per set
    order = [s for s in sets]
    piv = good.pivot_table(index="tokenizer", columns="set", values="fertility", aggfunc="first")
    piv = piv.reindex(columns=order)
    piv = piv.sort_values(order[0])
    fam = good.groupby("tokenizer")["family"].first()

    def cell(t, s):
        r = good[(good.tokenizer == t) & (good.set == s)]
        if r.empty:
            return "--"
        r = r.iloc[0]
        if r["fert_lo"] == r["fert_lo"]:
            return f"{r['fertility']:.2f} [{r['fert_lo']:.2f}, {r['fert_hi']:.2f}]"
        return f"{r['fertility']:.2f}"
    with open(os.path.join(args.out, "table_robustness.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n\\scriptsize\n")
        f.write("\\caption{Tamil fertility (tokens per word) with 95\\% bootstrap confidence intervals on "
                "different kinds of Tamil text: " +
                "; ".join(f"{s}: {sets[s][2]} ({len(sets[s][0]):,} sentences)" for s in order).replace("&", "\\&") +
                ".}\n\\label{tab:robustness}\n")
        f.write("\\begin{tabular}{l" + "r" * len(order) + "}\n\\toprule\nTokenizer & " +
                " & ".join(order) + " \\\\\n\\midrule\n")
        for t in piv.index:
            f.write(t.replace("_", "\\_").replace("&", "\\&") + " & " +
                    " & ".join(cell(t, s) for s in order) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    if "flores" in sets:
        fl = good[good.set == "flores"].sort_values("parallel_ratio")
        with open(os.path.join(args.out, "table_parallel.tex"), "w", encoding="utf-8") as f:
            f.write("\\begin{table}[htbp]\n\\centering\n\\small\n\\caption{Parallel Tamil/English token ratio "
                    f"on FLORES-200 ({len(sets['flores'][0]):,} sentence pairs): tokens needed for the Tamil "
                    "sentences divided by tokens for the same sentences in English, with 95\\% bootstrap CIs.}\n"
                    "\\label{tab:parallel}\n\\begin{tabular}{lrr}\n\\toprule\n"
                    "Tokenizer & Ta/En token ratio & 95\\% CI \\\\\n\\midrule\n")
            for _, r in fl.iterrows():
                if r["family"] == "Trained baseline":
                    continue  # Tamil-only vocabularies have no English
                ci = f"[{r['par_lo']:.2f}, {r['par_hi']:.2f}]" if r["par_lo"] == r["par_lo"] else "--"
                f.write(f"{r['tokenizer']} & {r['parallel_ratio']:.2f} & {ci} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
        names = list(piv.index)
        fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(names) + 1.4))
        h = 0.8 / len(order)
        for j, s in enumerate(order):
            ys = [i - 0.4 + h * (j + 0.5) for i in range(len(names))]
            vals = [piv.loc[n, s] for n in names]
            ax.barh(ys, vals, height=h * 0.92, color=cols[j % len(cols)], label=s, edgecolor="white", linewidth=0.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Tamil fertility (tokens per word, lower is better)")
        ax.xaxis.grid(True, color="#e6e6e6")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fertility_by_set.png"), dpi=200)
        fig.savefig(os.path.join(args.out, "fertility_by_set.pdf"))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] plot failed: {e}")

    info = {"sets": {s: {"sentences": len(v[0]), "description": v[2],
                         "words": sum(len(fe.words_of(x, tamil_only=False)) for x in v[0])} for s, v in sets.items()},
            "date": time.strftime("%Y-%m-%d"), "seed": args.seed, "bootstrap": args.bootstrap,
            "failures": failures, "runtime_s": round(time.time() - t0)}
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    show = good.copy()
    show["fert [95% CI]"] = show.apply(lambda r: cell(r["tokenizer"], r["set"]), axis=1)
    print("\n" + show.pivot_table(index="tokenizer", columns="set", values="fert [95% CI]", aggfunc="first")
          .reindex(index=piv.index, columns=order).to_string())
    if "flores" in sets:
        print("\nParallel Tamil/English token ratio (FLORES-200):")
        print(good[(good.set == "flores") & (good.family != "Trained baseline")]
              .sort_values("parallel_ratio")[["tokenizer", "parallel_ratio", "par_lo", "par_hi"]]
              .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSaved to {args.out}/ (robustness_results.csv, table_robustness.tex, table_parallel.tex, "
          f"fertility_by_set.png, run_info.json)")
    if failures:
        print(f"{len(failures)} problem(s) -- see run_info.json")


if __name__ == "__main__":
    main()
