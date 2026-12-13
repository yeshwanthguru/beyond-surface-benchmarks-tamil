#!/usr/bin/env python3
"""
Experiment A, step 3 -- is Tamil's tokenization cost about Tamil, Dravidian languages, agglutination,
or the script?

The same released tokenizers as in fertility_experiment.py are run on FLORES-200 dev+devtest
(2,009 sentences, translated from the same English source) in twelve languages chosen to separate
morphology from script:

  Dravidian, Indic script, agglutinative   tam_Taml mal_Mlym tel_Telu kan_Knda
  Indo-Aryan, Indic script, fusional       hin_Deva ben_Beng
  agglutinative, Latin script              tur_Latn fin_Latn hun_Latn
  agglutinative, own script                kor_Hang
  fusional, Latin script (controls)        deu_Latn spa_Latn
  reference                                eng_Latn

Because the sentences are parallel, the main measure needs no word segmentation:
  parallel_ratio  = tokens(language) / tokens(English) for the same 2,009 sentences  [95% bootstrap CI]
Also reported:
  fertility       tokens per whitespace word
  words_ratio     whitespace words(language) / words(English): fewer words for the same content
                  means more morphology inside each word (agglutination)
  CPT             characters (without spaces) per token
  roundtrip_pct   share of 500 sentences reproduced exactly after encode/decode (< 95% = invalid)

Usage:
  python multilingual_experiment.py --contact you@example.com
  python multilingual_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz
  python multilingual_experiment.py --only Llama-3 GPT-4o Gemma-3 --langs tam_Taml tur_Latn
Outputs (in --out, default results_multilingual):
  multilingual_results.csv   one row per tokenizer x language
  table_multilingual.tex     median parallel ratio per language (and range across tokenizers)
  multilingual.pdf/.png      parallel ratio per language, one point per tokenizer
  run_info.json              settings, versions, failures
"""
import argparse
import json
import os
import random
import re
import sys
import tarfile
import time
import unicodedata

import fertility_experiment as fe

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
LANGS = [  # code, display name, group
    ("tam_Taml", "Tamil", "Dravidian"),
    ("mal_Mlym", "Malayalam", "Dravidian"),
    ("tel_Telu", "Telugu", "Dravidian"),
    ("kan_Knda", "Kannada", "Dravidian"),
    ("hin_Deva", "Hindi", "Indo-Aryan"),
    ("ben_Beng", "Bengali", "Indo-Aryan"),
    ("tur_Latn", "Turkish", "Agglutinative (Latin)"),
    ("fin_Latn", "Finnish", "Agglutinative (Latin)"),
    ("hun_Latn", "Hungarian", "Agglutinative (Latin)"),
    ("kor_Hang", "Korean", "Agglutinative (Hangul)"),
    ("deu_Latn", "German", "Fusional (Latin)"),
    ("spa_Latn", "Spanish", "Fusional (Latin)"),
]
INFO = {c: (n, g) for c, n, g in LANGS}


def clean(s):
    return unicodedata.normalize("NFC", s).replace("\u200c", "").replace("\u200d", "").strip()


def load_flores(args, codes):
    """Return {code: [sentences]} for dev+devtest, all aligned with eng_Latn."""
    want = set(codes) | {"eng_Latn"}
    d = os.path.join(args.out, "flores200")
    tgz = args.flores_tgz or os.path.join(args.out, "flores200_dataset.tar.gz")
    pat = re.compile(r"(%s)\.(dev|devtest)$" % "|".join(sorted(want)))
    have = set()
    for root, _, files in os.walk(d):
        have |= {f for f in files if pat.search(f)}
    if len(have) < 2 * len(want):
        if not os.path.exists(tgz):
            import requests
            os.makedirs(args.out, exist_ok=True)
            print(f"[flores] downloading {FLORES_URL} (~25 MB) ...", flush=True)
            ua = f"tamil-tokenizer-audit/1.0 ({args.contact})" if args.contact else "tamil-tokenizer-audit/1.0"
            with requests.get(FLORES_URL, stream=True, timeout=120, headers={"User-Agent": ua}) as r:
                r.raise_for_status()
                with open(tgz + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(tgz + ".part", tgz)
        with tarfile.open(tgz) as t:
            members = [m for m in t.getmembers() if pat.search(m.name)]
            t.extractall(d, members=members)
    out = {c: [] for c in want}
    for split in ("dev", "devtest"):
        lines = {}
        for c in want:
            path = None
            for root, _, files in os.walk(d):
                if f"{c}.{split}" in files:
                    path = os.path.join(root, f"{c}.{split}")
                    break
            if not path:
                raise FileNotFoundError(f"{c}.{split} not found under {d}")
            with open(path, encoding="utf-8") as f:
                lines[c] = f.read().rstrip("\n").split("\n")
        n = len(lines["eng_Latn"])
        if any(len(v) != n for v in lines.values()):
            raise ValueError(f"FLORES {split}: line counts differ between languages")
        for i in range(n):
            row = {c: clean(lines[c][i]) for c in want}
            if all(row.values()):
                for c in want:
                    out[c].append(row[c])
    return out


def n_words(s):
    return len(fe.words_of(s, tamil_only=False))


def bootstrap_ratio(num, den, B, seed):
    import numpy as np
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), size=(B, len(num)))
    vals = num[idx].sum(1) / den[idx].sum(1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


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
    return specs


def evaluate(tok, sents, en_counts, args):
    nan = float("nan")
    words = [n_words(s) for s in sents]
    chars = sum(len(s.replace(" ", "")) for s in sents)
    if hasattr(tok, "count_batch"):
        n = tok.count_batch(sents)
        return dict(tokens=n, parallel_ratio=n / sum(en_counts), par_lo=nan, par_hi=nan,
                    fertility=n / sum(words), CPT=chars / n, roundtrip_pct=nan), [n]
    counts = [len(tok.encode_text(s)) for s in sents]
    lo, hi = bootstrap_ratio(counts, en_counts, args.bootstrap, args.seed)
    res = dict(tokens=sum(counts), parallel_ratio=sum(counts) / sum(en_counts), par_lo=lo, par_hi=hi,
               fertility=sum(counts) / sum(words), CPT=chars / sum(counts))
    if hasattr(tok, "decode"):
        norm = lambda x: unicodedata.normalize("NFC", re.sub(r"\s+", "", x))  # noqa: E731
        sample = sents[:500]
        ok = sum(1 for s in sample if norm(tok.decode(tok.encode_text(s))) == norm(s))
        res["roundtrip_pct"] = 100 * ok / len(sample)
    else:
        res["roundtrip_pct"] = nan
    return res, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_multilingual")
    ap.add_argument("--flores_tgz", help="path to flores200_dataset.tar.gz (downloaded if not given)")
    ap.add_argument("--langs", nargs="+", default=[c for c, _, _ in LANGS])
    ap.add_argument("--contact", default="", help="e-mail for the download User-Agent")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--local", nargs="*", default=[])
    ap.add_argument("--gemini", nargs="*", default=[])
    ap.add_argument("--skip_gated", action="store_true")
    args = ap.parse_args()
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    unknown = [c for c in args.langs if c not in INFO]
    if unknown:
        sys.exit(f"unknown language code(s) {unknown}; choose from {list(INFO)}")
    t0 = time.time()
    data = load_flores(args, args.langs)
    en = data["eng_Latn"]
    en_words = sum(n_words(s) for s in en)
    print(f"[flores] {len(en):,} aligned sentences in {len(args.langs)} languages + English", flush=True)

    rows, failures = [], []
    for tname, fam, factory in tokenizer_specs(args):
        try:
            tok = factory()
        except Exception as e:  # noqa: BLE001
            failures.append({"tokenizer": tname, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"[skip] {tname}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        try:
            if hasattr(tok, "count_batch"):
                en_counts = [tok.count_batch(en)]
            else:
                en_counts = [len(tok.encode_text(s)) for s in en]
        except Exception as e:  # noqa: BLE001
            failures.append({"tokenizer": tname, "error": f"English: {type(e).__name__}: {str(e)[:300]}"})
            continue
        line = []
        for code in args.langs:
            try:
                r, _ = evaluate(tok, data[code], en_counts, args)
            except Exception as e:  # noqa: BLE001
                failures.append({"tokenizer": tname, "lang": code, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                continue
            name, group = INFO[code]
            wr = sum(n_words(s) for s in data[code]) / en_words
            valid = not (r["roundtrip_pct"] == r["roundtrip_pct"] and r["roundtrip_pct"] < 95)
            rows.append({"tokenizer": tname, "family": fam, "lang": code, "language": name, "group": group,
                         "valid": valid, "en_tokens": sum(en_counts), "words_ratio": wr, **r})
            line.append(f"{name[:3]}={r['parallel_ratio']:.2f}")
        print(f"[ok]   {tname:30s} " + " ".join(line), flush=True)

    if not rows:
        sys.exit("No tokenizer could be evaluated.")
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "multilingual_results.csv"), index=False)
    good = df[df["valid"]]

    # tokenizers with identical counts on every language are reported once
    sig = good.groupby("tokenizer").apply(lambda g: tuple(g.sort_values("lang")["tokens"]))
    keep = set(sig.drop_duplicates().index)
    uniq = good[good["tokenizer"].isin(keep)]

    summ = (uniq.groupby(["lang", "language", "group"])
            .agg(median_ratio=("parallel_ratio", "median"), min_ratio=("parallel_ratio", "min"),
                 max_ratio=("parallel_ratio", "max"), words_ratio=("words_ratio", "first"),
                 n_tokenizers=("tokenizer", "nunique"))
            .reset_index().sort_values("median_ratio"))
    summ.to_csv(os.path.join(args.out, "multilingual_summary.csv"), index=False)

    with open(os.path.join(args.out, "table_multilingual.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{@{}llrrr@{}}\n\\toprule\n"
                "Language & Group & Words vs.\\ En & \\multicolumn{2}{c}{Tokens vs.\\ English} \\\\\n"
                "\\cmidrule(l){4-5}\n & & & Median & Range \\\\\n\\midrule\n")
        for _, r in summ.iterrows():
            f.write(f"{r.language} & {r.group} & {r.words_ratio:.2f} & {r.median_ratio:.2f} & "
                    f"{r.min_ratio:.2f}--{r.max_ratio:.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        order = list(summ["lang"])
        fig, ax = plt.subplots(figsize=(8, 4.2))
        colors = {"Dravidian": "#c0392b", "Indo-Aryan": "#e67e22", "Agglutinative (Latin)": "#2471a3",
                  "Agglutinative (Hangul)": "#7d3c98", "Fusional (Latin)": "#7f8c8d"}
        rng = random.Random(args.seed)
        for i, code in enumerate(order):
            sub = uniq[uniq["lang"] == code]
            grp = INFO[code][1]
            ax.scatter([i + rng.uniform(-0.18, 0.18) for _ in range(len(sub))], sub["parallel_ratio"],
                       s=14, alpha=0.7, color=colors[grp], label=grp)
            ax.plot([i - 0.3, i + 0.3], [sub["parallel_ratio"].median()] * 2, color="black", lw=1.5)
        h, lab = ax.get_legend_handles_labels()
        seen = {}
        for hh, ll in zip(h, lab):
            seen.setdefault(ll, hh)
        ax.legend(seen.values(), seen.keys(), fontsize=8, frameon=False, loc="upper left")
        ax.axhline(1, color="grey", lw=0.8, ls=":")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([INFO[c][0] for c in order], rotation=40, ha="right")
        ax.set_ylabel("Tokens relative to English (same sentences)")
        ax.set_yscale("log")
        ax.set_title("FLORES-200: token cost per language; one point per tokenizer, bar = median", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "multilingual.pdf"))
        fig.savefig(os.path.join(args.out, "multilingual.png"), dpi=200)
    except Exception as e:  # noqa: BLE001
        failures.append({"plot": f"{type(e).__name__}: {e}"})

    import importlib.metadata as md
    vers = {}
    for p in ("transformers", "tokenizers", "tiktoken", "pandas", "numpy"):
        try:
            vers[p] = md.version(p)
        except Exception:  # noqa: BLE001
            pass
    info = dict(date=time.strftime("%Y-%m-%d %H:%M"), sentences=len(en), english_words=en_words,
                languages=args.langs, tokenizers=sorted(df["tokenizer"].unique()),
                identical_reported_once=sorted(set(good["tokenizer"]) - keep), seed=args.seed,
                bootstrap=args.bootstrap, versions=vers, failures=failures,
                runtime_s=round(time.time() - t0))
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("\nMedian tokens relative to English (unique tokenizers):")
    print(summ[["language", "group", "words_ratio", "median_ratio", "min_ratio", "max_ratio"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSaved to {args.out}/ ({len(failures)} failures listed in run_info.json)")


if __name__ == "__main__":
    main()
