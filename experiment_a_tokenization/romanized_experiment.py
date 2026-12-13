#!/usr/bin/env python3
"""
Experiment A, step 4 -- same language, different script: does Tamil stay expensive when written in
Latin letters?

The 2,009 FLORES-200 Tamil sentences are transliterated into Latin script in two ways and every
tokenizer is run on all three versions:

  tamil     the original Tamil script
  iso       ISO 15919 transliteration (lossless, with diacritics: tamiḻ, kaṟṟal, pūṉai)
  ascii     informal ASCII romanization of the kind used online ("Tanglish": tamizh, karral, puunai);
            lossy -- it merges some consonant pairs

Morphology, word count and content are identical across the three versions; only the script changes.
If romanized Tamil costs about as much as Finnish or Turkish, the script, not the morphology, is the
main source of Tamil's token cost (compare results_multilingual/).

Usage:
  python romanized_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz
Outputs (in --out, default results_romanized):
  romanized_results.csv     one row per tokenizer x version (tokens, parallel ratio vs English, CI)
  sets/tam_iso.txt, sets/tam_ascii.txt   the transliterated sentences
  run_info.json
"""
import argparse
import json
import os
import sys
import time
import unicodedata

import multilingual_experiment as ml

# --- Tamil -> Latin transliteration -----------------------------------------------------------------
VOWELS = {"அ": "a", "ஆ": "ā", "இ": "i", "ஈ": "ī", "உ": "u", "ஊ": "ū", "எ": "e", "ஏ": "ē", "ஐ": "ai",
          "ஒ": "o", "ஓ": "ō", "ஔ": "au"}
SIGNS = {"ா": "ā", "ி": "i", "ீ": "ī", "ு": "u", "ூ": "ū", "ெ": "e",
         "ே": "ē", "ை": "ai", "ொ": "o", "ோ": "ō", "ௌ": "au", "ௗ": "au"}
PULLI = "்"
CONSONANTS = {"க": "k", "ங": "ṅ", "ச": "c", "ஞ": "ñ", "ட": "ṭ", "ண": "ṇ", "த": "t", "ந": "n", "ப": "p",
              "ம": "m", "ய": "y", "ர": "r", "ல": "l", "வ": "v", "ழ": "ḻ", "ள": "ḷ", "ற": "ṟ", "ன": "ṉ",
              "ஜ": "j", "ஷ": "ṣ", "ஸ": "s", "ஹ": "h", "ஶ": "ś"}
OTHER = {"ஃ": "ḵ", "௦": "0", "௧": "1", "௨": "2", "௩": "3", "௪": "4", "௫": "5", "௬": "6", "௭": "7",
         "௮": "8", "௯": "9", "ௐ": "ōm"}
# ISO 15919 -> informal ASCII (longest keys first)
ASCII = [("ā", "aa"), ("ī", "ii"), ("ū", "uu"), ("ē", "ee"), ("ō", "oo"), ("ṅ", "ng"), ("ñ", "nj"),
         ("ṭ", "t"), ("ṇ", "n"), ("ḻ", "zh"), ("ḷ", "l"), ("ṟ", "r"), ("ṉ", "n"), ("ṣ", "sh"),
         ("ś", "sh"), ("ḵ", "h"), ("c", "ch")]


def to_iso(text):
    text = unicodedata.normalize("NFC", text)
    out, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch in CONSONANTS:
            c = CONSONANTS[ch]
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == PULLI:
                out.append(c)
                i += 2
            elif nxt in SIGNS:
                out.append(c + SIGNS[nxt])
                i += 2
            else:
                out.append(c + "a")
                i += 1
            continue
        if ch in VOWELS:
            out.append(VOWELS[ch])
        elif ch in OTHER:
            out.append(OTHER[ch])
        elif ch in SIGNS or ch == PULLI:
            out.append(SIGNS.get(ch, ""))  # stray sign without a consonant
        else:
            out.append(ch)
        i += 1
    return unicodedata.normalize("NFC", "".join(out))


def to_ascii(text):
    s = to_iso(text)
    for a, b in ASCII:
        s = s.replace(a, b)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_romanized")
    ap.add_argument("--flores_tgz", help="path to flores200_dataset.tar.gz (downloaded if not given)")
    ap.add_argument("--contact", default="")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--local", nargs="*", default=[])
    ap.add_argument("--gemini", nargs="*", default=[])
    ap.add_argument("--skip_gated", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "sets"), exist_ok=True)
    t0 = time.time()
    data = ml.load_flores(args, ["tam_Taml"])
    ta, en = data["tam_Taml"], data["eng_Latn"]
    versions = {"tamil": ta, "iso": [to_iso(s) for s in ta], "ascii": [to_ascii(s) for s in ta]}
    left = sum(1 for s in versions["iso"] for c in s if "஀" <= c <= "௿")
    for v in ("iso", "ascii"):
        with open(os.path.join(args.out, "sets", f"tam_{v}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(versions[v]))
    print(f"[flores] {len(ta):,} sentences; example:\n  {ta[0][:80]}\n  {versions['iso'][0][:80]}\n"
          f"  {versions['ascii'][0][:80]}\n  Tamil characters left after transliteration: {left}", flush=True)

    rows, failures = [], []
    for tname, fam, factory in ml.tokenizer_specs(args):
        try:
            tok = factory()
            en_counts = [tok.count_batch(en)] if hasattr(tok, "count_batch") else [len(tok.encode_text(s)) for s in en]
        except Exception as e:  # noqa: BLE001
            failures.append({"tokenizer": tname, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"[skip] {tname}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        line = []
        for v, sents in versions.items():
            try:
                r, _ = ml.evaluate(tok, sents, en_counts, args)
            except Exception as e:  # noqa: BLE001
                failures.append({"tokenizer": tname, "version": v, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                continue
            valid = not (r["roundtrip_pct"] == r["roundtrip_pct"] and r["roundtrip_pct"] < 95)
            rows.append({"tokenizer": tname, "family": fam, "version": v, "valid": valid,
                         "en_tokens": sum(en_counts), **r})
            line.append(f"{v}={r['parallel_ratio']:.2f}")
        print(f"[ok]   {tname:30s} " + "  ".join(line), flush=True)
    if not rows:
        sys.exit("No tokenizer could be evaluated.")
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "romanized_results.csv"), index=False)
    piv = df[df.valid].pivot_table(index="tokenizer", columns="version", values="parallel_ratio")
    piv = piv.reindex(columns=["tamil", "iso", "ascii"]).sort_values("tamil")
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(dict(date=time.strftime("%Y-%m-%d %H:%M"), sentences=len(ta), seed=args.seed,
                       tamil_chars_left_in_iso=left, failures=failures, runtime_s=round(time.time() - t0)),
                  f, indent=2, ensure_ascii=False)
    print("\nTokens relative to English (same sentences):")
    print(piv.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nMedian over tokenizers:", {c: round(float(piv[c].median()), 2) for c in piv.columns})
    print(f"\nSaved to {args.out}/ ({len(failures)} failures listed in run_info.json)")


if __name__ == "__main__":
    main()
