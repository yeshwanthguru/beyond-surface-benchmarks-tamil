"""Recompute the Experiment B summary for one model from its per-model files (layers_*.csv and
concepts_*.csv). Used for Gemma-4-E2B, whose run was interrupted before summary.csv was rewritten.

Usage: python summarize_from_files.py google/gemma-4-E2B [results folder]
"""
import csv, os, sys
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

model = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-E2B"
D = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                        "experiment_b_latent_language", "results_logit_lens")
safe = model.replace("/", "_")
L = list(csv.DictReader(open(os.path.join(D, f"layers_{safe}.csv"), encoding="utf-8")))
C = list(csv.DictReader(open(os.path.join(D, f"concepts_{safe}.csv"), encoding="utf-8")))
f = float
ok = lambda r: r["peak_en_strict"] not in ("", "nan")
ctrl = [r for r in L if r["task"] == "en_control" and 0.3 <= f(r["rel_depth"]) <= 0.9]
ctrl_peak = max(f(r["p_en_strict"]) for r in ctrl)
rows = []
for t in ["translation", "repetition", "cloze", "en_control"]:
    mid = [r for r in L if r["task"] == t and 0.3 <= f(r["rel_depth"]) <= 0.9]
    tr = [r for r in L if r["task"] == t]
    pk = max(mid, key=lambda r: f(r["p_en_strict_any"]))
    rel = (f(pk["p_en_strict_any"]) - max(f(r["p_en_rand_strict_any"]) for r in mid)) / ctrl_peak
    cc = [r for r in C if r["task"] == t]
    a = [f(r["peak_en_strict"]) for r in cc if r["correct"] == "True" and ok(r)]
    b = [f(r["peak_en_strict"]) for r in cc if r["correct"] != "True" and ok(r)]
    p_cw = mannwhitneyu(a, b).pvalue if len(a) >= 5 and len(b) >= 5 else float("nan")
    d = [f(r["peak_en_strict"]) - f(r["peak_unrelated_strict"]) for r in cc if ok(r)]
    p_ctrl = wilcoxon(d, alternative="greater").pvalue if any(d) else 1.0
    fin = f(tr[-1]["p_ta_word"])
    rows.append({"model": model, "task": t, "concepts": len(cc),
                 "word_accuracy": round(float(np.mean([r["correct"] == "True" for r in cc])), 3),
                 "peak_mid_p_en_strict": round(f(pk["p_en_strict_any"]), 4),
                 "en_control_peak_strict": round(ctrl_peak, 4),
                 "relative_english_strict": round(rel, 3), "peak_rel_depth": round(f(pk["rel_depth"]), 2),
                 "p_above_unrelated": f"{p_ctrl:.2g}",
                 "mean_peak_correct": round(float(np.mean(a)), 3) if a else "",
                 "mean_peak_wrong": round(float(np.mean(b)), 3) if b else "",
                 "p_correct_vs_wrong": f"{p_cw:.2g}", "n_correct": len(a), "n_wrong": len(b),
                 "tamil_half_depth": next((round(f(r["rel_depth"]), 2) for r in tr if f(r["p_ta_word"]) >= fin / 2), "")})
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(out, exist_ok=True)
path = os.path.join(out, f"summary_{safe}.csv")
with open(path, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
print("saved", path)
