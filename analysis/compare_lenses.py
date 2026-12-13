"""Logit lens vs tuned lens (Table 8 of the paper): mean held-out KL to the final layer in layers 30-90%
deep, and the relative English score of each task under both lenses."""
import csv, os
H = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(H, "..", "experiment_b_latent_language")
def summ(folder):
    return {(r["model"], r["task"]): float(r["relative_english_strict"])
            for r in csv.DictReader(open(os.path.join(B, folder, "summary.csv"), encoding="utf-8"))}
logit, tuned = summ("results_logit_lens"), summ("results_tuned_lens")
print(f"{'model':28s} {'KL logit':>8s} {'KL tuned':>8s}   translation   repetition   description")
for m in ["google/gemma-3-1b-pt", "meta-llama/Llama-3.2-1B", "sarvamai/sarvam-1"]:
    ev = [r for r in csv.DictReader(open(os.path.join(B, "tuned_lens", m.replace("/", "_"), "eval.csv")))
          if 0.3 <= float(r["rel_depth"]) <= 0.9]
    kl = lambda k: sum(float(r[k]) for r in ev) / len(ev)
    cells = "   ".join(f"{logit[(m, t)]:.2f} / {tuned[(m, t)]:.2f}" for t in ["translation", "repetition", "cloze"])
    print(f"{m:28s} {kl('kl_logit_lens'):8.1f} {kl('kl_tuned_lens'):8.1f}   {cells}")
