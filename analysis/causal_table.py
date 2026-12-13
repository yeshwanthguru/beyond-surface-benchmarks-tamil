"""Table 9 of the paper: accuracy under the causal ablation, with Holm-corrected exact binomial tests
(English directions removed vs. unrelated-word control) over the description and translation rows."""
import os
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
s = pd.read_csv(os.path.join(H, "..", "experiment_b_latent_language", "results_causal", "causal_summary.csv"))
t = s[s.task != "repetition"].reset_index(drop=True)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


t["p_acc_holm"], t["p_logp_holm"] = holm(t["p_acc"]), holm(t["p_logp"])
cols = ["model", "task", "n", "acc_none", "acc_english", "acc_unrelated", "acc_tamil",
        "items_lost_vs_unrelated", "items_gained_vs_unrelated", "p_acc_holm", "p_logp_holm"]
print(t[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
rep = s[s.task == "repetition"]
print("\nrepetition accuracy (none/english/unrelated/tamil):")
print(rep[["model", "acc_none", "acc_english", "acc_unrelated", "acc_tamil"]].to_string(index=False))
