"""Figure for the causal test: word accuracy with nothing removed, with the English word's readout
directions removed, and with the two control removals (layers 30-90% deep)."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out"); os.makedirs(OUT, exist_ok=True)
s = pd.read_csv(os.path.join(H, "..", "experiment_b_latent_language", "results_causal", "causal_summary.csv"))
models = [("google/gemma-3-4b-pt", "Gemma-3-4B"), ("sarvamai/sarvam-1", "Sarvam-1"), ("meta-llama/Llama-3.2-3B", "Llama-3.2-3B"), ("google/gemma-3-1b-pt", "Gemma-3-1B")]
conds = [("acc_none", "Nothing removed", "#8a8f98"), ("acc_english", "English directions removed", "#f47230"),
         ("acc_unrelated", "Unrelated-word directions removed", "#257de0"), ("acc_tamil", "Tamil-token direction removed", "#c9c2e8")]
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True)
w = 0.2
for ax, (task, title) in zip(axes, [("cloze", "Description task (Tamil only)"), ("translation", "Translation task")]):
    for j, (mid, label) in enumerate(models):
        r = s[(s.model == mid) & (s.task == task)].iloc[0]
        for k, (col, _, c) in enumerate(conds):
            x = j + (k - 1.5) * w
            ax.bar(x, r[col], width=w - 0.025, color=c, zorder=3)
            if col == "acc_english":
                ax.text(x, r[col] + 0.015, f"{r[col]:.2f}", ha="center", fontsize=6.5, color="#333")
    ax.set_xticks(range(len(models))); ax.set_xticklabels([m[1] for m in models])
    ax.set_title(title, fontsize=8.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("Word accuracy", color="#555"); axes[0].set_ylim(0, 0.82)
fig.legend(handles=[Patch(color=c, label=l) for _, l, c in conds], loc="lower center", ncol=4, frameon=False,
           fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(OUT, "fig_causal.pdf")); fig.savefig(os.path.join(OUT, "fig_causal.png"), dpi=200)
print("saved", OUT)
