"""Same Tamil sentences, two scripts: token cost relative to English in Tamil script and in ASCII
romanization, for the distinct tokenizers of the first run (FLORES-200)."""
import os
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "out"); os.makedirs(OUT, exist_ok=True)
A = os.path.join(H, "..", "experiment_a_tokenization")
df = pd.read_csv(os.path.join(A, "results_romanized", "romanized_results.csv"))
df = df[df.valid & ~df.tokenizer.isin(["OpenAI gpt-oss-20b", "Phi-4", "Qwen3-4B"])]  # identical counts to others
p = df.pivot(index="tokenizer", columns="version", values="parallel_ratio").dropna(subset=["tamil", "ascii"])
p = p.sort_values("tamil")
short = {"Llama-3.2-3B (also Llama-3.1)": "Llama 3.x", "GPT-4 (cl100k_base)": "GPT-4 / Phi-4",
         "GPT-4o (o200k_base)": "GPT-4o / gpt-oss", "Qwen2.5-3B": "Qwen 2.5 / 3", "Mistral-7B-v0.3": "Mistral-7B",
         "Tamil-LLaMA-7B (vocab-extended)": "Tamil-LLaMA", "Sarvam-1 (Indic)": "Sarvam-1",
         "mT5-base (250k SPM)": "mT5", "XLM-R-base (250k SPM)": "XLM-R", "MuRIL (Indian languages)": "MuRIL",
         "BLOOM (Tamil in training data)": "BLOOM", "Mistral-Nemo (Tekken)": "Mistral-Nemo",
         "Aya-Expanse-8B": "Aya Expanse", "Llama-4-Scout": "Llama 4 Scout", "Gemma-3-1B": "Gemma 3 / Gemini"}
ml = pd.read_csv(os.path.join(A, "results_multilingual", "multilingual_results.csv"))
fin = ml[(ml.language == "Finnish") & ml.valid & ml.tokenizer.isin(p.index) & (ml.tokenizer != "MuRIL (Indian languages)")]["parallel_ratio"].median()  # as in the paper
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for y, (tok, r) in enumerate(p.iterrows()):
    ax.plot([r.tamil, r.ascii], [y, y], color="#d0d3d8", lw=1.6, zorder=1)
    ax.scatter(r.tamil, y, s=30, color="#f47230", zorder=3, edgecolor="white", linewidth=0.5)
    ax.scatter(r.ascii, y, s=30, color="#257de0", zorder=3, edgecolor="white", linewidth=0.5)
ax.axvline(fin, color="#8a8f98", ls="--", lw=0.9)
ax.text(fin, len(p) - 0.3, f" Finnish, same tokenizers ({fin:.2f})", fontsize=6.8, color="#555", va="bottom")
ax.set_yticks(range(len(p))); ax.set_yticklabels([short.get(t, t) for t in p.index])
ax.set_xscale("log"); ax.set_xticks([1, 1.5, 2, 3, 5, 8]); ax.set_xticklabels(["1", "1.5", "2", "3", "5", "8"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Tokens relative to English (same sentences; log scale)", color="#555")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.set_ylim(-0.7, len(p) + 0.4)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#f47230", label="Tamil script"),
                   Line2D([], [], marker="o", ls="", color="#257de0", label="Same text, ASCII romanized")],
          loc="lower right", frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_romanized.pdf")); fig.savefig(os.path.join(OUT, "fig_romanized.png"), dpi=200)
print("saved", OUT)
