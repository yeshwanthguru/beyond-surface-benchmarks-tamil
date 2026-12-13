"""Table 6 and Figure 3 of the paper: token cost relative to English on FLORES-200 in twelve languages.

Merges the two multilingual runs (the 2026 tokenizers were run in a second pass), keeps one tokenizer
from each group with identical counts in every language, drops tokenizers that fail the round-trip
check in any language, and estimates how much an Indic script and agglutinative morphology raise the
token cost, with tokenizer fixed effects and 95% CIs from resampling tokenizers.
"""
import os
import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(H, "..", "experiment_a_tokenization")
OUT = os.path.join(H, "out"); os.makedirs(OUT, exist_ok=True)
df = pd.concat([pd.read_csv(os.path.join(A, d, "multilingual_results.csv"))
                for d in ("results_multilingual", "results_multilingual_2026")])

# identical counts in every language -> keep the first; any invalid language -> drop the tokenizer
sig = df.groupby("tokenizer").apply(lambda g: tuple(g.sort_values("lang")["tokens"]))
dups = sig[sig.duplicated(keep="first")].index
invalid = df.loc[~df["valid"], "tokenizer"].unique()
u = df[~df["tokenizer"].isin(set(dups) | set(invalid))].copy()
print(f"{u.tokenizer.nunique()} distinct tokenizers; identical: {list(dups)}; invalid: {list(invalid)}")

summ = (u.groupby(["language", "group"])
        .agg(words_vs_en=("words_ratio", "first"), median=("parallel_ratio", "median"),
             q1=("parallel_ratio", lambda x: x.quantile(.25)), q3=("parallel_ratio", lambda x: x.quantile(.75)),
             min=("parallel_ratio", "min"), max=("parallel_ratio", "max"))
        .sort_values("median").reset_index())
summ.to_csv(os.path.join(OUT, "multilingual_table.csv"), index=False)
print(summ.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

u["indic"] = u["group"].isin(["Dravidian", "Indo-Aryan"]).astype(float)
u["aggl"] = (u["group"].str.startswith("Agglutinative") | (u["group"] == "Dravidian")).astype(float)
u["dravidian"] = (u["group"] == "Dravidian").astype(float)
u["y"] = np.log(u["parallel_ratio"])
TERMS = ["indic", "aggl", "dravidian"]


def fit(d):
    X = pd.get_dummies(d["tokenizer"]).astype(float)
    for t in TERMS:
        X[t] = d[t].values
    beta = np.linalg.lstsq(X.values, d["y"].values, rcond=None)[0]
    return np.exp([dict(zip(X.columns, beta))[t] for t in TERMS])


est = fit(u)
toks = sorted(u["tokenizer"].unique())
rng = np.random.default_rng(13)
boot = []
for _ in range(2000):
    pick = rng.choice(toks, len(toks))
    d = pd.concat([u[u.tokenizer == t].assign(tokenizer=f"{t}#{i}") for i, t in enumerate(pick)])
    boot.append(fit(d))
lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
eff = pd.DataFrame({"factor": ["Indic script", "agglutinative morphology", "Dravidian (beyond both)"],
                    "multiplier": est, "ci_low": lo, "ci_high": hi})
eff.to_csv(os.path.join(OUT, "multilingual_factors.csv"), index=False)
print(eff.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

p = u.pivot(index="tokenizer", columns="language", values="parallel_ratio")
dr = ["Tamil", "Malayalam", "Telugu", "Kannada"]
print(f"Tamil is the cheapest Dravidian language for {(p[dr].idxmin(axis=1) == 'Tamil').sum()} of {len(p)} tokenizers")

# figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
cols = {"Dravidian": "#f47230", "Indo-Aryan": "#c9a227", "Agglutinative (Latin)": "#257de0",
        "Agglutinative (Hangul)": "#8e5bd1", "Fusional (Latin)": "#8a8f98"}
med = u.groupby("language")["parallel_ratio"].median().sort_values()
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.2, 3.1))
for i, lang in enumerate(med.index):
    s = u[u.language == lang]
    ax.scatter(i + rng.uniform(-0.17, 0.17, len(s)), s["parallel_ratio"], s=13, color=cols[s.group.iloc[0]],
               alpha=0.75, edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot([i - 0.3, i + 0.3], [med[lang]] * 2, color="#222", lw=1.4, zorder=4)
ax.set_yscale("log"); ax.set_yticks([1, 1.5, 2, 3, 5, 8, 11]); ax.set_yticklabels(["1", "1.5", "2", "3", "5", "8", "11"])
ax.set_ylim(0.95, 12.5); ax.set_xticks(range(len(med))); ax.set_xticklabels(med.index, rotation=35, ha="right")
ax.set_ylabel("Tokens relative to English\n(same sentences; log scale)", color="#555")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
h = [Line2D([], [], marker="o", ls="", color=c, label=l, markersize=4.5) for l, c in cols.items()]
h.append(Line2D([], [], color="#222", lw=1.4, label="Median over tokenizers"))
ax.legend(handles=h, loc="upper left", frameon=False, fontsize=6.8, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_multilingual.pdf")); fig.savefig(os.path.join(OUT, "fig_multilingual.png"), dpi=200)
print("saved", OUT)
