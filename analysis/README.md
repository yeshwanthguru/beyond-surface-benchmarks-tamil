# Analysis scripts

Run from this folder after the experiments (or directly on the included results). Outputs go to `out/`.

| Script | Produces |
|---|---|
| `analyze_latent.py` | per-model statistics (`out/R.csv`) and correct-vs-incorrect tests with Holm correction (`out/T.csv`) for Table 7 and the findings in Section 7 |
| `fig_latent.py` | Figure 4 (`out/fig_latent.pdf`); prints Spearman's ρ |
| `fig_fertility.py` | Figure 2 (`out/fig_fertility.pdf`) |
| `compare_lenses.py` | Table 8: held-out KL and relative English scores under the logit and tuned lens |
| `summarize_from_files.py` | the Gemma-4-E2B summary reported in Section 7 |
| `multilingual_analysis.py` | Table 6 and Figure 3: merges the two multilingual runs, removes duplicate tokenizers, and estimates the script and morphology factors (`out/multilingual_*.csv`, `out/fig_multilingual.pdf`) |
| `causal_table.py` | Table 9: accuracy with the English directions removed vs. the controls, with Holm-corrected tests |
| `fig_causal.py` | Causal-test figure (`out/fig_causal.png`) |
| `fig_romanized.py` | Tamil script vs. romanized Tamil, per tokenizer (`out/fig_romanized.png`) |
