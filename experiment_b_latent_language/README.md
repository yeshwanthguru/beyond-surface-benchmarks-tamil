# Experiment B: is there an English stage when models produce Tamil?

Following Wendler et al. (2024), four-shot prompts define four tasks over 143 English–Tamil concepts
(`words_en_ta.csv`):

| Task | Prompt → answer | English in prompt? |
|---|---|---|
| `translation` | English word → Tamil word | yes |
| `repetition` | Tamil word → the same Tamil word | no |
| `cloze` (the *description* task in the paper) | Tamil description → Tamil word (122 concepts) | no, and the answer is not in the prompt |
| `en_control` | English word → the same English word | yes (readability baseline) |

With the answer appended (teacher forcing), every layer's residual stream is decoded through the
model's final normalization and output matrix (logit lens), or through a trained per-layer translator
first (tuned lens). For every model the script checks that the lens applied to the last layer
reproduces the model's own output, and stops if it does not.

**Relative English score** = (peak strict English probability in layers 30–90% deep − the same for an
unrelated English word) / the corresponding peak in `en_control`. "Strict" counts only tokens that are
the whole English word or a substantial prefix (e.g. " water"), never fragments.

## Scripts

```bash
# logit lens
python latent_language.py --models google/gemma-3-1b-pt sarvamai/sarvam-1 --out results_logit_lens
python latent_language.py --models CohereLabs/aya-expanse-8b --load_4bit --out results_logit_lens   # 7-8B models
python latent_language.py --models google/gemma-3-4b-pt --offload --out results_logit_lens         # bf16 with CPU offload

# tuned lens: train one translator per layer, then rerun with it
python train_tuned_lens.py --model sarvamai/sarvam-1 --tamil ../experiment_a_tokenization/results/baselines/train_tamil.txt --english ../experiment_a_tokenization/results/wiki_en_api.txt
python latent_language.py --models sarvamai/sarvam-1 --tuned_lens tuned_lens --out results_tuned_lens
```

**Causal test.** `causal_ablation.py` removes, at every layer 30-90% deep, the directions that the lens
reads as the English word, and checks whether the model still produces the Tamil answer. Controls:
removing an unrelated English word's directions (same number of directions) and the Tamil answer's own
first token (positive control). Prompts and seed are identical to `latent_language.py`, so accuracy
without intervention reproduces Experiment B.

```bash
python causal_ablation.py --models sarvamai/sarvam-1 google/gemma-3-1b-pt meta-llama/Llama-3.2-3B
python causal_ablation.py --models google/gemma-3-4b-pt --offload
```

## Results

- `results_logit_lens/`: the 12 models of Table 7 plus Gemma-4-E2B. Per model:
  `layers_*.csv` (per-layer means with 95% CIs), `concepts_*.csv` (per-concept peaks and correctness),
  `token_check_*.csv` (how each word is tokenized), `plot_*.png/pdf`. `summary.csv` covers the 12
  models; Gemma-4-E2B's summary is recomputed from its per-model files by
  `analysis/summarize_from_files.py`, because its run was stopped before `summary.csv` was rewritten.
- `results_causal/`: the causal test for Sarvam-1, Gemma-3-1B, Llama-3.2-3B and Gemma-3-4B. `causal_items.csv` has
  one row per concept and task with correctness, answer log-probability and the English peak under
  each condition; `causal_summary.csv` has the per-model results.
- `results_tuned_lens/`: the same files for Gemma-3-1B, Llama-3.2-1B and Sarvam-1 read with the tuned lens.
- `tuned_lens/<model>/eval.csv`: held-out KL divergence to the final-layer distribution, per layer, for
  the logit lens and the tuned lens; `train_info.json`: training settings. The trained translators
  (`translators.pt`, 140–470 MB) are not included; `train_tuned_lens.py` recreates them in 2–5 minutes per model on an 8 GB GPU.

Models: Gemma-3-1B/4B, Gemma-4-E2B, Llama-3.2-1B/3B, Llama-2-7B, Tamil-LLaMA-7B, Qwen2.5-1.5B,
Qwen3-4B, BLOOM-1.7B, Sarvam-1, Mistral-7B-v0.3, Aya Expanse 8B. Run date, seed and library versions are
in each `run_info.json`.
