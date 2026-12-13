# Beyond Surface Benchmarks: Tamil tokenization and latent-language experiments

Code, data and results for the paper

> **Beyond Surface Benchmarks: A Structural-Mechanistic Position on Foundation Models for Tamil, with Evidence from Tokenization and Latent Language**
> Yeshwanth Guru. Submitted to *Computational Linguistics* (position paper), 2027.

The repository holds two experiments and the literature-review log:

| Folder | What it contains | Paper |
|---|---|---|
| `experiment_a_tokenization/` | Tamil tokenizer audit: fertility, characters per token, word fragmentation and akshara split rate for 32 tokenizers (24 distinct), plus robustness across text types, a parallel Tamil/English cost ratio, and a twelve-language comparison on FLORES-200 | Section 6, Tables 4–6, Figures 2–3 |
| `experiment_b_latent_language/` | Logit-lens, tuned-lens and causal-ablation study of whether 1–8B models pass through English while producing Tamil (12 models, plus Gemma-4-E2B reported separately) | Section 7, Tables 7–9, Figure 4 |
| `analysis/` | Scripts that compute the statistics and figures reported in the paper from the result files | Sections 6–7 |
| `literature_review/` | Search records and screening log of the structured review | Section 2, Appendix A |

## Main results

**Tokenization.** Tamil costs between 1.61 and 12.25 tokens per word depending on the tokenizer. The
tokenizers of Llama 3, GPT-4, Qwen 2.5/3 and Mistral-7B split nearly every Tamil word inside an akshara
and need up to 7.6 times as many tokens as English for the same content (FLORES-200), while a 32k
Tamil-only SentencePiece vocabulary needs 1.63. Rankings are stable across encyclopedic, literary,
classical and news text. On parallel text in twelve languages, an Indic script raises token cost about
1.7-fold and agglutinative morphology about 1.25-fold (tokenizer held fixed); Tamil is the cheapest of
the four Dravidian languages for 12 of 18 tokenizers. Writing the same Tamil sentences in Latin script
removes about half of the cost for widely used tokenizers.

**Latent language.** In a Tamil-only description task, 7 of 12 models assign substantial probability to
the English word in their upper-middle layers before producing the Tamil answer. This English stage is
rank-correlated with task accuracy (Spearman ρ = 0.88), tends to be stronger for correctly answered
items, and was added rather than removed by continued Tamil pre-training of Llama-2 (Tamil-LLaMA). A
tuned-lens check on three models weakens the English signal; in the description task it remains clear
for Sarvam-1. Removing the English-aligned directions in layers 30-90% deep roughly halves accuracy
on the Tamil-only description task in Sarvam-1, Llama-3.2-3B and Gemma-3-1B, while removing an
unrelated word's directions does not; copying a Tamil word is unaffected.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
huggingface-cli login   # needed for gated models (Llama, Gemma, Mistral, Sarvam, Aya)
```

Gated models require accepting their licences on Hugging Face first. Experiment A downloads only
tokenizer files and runs on a CPU. Experiment B downloads model weights and was run on a single 8 GB
laptop GPU (models up to 3B in bfloat16, 4B with partial CPU offload, 7–8B in 4-bit NF4).

## Reproducing the paper

```bash
# Experiment A (tokenizer audit, ~30-60 min on CPU)
cd experiment_a_tokenization
python fertility_experiment.py --source wikiapi --contact you@example.com --out results
python robustness_experiment.py --sets wiki wikisource kural flores --contact you@example.com
python multilingual_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz
python romanized_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz

# Experiment B (logit lens; one model at a time is fine)
cd ../experiment_b_latent_language
python latent_language.py --models google/gemma-3-1b-pt meta-llama/Llama-3.2-1B --out results_logit_lens
python latent_language.py --models mistralai/Mistral-7B-v0.3 --load_4bit --out results_logit_lens

# Tuned lens (Table 8)
python train_tuned_lens.py --model google/gemma-3-1b-pt --tamil ../experiment_a_tokenization/results/baselines/train_tamil.txt --english ../experiment_a_tokenization/results/wiki_en_api.txt
python latent_language.py --models google/gemma-3-1b-pt --tuned_lens tuned_lens --out results_tuned_lens

# Statistics and figures
cd ../analysis
python analyze_latent.py && python fig_latent.py && python fig_fertility.py
python multilingual_analysis.py
python compare_lenses.py
python causal_table.py
python summarize_from_files.py google/gemma-4-E2B
```

The exact test sentences, training split and evaluation sets used in the paper are included, so the
tokenizer audit can be rerun on identical text with `--tamil_file results/test_tamil.txt`. Each run
writes a `run_info.json` with dates, sample sizes, seeds, library versions and any failures.

## Licence

Code: MIT (see `LICENSE`). Data files keep the licences of their sources (see `DATA_LICENSES.md`). No
model weights are included.

## Citation

See `CITATION.cff`.
