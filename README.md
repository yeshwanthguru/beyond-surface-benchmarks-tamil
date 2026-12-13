<div align="center">

# Beyond Surface Benchmarks

### How language models tokenize Tamil, and whether they think through English to produce it

[![Paper](https://img.shields.io/badge/Paper-Computational%20Linguistics%20(submitted)-b31b1b)](#citation)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Data](https://img.shields.io/badge/Data-CC%20BY--SA%204.0-lightgrey.svg)](DATA_LICENSES.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](requirements.txt)
[![Tokenizers](https://img.shields.io/badge/Tokenizers-32%20audited-orange.svg)](#model-matrix)
[![Models](https://img.shields.io/badge/LLMs-12%20probed-green.svg)](#model-matrix)
[![Hardware](https://img.shields.io/badge/Runs%20on-one%208%20GB%20GPU-informational.svg)](#reproducing-the-paper)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--6353--4033-a6ce39.svg?logo=orcid&logoColor=white)](https://orcid.org/0009-0007-6353-4033)

**Yeshwanth Guru** · Amrita School of Engineering, Chennai

</div>

---

This repository holds the code, data and results for the paper

> **Beyond Surface Benchmarks: A Structural-Mechanistic Position on Foundation Models for Tamil, with Evidence from Tokenization and Latent Language.**
> Yeshwanth Guru. Submitted to *Computational Linguistics* (position paper), 2027.

Tamil, a Dravidian language with more than 80 million speakers, is usually evaluated by what models *output*. This work looks *inside*: how tokenizers cut Tamil text, and what the hidden layers of open models contain while they produce Tamil. Everything here runs on a single 8 GB laptop GPU.

## Highlights

| | Finding | Evidence |
|---|---|---|
| 🔤 | **Tamil pays a token tax of up to 7.6×.** Llama 3 and GPT-4 need 12.25 tokens per Tamil word and split every word inside a letter (akshara); a 32k Tamil-only vocabulary needs 1.63. | 32 tokenizers, 10,000 sentences |
| 🌏 | **The script is the bigger cause.** With the tokenizer held fixed, an Indic script multiplies cost by **1.68** (95% CI 1.30–2.16) and agglutinative morphology by **1.25** (1.16–1.35). Tamil is the best-served of four Dravidian languages for 12 of 18 tokenizers. | 12 languages, FLORES-200 |
| 🔁 | **Same Tamil, Latin letters: about half the cost disappears.** Romanizing the same sentences cuts Llama 3 from 7.63× to 2.39× English. | Tamil vs. romanized Tamil |
| 🧠 | **Models pass through English even when everything is Tamil.** In a Tamil-only task, 7 of 12 models show the English word in their middle layers; this tracks task ability (Spearman ρ = 0.88, 95% CI 0.57–0.98). | Logit lens, 12 models; tuned lens, 3 |
| ⚡ | **And they need it.** Removing the English directions cuts Tamil-only accuracy by about half or more (Gemma-3-4B: 0.57 → 0.21; Sarvam-1: 0.55 → 0.29), while removing an unrelated word's directions does not (0.55, 0.56). Copying a Tamil word is unaffected. | Causal ablation, 4 models |

## Results at a glance

<p align="center"><img src="assets/fig_fertility.png" width="80%" alt="Tamil fertility per tokenizer"></p>
<p align="center"><sub><b>Tokens per Tamil word</b> for 24 distinct tokenizers. Tamil-only and Indic-adapted vocabularies need 1.6–2.6; widely used ones up to 12.25.</sub></p>

<p align="center"><img src="assets/fig_multilingual.png" width="90%" alt="Token cost relative to English in twelve languages"></p>
<p align="center"><sub><b>Same sentences, twelve languages.</b> Each point is a tokenizer; bars mark the median. Dravidian languages are the most expensive; Latin-script agglutinative languages are not.</sub></p>

<p align="center"><img src="assets/fig_romanized.png" width="80%" alt="Tamil script vs romanized Tamil"></p>
<p align="center"><sub><b>Same Tamil, two scripts.</b> Romanizing removes about half of the cost for tokenizers that cover Tamil script poorly, and adds cost for those that cover it well.</sub></p>

<p align="center"><img src="assets/fig_latent.png" width="95%" alt="English stage vs task ability"></p>
<p align="center"><sub><b>The English stage tracks ability.</b> (a) Relative English score vs. accuracy in the Tamil-only description task, 12 models. (b) Continued Tamil pre-training (Llama-2 → Tamil-LLaMA) added the English stage. (c) It grows with scale (Gemma-3 1B → 4B).</sub></p>

<p align="center"><img src="assets/fig_causal.png" width="95%" alt="Causal ablation results"></p>
<p align="center"><sub><b>Causal test.</b> Removing the English word's readout directions (orange) hurts Tamil accuracy; removing an unrelated word's directions (blue) does not. The Tamil-token removal is a positive control.</sub></p>

### What the token tax means in practice

With the Llama 3 or GPT-4 tokenizer, a 128k-token context window holds as much Tamil as about **17k tokens of English**, and the same Tamil text costs **7.6×** as much to process and takes 7.6× as many steps to generate. With the Gemma 3 / Gemini tokenizer the factor is 1.47 (about 87k tokens' worth).

## Model matrix

Every model and tokenizer used, with its source, licence and results. *Tamil cost vs English*: tokens for 2,009 FLORES-200 Tamil sentences divided by tokens for the same sentences in English. *Description acc.* and *English stage*: Experiment B, Tamil-only description task (relative English score, 0 = none).

<details open>
<summary><b>Show the full matrix (29 models and tokenizers)</b></summary>

| Model | Hugging Face | Licence | Tamil tokens / word | Tamil cost vs English | Exp. B | Description acc. | English stage | Tuned lens | Causal test |
|---|---|---|---:|---:|:---:|---:|---:|:---:|:---:|
| Llama 3.1 / 3.2 | [`meta-llama/Llama-3.2-3B`](https://huggingface.co/meta-llama/Llama-3.2-3B) | Llama 3.2 Community | 12.25 | 7.63× | ✅ | 0.20 | 0.41 | · | ✅ |
| Llama 3.2 1B | [`meta-llama/Llama-3.2-1B`](https://huggingface.co/meta-llama/Llama-3.2-1B) | Llama 3.2 Community | 12.25 | 7.63× | ✅ | 0.00 | 0.01 | ✅ | · |
| Llama 2 7B | [`meta-llama/Llama-2-7b-hf`](https://huggingface.co/meta-llama/Llama-2-7b-hf) | Llama 2 Community | 10.81 | 5.87× | ✅ | 0.00 | 0.00 | · | · |
| Tamil-LLaMA 7B | [`abhinand/tamil-llama-7b-base-v0.1`](https://huggingface.co/abhinand/tamil-llama-7b-base-v0.1) | Llama 2 Community | 2.36 | 1.24× | ✅ | 0.21 | 0.22 | · | · |
| Llama 4 Scout | [`meta-llama/Llama-4-Scout-17B-16E`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E) | Llama 4 Community | 6.09 | 3.74× | · | – | – | · | · |
| Muse Glimmer 30B | [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) | Apache 2.0 | 6.09 | 3.74× | · | – | – | · | · |
| Gemma 3 1B | [`google/gemma-3-1b-pt`](https://huggingface.co/google/gemma-3-1b-pt) | Gemma Terms of Use | 2.57 | 1.47× | ✅ | 0.13 | 0.16 | ✅ | ✅ |
| Gemma 3 4B | [`google/gemma-3-4b-pt`](https://huggingface.co/google/gemma-3-4b-pt) | Gemma Terms of Use | 2.57 | 1.47× | ✅ | 0.57 | 0.72 | · | ✅ |
| Gemma 4 E2B | [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B) | Apache 2.0 | 2.57 | 1.47× | ✅¹ | 0.38 | n/a¹ | · | · |
| Qwen 2.5 1.5B | [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B) | Apache 2.0 | 9.99 | 6.11× | ✅ | 0.00 | 0.00 | · | · |
| Qwen 2.5 3B | [`Qwen/Qwen2.5-3B`](https://huggingface.co/Qwen/Qwen2.5-3B) | Qwen Research | 9.99 | 6.11× | · | – | – | · | · |
| Qwen 3 4B | [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) | Apache 2.0 | 9.99 | 6.11× | ✅ | 0.06 | 0.27 | · | · |
| Qwen 3.6 35B-A3B | [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Apache 2.0 | 4.44 | 2.59× | · | – | – | · | · |
| Sarvam-1 | [`sarvamai/sarvam-1`](https://huggingface.co/sarvamai/sarvam-1) | Sarvam (non-commercial) | 2.53 | 1.16× | ✅ | 0.51 | 0.43 | ✅ | ✅ |
| Sarvam-30B | [`sarvamai/sarvam-30b`](https://huggingface.co/sarvamai/sarvam-30b) | Apache 2.0 | 2.58 | 1.47× | · | – | – | · | · |
| Mistral 7B v0.3 | [`mistralai/Mistral-7B-v0.3`](https://huggingface.co/mistralai/Mistral-7B-v0.3) | Apache 2.0 | 10.40 | 5.84× | ✅ | 0.00 | 0.02 | · | · |
| Mistral Nemo | [`mistralai/Mistral-Nemo-Base-2407`](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407) | Apache 2.0 | 3.76 | 2.18× | · | – | – | · | · |
| Aya Expanse 8B | [`CohereLabs/aya-expanse-8b`](https://huggingface.co/CohereLabs/aya-expanse-8b) | CC BY-NC 4.0 | 10.18 | 6.38× | ✅ | 0.05 | 0.28 | · | · |
| BLOOM 560M / 1.7B | [`bloom-560m`](https://huggingface.co/bigscience/bloom-560m) · [`bloom-1b7`](https://huggingface.co/bigscience/bloom-1b7) | BigScience RAIL 1.0 | 2.16 | 1.29× | ✅ | 0.03 | 0.01 | · | · |
| DeepSeek V3 | [`deepseek-ai/DeepSeek-V3`](https://huggingface.co/deepseek-ai/DeepSeek-V3) | DeepSeek Model Licence | 4.97 | 3.07× | · | – | – | · | · |
| DeepSeek V4 Flash | [`deepseek-ai/DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | MIT | 4.97 | 3.07× | · | – | – | · | · |
| gpt-oss 20B | [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | Apache 2.0 | 3.30 | 1.98× | · | – | – | · | · |
| Phi-4 | [`microsoft/phi-4`](https://huggingface.co/microsoft/phi-4) | MIT | 12.25 | 7.63× | · | – | – | · | · |
| mT5 base | [`google/mt5-base`](https://huggingface.co/google/mt5-base) | Apache 2.0 | 2.65 | 1.26× | · | – | – | · | · |
| XLM-R base | [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) | MIT | 2.58 | 1.35× | · | – | – | · | · |
| MuRIL | [`google/muril-base-cased`](https://huggingface.co/google/muril-base-cased) | Apache 2.0 | 1.76 | 1.06× | · | – | – | · | · |
| GPT-4 / GPT-4o | [`tiktoken`](https://github.com/openai/tiktoken) `cl100k_base` / `o200k_base` | MIT (tokenizer) | 12.25 / 3.30 | 7.63× / 1.98× | · | – | – | · | · |
| Gemini 3.1 Flash-Lite / 3.8 Flash | Gemini API token counting | Proprietary | 2.57 | 1.47× | · | – | – | · | · |
| Tamil-only SentencePiece BPE 32k | trained here ([`baselines/`](experiment_a_tokenization/results/baselines)) | CC BY-SA 4.0 | 1.63 | – | · | – | – | · | · |

¹ Gemma-4-E2B is reported separately: the logit lens reads its middle layers poorly (English-control peak 0.08), so its English-stage score is not comparable. Tokenizers with identical counts share numbers (Gemma 3/4 and Gemini; Llama 4 and Muse Glimmer; DeepSeek V3 and V4; GPT-4 and Phi-4; GPT-4o and gpt-oss; Qwen 2.5 and 3). Licences as stated on each model card (December 2026); several models require accepting their terms on Hugging Face. No model weights are redistributed here.

</details>

## Datasets

| Dataset | Used for | Source | Licence |
|---|---|---|---|
| Tamil Wikipedia (12,017 random article introductions) | Main tokenizer audit, Tamil-only vocabularies, tuned-lens training | [ta.wikipedia.org](https://ta.wikipedia.org) via the MediaWiki API · [`test_tamil.txt`](experiment_a_tokenization/results/test_tamil.txt) | CC BY-SA 4.0 |
| English Wikipedia (random article introductions) | English reference, tuned-lens training | [en.wikipedia.org](https://en.wikipedia.org) · [`wiki_en_api.txt`](experiment_a_tokenization/results/wiki_en_api.txt) | CC BY-SA 4.0 |
| Tamil Wikisource | Literary register | [ta.wikisource.org](https://ta.wikisource.org) · [`wikisource_eval.txt`](experiment_a_tokenization/results_robustness/sets/wikisource_eval.txt) | Public domain / CC BY-SA |
| Tirukkural (1,330 couplets) | Classical register | [tk120404/thirukkural](https://github.com/tk120404/thirukkural) · [`kural_eval.txt`](experiment_a_tokenization/results_robustness/sets/kural_eval.txt) | Public domain |
| FLORES-200 dev + devtest (2,009 sentences × 13 languages) | Parallel cost, twelve-language comparison, romanization | [facebookresearch/flores](https://github.com/facebookresearch/flores/tree/main/flores200) | CC BY-SA 4.0 |
| English–Tamil concept list (143 concepts, 122 Tamil descriptions) | Experiment B, causal test | [`words_en_ta.csv`](experiment_b_latent_language/words_en_ta.csv), written for this study | CC BY 4.0 |

Details in [`DATA_LICENSES.md`](DATA_LICENSES.md).

## Repository structure

```
beyond-surface-benchmarks-tamil/
├── experiment_a_tokenization/      Tokenizer audit (CPU only)
│   ├── fertility_experiment.py       main audit: fertility, CPT, word fragmentation, akshara splits
│   ├── robustness_experiment.py      four registers + parallel Tamil/English cost, bootstrap CIs
│   ├── multilingual_experiment.py    twelve-language comparison on FLORES-200
│   ├── romanized_experiment.py       Tamil script vs. ISO 15919 vs. ASCII romanization
│   └── results*/                     all outputs, test sentences, trained Tamil vocabularies
├── experiment_b_latent_language/   What the layers contain (GPU)
│   ├── latent_language.py            logit lens / tuned lens over four tasks
│   ├── train_tuned_lens.py           per-layer affine translators
│   ├── causal_ablation.py            removes the English directions and measures accuracy
│   ├── words_en_ta.csv               the concept list
│   └── results_*/                    per-layer, per-concept and summary results
├── analysis/                       Scripts that recompute every table and figure in the paper
├── literature_review/              Search records and screening log of the structured review
└── assets/                         Figures used in this README
```

## Reproducing the paper

```bash
git clone https://github.com/yeshwanthguru/beyond-surface-benchmarks-tamil.git
cd beyond-surface-benchmarks-tamil
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
huggingface-cli login      # gated models (Llama, Gemma, Mistral, Sarvam, Aya) need their licences accepted
```

<details>
<summary><b>Experiment A — tokenizer audit</b> (CPU, about an hour)</summary>

```bash
cd experiment_a_tokenization
python fertility_experiment.py --tamil_file results/test_tamil.txt --english_file results/wiki_en_api.txt --out results_rerun
python robustness_experiment.py --sets wiki wikisource kural flores --contact you@example.com
python multilingual_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz
python romanized_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz
```
</details>

<details>
<summary><b>Experiment B — logit lens, tuned lens and causal test</b> (one 8 GB GPU)</summary>

```bash
cd experiment_b_latent_language
python latent_language.py --models google/gemma-3-1b-pt sarvamai/sarvam-1 --out results_logit_lens
python latent_language.py --models CohereLabs/aya-expanse-8b --load_4bit --out results_logit_lens
python train_tuned_lens.py --model sarvamai/sarvam-1 --tamil ../experiment_a_tokenization/results/baselines/train_tamil.txt --english ../experiment_a_tokenization/results/wiki_en_api.txt
python latent_language.py --models sarvamai/sarvam-1 --tuned_lens tuned_lens --out results_tuned_lens
python causal_ablation.py --models sarvamai/sarvam-1 google/gemma-3-1b-pt meta-llama/Llama-3.2-3B
```
</details>

<details>
<summary><b>Tables and figures</b></summary>

```bash
cd analysis
python fig_fertility.py && python multilingual_analysis.py && python fig_romanized.py
python analyze_latent.py && python fig_latent.py
python compare_lenses.py && python causal_table.py && python fig_causal.py
python summarize_from_files.py google/gemma-4-E2B
```
Outputs go to `analysis/out/`. The included result files reproduce every number in the paper without rerunning the experiments.
</details>

Each run writes a `run_info.json` with dates, seeds, sample sizes, library versions and any failures. The experiment folders have their own READMEs with the full list of measures and options.

## Citation

```bibtex
@article{guru2027beyond,
  title   = {Beyond Surface Benchmarks: A Structural-Mechanistic Position on Foundation Models for Tamil,
             with Evidence from Tokenization and Latent Language},
  author  = {Guru, Yeshwanth},
  journal = {Computational Linguistics},
  year    = {2027},
  note    = {Submitted},
  url     = {https://github.com/yeshwanthguru/beyond-surface-benchmarks-tamil}
}
```

## Licence

Code: [MIT](LICENSE). Data files keep the licences of their sources ([`DATA_LICENSES.md`](DATA_LICENSES.md)). Models are used under their own licences, listed in the [model matrix](#model-matrix); none are redistributed.
