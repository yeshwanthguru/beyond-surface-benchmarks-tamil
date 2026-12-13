# Experiment A: Tamil tokenizer audit

Measures how efficiently each tokenizer represents Tamil on 10,000 held-out Tamil Wikipedia sentences
(about 115,900 words).

| Metric | Meaning | Better |
|---|---|---|
| `fertility` | tokens per whitespace word on running text | lower |
| `CPT` / `GPT` | Unicode characters / grapheme clusters (aksharas) per token | higher |
| `WFR_%` | share of Tamil words split into more than one token | lower |
| `akshara_split_%` | share of words with a token boundary inside an akshara (e.g. a consonant cut from its vowel sign or pulli, or a split inside the UTF-8 bytes of one code point) | lower |
| `ta_en_ratio` | Tamil fertility / English fertility for the same tokenizer (non-parallel text) | closer to 1 |

## Scripts

- `fertility_experiment.py`: the main audit. Released tokenizers are listed in `DEFAULT_TOKENIZERS`;
  it also trains Tamil-only SentencePiece BPE and Unigram vocabularies (16k, 32k) and a Morfessor
  baseline on a disjoint training split, and can count tokens through the Gemini `countTokens`
  endpoint (`--gemini MODEL`, needs `GEMINI_API_KEY`).
- `multilingual_experiment.py`: runs the same tokenizers on FLORES-200 in twelve languages (four
  Dravidian, two Indo-Aryan, three agglutinative Latin-script, Korean, two fusional controls) and
  reports token cost relative to English on the same sentences.
- `romanized_experiment.py`: transliterates the FLORES-200 Tamil sentences into Latin script (ISO 15919
  and a simplified ASCII romanization) and measures the same tokenizers on all three versions, so that
  only the script changes.
- `robustness_experiment.py`: re-evaluates the same tokenizers on four kinds of text (Wikipedia,
  Wikisource, the Tirukkural couplets, FLORES-200) with 95% bootstrap confidence intervals, and
  computes the parallel Tamil/English token ratio on FLORES-200.

```bash
python fertility_experiment.py --source wikiapi --contact you@example.com --out results
# rerun on the exact sentences used in the paper:
python fertility_experiment.py --tamil_file results/test_tamil.txt --english_file results/wiki_en_api.txt --out results_rerun
python robustness_experiment.py --sets wiki wikisource kural flores --contact you@example.com
python multilingual_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz
python romanized_experiment.py --flores_tgz results_robustness/sets/flores200_dataset.tar.gz
```

The tokenizer list in `fertility_experiment.py` (`DEFAULT_TOKENIZERS`) includes every released
tokenizer in the paper, including the 2026 releases (Gemma 4, Sarvam-30B, Qwen 3.6, DeepSeek-V4, Muse
Glimmer), so one run of each script covers them all. For the paper these were run in a second pass,
which is why some results come in two folders. The two Gemini models are counted through the API:

```bash
export GEMINI_API_KEY=...          # Windows PowerShell: $env:GEMINI_API_KEY="..."
python fertility_experiment.py --tamil_file results/test_tamil.txt --english_file results/wiki_en_api.txt --gemini gemini-3.1-flash-lite gemini-3.8-flash --out results_rerun
```

Tokenizers that fail to load are skipped and listed under `failures` in `run_info.json`. A validity
check requires each tokenizer to reproduce at least 95% of a 2,000-sentence sample exactly after
decoding.

## Results

- `results/results.csv`, `results/results.md`: all metrics as written by the script.
- `results/results_paper.csv`: the values reported in the paper (Table 4). It differs from
  `results.csv` in two ways:
  1. **Gemini counts are separator-corrected.** Sentences are sent to the API in batches of 50 joined by
     line breaks, and each line break costs one token. 10,000 sentences in 200 batches add 9,800
     tokens, which are subtracted. The current script measures and subtracts this cost automatically.
  2. **Grok-2 is excluded**, because its tokenizer could not be loaded correctly with standard tooling.
     IndicBERT is kept in both files but excluded in the paper: it fails the round-trip check (92.2%).
- `results/baselines/`: the trained SentencePiece models and the Tamil training split.
- `results/test_tamil.txt`: the exact test sentences; `results/wiki_en_api.txt`: the English reference.
- `results_robustness/`: robustness results for the tokenizers of the first run, with the evaluation
  texts in `sets/`.
- `results_multilingual/`, `results_multilingual_2026/`: the twelve-language FLORES-200 comparison for
  the first and the 2026 tokenizers (`analysis/multilingual_analysis.py` merges them).
- `results_romanized/`: Tamil script vs. ISO 15919 vs. ASCII romanization of the same sentences.
- `results_robustness_2026/`: the same analysis for tokenizers released in 2026 (Gemma 4, Sarvam-30B,
  Qwen 3.6). One Wikipedia sentence was dropped when the set was reloaded, so these Wikipedia values
  can differ by 0.01 from the first run.

Tokenizers that produced identical token counts are reported once in the paper: GPT-4o and gpt-oss;
GPT-4 and Phi-4; Qwen 2.5 and Qwen 3; Gemma 3, Gemma 4 and the two Gemini models; Llama 4 Scout and
Muse Glimmer; DeepSeek-V3 and DeepSeek-V4.
