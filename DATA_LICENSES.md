# Data sources and licences

| File(s) | Source | Licence |
|---|---|---|
| `experiment_a_tokenization/results/test_tamil.txt`, `results/baselines/train_tamil.txt`, `results_robustness*/sets/wiki_eval.txt` | Tamil Wikipedia (random article introductions via the MediaWiki API, retrieved 13 December 2026) | CC BY-SA 4.0 |
| `experiment_a_tokenization/results/wiki_en_api.txt` | English Wikipedia (random article introductions via the MediaWiki API) | CC BY-SA 4.0 |
| `results_robustness/sets/wikisource_eval.txt` | Tamil Wikisource (random pages) | Public domain / CC BY-SA 4.0, per page |
| `results_robustness/sets/kural_eval.txt` | Tirukkural, the 1,330 original couplets (from [tk120404/thirukkural](https://github.com/tk120404/thirukkural); commentaries and translations not used) | Public domain |
| `results_robustness/sets/flores_eval.txt`, `flores_eval_en.txt` | FLORES-200 dev and devtest (Tamil and English) | CC BY-SA 4.0 |
| `experiment_a_tokenization/results/baselines/*.model`, `*.vocab` | SentencePiece vocabularies trained here on `train_tamil.txt` | CC BY-SA 4.0 (derived from Wikipedia) |
| `experiment_b_latent_language/words_en_ta.csv` | English–Tamil concept list and Tamil descriptions written for this study | CC BY 4.0 |
| All result files (`*.csv`, `*.json`, figures) | Produced by the scripts in this repository | CC BY 4.0 |

No model weights are redistributed. Models and tokenizers were downloaded from their providers and used
under their own licences; the paper's appendix lists each model and its licence. Two models used in
Experiment B (Sarvam-1, Aya Expanse 8B) have non-commercial licences; this repository contains only
statistics computed from them.
