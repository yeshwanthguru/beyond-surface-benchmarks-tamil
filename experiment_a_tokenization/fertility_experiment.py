#!/usr/bin/env python3
"""
Experiment A -- Tamil tokenizer fertility audit.

Measures, for each tokenizer, on a held-out Tamil sample:
  * fertility        : tokens per word on running text (lower is better)
  * CPT              : Unicode characters (code points) per token (higher is better)
  * GPT              : grapheme clusters (aksharas) per token (higher is better)
  * WFR              : word fragmentation rate, % of words split into >1 token
  * akshara_split    : % of words where a token boundary falls INSIDE a grapheme
                       cluster (e.g. consonant separated from its vowel sign or pulli,
                       or a byte-level split inside one code point)
  * en_fertility     : fertility on an English reference sample (same tokenizer)

Tokenizer families covered:
  1. Hugging Face tokenizers (Llama-3.x, Gemma, Qwen, Tamil-LLaMA, Sarvam, mT5, ...)
  2. OpenAI tiktoken encodings (cl100k_base = GPT-4, o200k_base = GPT-4o)
  3. Baselines trained here on a Tamil-only training split:
       SentencePiece BPE / Unigram (16k, 32k) and a Morfessor morphological baseline

Usage (see README.md):
  python fertility_experiment.py --out results/
  python fertility_experiment.py --tamil_file my_tamil.txt --english_file my_en.txt --out results/

No GPU is required. Gated models (Llama, Gemma) need `huggingface-cli login`
and an accepted licence on their model pages; anything that fails is skipped
and logged, never silently dropped.
"""
import argparse
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter

import regex  # supports \X (extended grapheme clusters)

TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
WORD_STRIP = re.compile(r"^[^\w\u0B80-\u0BFF]+|[^\w\u0B80-\u0BFF]+$")

# ---------------------------------------------------------------------------
# Tokenizers to evaluate. Edit freely. Format: (display name, kind, identifier)
#   kind = "hf" (Hugging Face repo id) | "tiktoken" (encoding name)
# Note: Llama-3.1 and Llama-3.2 share the same 128k tokenizer, so only one is listed.
# ---------------------------------------------------------------------------
DEFAULT_TOKENIZERS = [
    ("Llama-3.2-3B (also Llama-3.1)", "hf", "meta-llama/Llama-3.2-3B"),
    ("Llama-2-7B", "hf", "meta-llama/Llama-2-7b-hf"),
    ("Gemma-3-1B", "hf", "google/gemma-3-1b-pt"),
    ("Qwen2.5-3B", "hf", "Qwen/Qwen2.5-3B"),
    ("Qwen3-4B", "hf", "Qwen/Qwen3-4B"),
    ("Mistral-7B-v0.3", "hf", "mistralai/Mistral-7B-v0.3"),
    ("Tamil-LLaMA-7B (vocab-extended)", "hf", "abhinand/tamil-llama-7b-base-v0.1"),
    ("Sarvam-1 (Indic)", "hf", "sarvamai/sarvam-1"),
    ("mT5-base (250k SPM)", "hf", "google/mt5-base"),
    ("XLM-R-base (250k SPM)", "hf", "FacebookAI/xlm-roberta-base"),
    ("IndicBERT", "hf", "ai4bharat/indic-bert"),
    ("DeepSeek-V3", "hf", "deepseek-ai/DeepSeek-V3"),
    ("OpenAI gpt-oss-20b", "hf", "openai/gpt-oss-20b"),
    ("Phi-4", "hf", "microsoft/phi-4"),
    ("Mistral-Nemo (Tekken)", "hf", "mistralai/Mistral-Nemo-Base-2407"),
    ("BLOOM (Tamil in training data)", "hf", "bigscience/bloom-560m"),
    ("MuRIL (Indian languages)", "hf", "google/muril-base-cased"),
    ("Llama-4-Scout", "hf", "meta-llama/Llama-4-Scout-17B-16E"),
    ("Aya-Expanse-8B", "hf", "CohereLabs/aya-expanse-8b"),
    # 2026 releases (added in a second run; see README)
    ("Gemma-4", "hf", "google/gemma-4-E2B"),
    ("Sarvam-30B", "hf", "sarvamai/sarvam-30b"),
    ("Qwen3.6", "hf", "Qwen/Qwen3.6-35B-A3B"),
    ("DeepSeek-V4", "hf", "deepseek-ai/DeepSeek-V4-Flash"),
    ("Muse-Glimmer-30B", "hf", "meta-models/Muse-Glimmer-30B"),
    ("GPT-4 (cl100k_base)", "tiktoken", "cl100k_base"),
    ("GPT-4o (o200k_base)", "tiktoken", "o200k_base"),
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def tamil_ratio(s):
    letters = [c for c in s if not c.isspace() and not unicodedata.category(c).startswith("P")]
    if not letters:
        return 0.0
    return sum(1 for c in letters if TAMIL_RE.match(c)) / len(letters)


def split_sentences(text):
    for para in text.split("\n"):
        for s in re.split(r"(?<=[.!?।])\s+", para.strip()):
            s = s.strip()
            if s:
                yield s


def load_lines_from_file(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield from split_sentences(line)


def load_wikipedia(lang, max_docs, seed):
    """Stream Wikipedia from the Hugging Face hub (public, no login)."""
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    for i, ex in enumerate(ds):
        if i >= max_docs:
            break
        yield from split_sentences(ex["text"])


def load_wikipedia_api(lang, n_articles, seed, cache_dir=".", contact="", delay=1.0):
    """Fallback loader using the public MediaWiki API (no pyarrow / datasets needed).
    Fetches article introductions in batches of 20 random articles, politely
    (one request at a time, `delay` seconds apart, backing off on HTTP 429), and
    caches the text so later runs are identical and need no network."""
    import requests
    cache = os.path.join(cache_dir, f"wiki_{lang}_api.txt")
    texts = []
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            texts = [t for t in f.read().split("\n\n") if t.strip()]
        print(f"[data] cache {cache}: {len(texts)} articles already saved", flush=True)
    url = f"https://{lang}.wikipedia.org/w/api.php"
    ua = "TamilTokenizerFertilityStudy/1.1 (academic research"
    ua += f"; {contact})" if contact else ")"
    headers = {"User-Agent": ua, "Accept-Encoding": "gzip"}
    session = requests.Session()
    backoff, fails = delay, 0
    while len(texts) < n_articles:
        params = {"action": "query", "format": "json", "generator": "random", "grnnamespace": 0,
                  "grnlimit": 20, "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 20,
                  "maxlag": 5}
        try:
            r = session.get(url, params=params, headers=headers, timeout=30)
            if r.status_code == 429 or "maxlag" in r.text[:200]:
                wait = int(r.headers.get("Retry-After", 0) or 0) or min(30 * 2 ** fails, 300)
                fails += 1
                print(f"[data] Wikipedia asked us to slow down; waiting {wait}s "
                      f"({len(texts)}/{n_articles} articles saved so far)", flush=True)
                if fails > 8:
                    print("[data] still rate-limited; continuing with what has been saved", flush=True)
                    break
                time.sleep(wait)
                backoff = min(backoff * 1.5, 5.0)
                continue
            r.raise_for_status()
            pages = r.json().get("query", {}).get("pages", {})
            fails = 0
        except Exception as e:  # noqa: BLE001
            print(f"[data] network error ({type(e).__name__}); retrying in 10s", flush=True)
            time.sleep(10)
            continue
        new = [(pg.get("extract") or "").strip().replace("\n\n", "\n") for pg in pages.values()]
        new = [t for t in new if t]
        texts.extend(new)
        with open(cache, "a", encoding="utf-8") as f:  # save as we go, so Ctrl+C loses nothing
            for t in new:
                f.write(t + "\n\n")
        if len(texts) // 20 % 10 == 0:
            print(f"[data] {lang}: {len(texts)}/{n_articles} articles", flush=True)
        time.sleep(backoff)
    for t in texts:
        yield from split_sentences(t)


def clean_tamil(sentences, min_words=5, max_words=60, min_ratio=0.85):
    seen = set()
    for s in sentences:
        s = unicodedata.normalize("NFC", s)
        s = s.replace("\u200c", "").replace("\u200d", "")  # strip ZWNJ/ZWJ
        n = len(s.split())
        if not (min_words <= n <= max_words):
            continue
        if tamil_ratio(s) < min_ratio:
            continue
        if s in seen:
            continue
        seen.add(s)
        yield s


def clean_english(sentences, min_words=5, max_words=60):
    seen = set()
    for s in sentences:
        n = len(s.split())
        if min_words <= n <= max_words and s.isascii() and s not in seen:
            seen.add(s)
            yield s


def words_of(sentence, tamil_only=True):
    out = []
    for w in sentence.split():
        w = WORD_STRIP.sub("", w)
        if not w:
            continue
        if tamil_only and not TAMIL_RE.search(w):
            continue
        out.append(w)
    return out


# ---------------------------------------------------------------------------
# Tokenizer wrappers: every wrapper exposes
#   encode_text(str) -> list[int]            (no special tokens)
#   word_pieces(word) -> list[str] or None   (surface strings, for boundary checks)
# ---------------------------------------------------------------------------
class HFTok:
    def __init__(self, repo):
        from transformers import AutoTokenizer
        if os.path.isfile(repo):  # GGUF file (llama.cpp) or Ollama blob
            self.tok = AutoTokenizer.from_pretrained(os.path.dirname(os.path.abspath(repo)),
                                                     gguf_file=os.path.basename(repo))
        else:  # Hugging Face repo id or local folder containing tokenizer files
            kw = {}
            if "indic-bert" in repo.lower() or "albert" in repo.lower():
                kw["keep_accents"] = True  # default ALBERT normalisation deletes Tamil vowel signs and pulli
            self.tok = AutoTokenizer.from_pretrained(repo, use_fast=True, trust_remote_code=False, **kw)
        self.fast = getattr(self.tok, "is_fast", False)
        self.vocab_size = len(self.tok)

    def encode_text(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def word_tokens(self, w):
        # leading space so the word is tokenized as it appears mid-sentence
        return self.tok.encode(" " + w, add_special_tokens=False)

    def word_boundaries(self, w):
        """Character offsets (within w) where a new token starts, or None."""
        if not self.fast:
            return None
        enc = self.tok(" " + w, add_special_tokens=False, return_offsets_mapping=True)
        spans = [(max(a - 1, 0), max(b - 1, 0)) for a, b in enc["offset_mapping"]]
        return spans


class TiktokenTok:
    def __init__(self, name):
        import tiktoken
        self.enc = tiktoken.get_encoding(name)
        self.vocab_size = self.enc.n_vocab

    def encode_text(self, s):
        return self.enc.encode(s)

    def decode(self, ids):
        return self.enc.decode(ids)

    def word_tokens(self, w):
        return self.enc.encode(" " + w)

    def word_boundaries(self, w):
        # decode each token's bytes and accumulate byte offsets -> char offsets
        ids = self.enc.encode(" " + w)
        raw = (" " + w).encode("utf-8")
        b2c = {}
        ci = 0
        bi = 0
        for ch in " " + w:  # map only byte offsets where a character STARTS
            b2c[bi] = ci
            bi += len(ch.encode("utf-8"))
            ci += 1
        b2c[len(raw)] = ci
        spans, pos = [], 0
        for t in ids:
            n = len(self.enc.decode_single_token_bytes(t))
            start_b, end_b = pos, pos + n
            s_c, e_c = b2c.get(start_b), b2c.get(end_b)
            if s_c is None or e_c is None:
                spans.append((-1, -1))  # token starts or ends inside a code point (byte-level split)
            else:
                spans.append((max(s_c - 1, 0), max(e_c - 1, 0)))  # -1 removes the leading space
            pos = end_b
        return spans


class SPMTok:
    def __init__(self, model_file):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        self.vocab_size = self.sp.get_piece_size()

    def encode_text(self, s):
        return self.sp.encode(s)

    def decode(self, ids):
        return self.sp.decode(ids)

    def word_tokens(self, w):
        return self.sp.encode(w)

    def word_boundaries(self, w):
        pieces = self.sp.encode(w, out_type=str)
        spans, pos = [], 0
        for p in pieces:
            p = p.replace("\u2581", "")
            spans.append((pos, pos + len(p)))
            pos += len(p)
        return spans


class APICountTok:
    """Token counts from the Gemini token-counting endpoint (no tokenizer download).
    Only text-level metrics (fertility, CPT, GPT) are available; word-level metrics are NaN.
    Sentences are sent in chunks to keep the number of requests small."""

    def __init__(self, provider, model, chunk=50, delay=1.0):
        import requests
        self.requests, self.provider, self.model = requests, provider, model
        self.chunk, self.delay, self.vocab_size = chunk, delay, None
        self.key = os.environ.get("GEMINI_API_KEY") or sys.exit("Set GEMINI_API_KEY first")
        self.overhead = 0
        print(f"    [{model}] connecting to the {provider} token-counting API ...", flush=True)
        self.overhead = self._count("a") - 1  # fixed tokens the API adds per request
        # chunks are joined with "\n"; measure what one separator costs so it can be removed
        self.sep = self._count("a\na") - 2 * self._count("a")
        print(f"    [{model}] connected (per-request overhead: {self.overhead} tokens, "
              f"separator: {self.sep} token(s), subtracted)", flush=True)

    def _count(self, text):
        for attempt in range(6):
            r = self.requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:countTokens",
                params={"key": self.key}, json={"contents": [{"parts": [{"text": text}]}]}, timeout=60)
            field = "totalTokens"
            if r.status_code == 429:
                wait = 20 * (attempt + 1)
                print(f"    [{self.model}] rate limit reached; waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(self.delay)
            return int(r.json()[field]) - self.overhead
        raise RuntimeError("rate-limited repeatedly")

    def count_batch(self, sentences, label=""):
        total, t0 = 0, time.time()
        n_chunks = (len(sentences) + self.chunk - 1) // self.chunk
        for k, i in enumerate(range(0, len(sentences), self.chunk), 1):
            part = sentences[i:i + self.chunk]
            total += self._count("\n".join(part)) - self.sep * (len(part) - 1)
            if k % 10 == 0 or k == n_chunks:
                done = min(i + self.chunk, len(sentences))
                eta = (time.time() - t0) / k * (n_chunks - k)
                print(f"    [{self.model}] {label}: {done:,}/{len(sentences):,} sentences, "
                      f"{total:,} tokens so far, ~{eta / 60:.1f} min left", flush=True)
        return total


class MorfessorTok:
    """Morphological baseline: each word -> Morfessor morphs; text = sum over words."""

    def __init__(self, model):
        self.model = model
        self.cache = {}
        try:
            self.vocab_size = len(model.get_constructions())
        except Exception:  # noqa: BLE001
            self.vocab_size = None

    def seg(self, w):
        if w not in self.cache:
            self.cache[w] = self.model.viterbi_segment(w)[0]
        return self.cache[w]

    def encode_text(self, s):
        n = 0
        for w in s.split():
            w = WORD_STRIP.sub("", w)
            if w:
                n += len(self.seg(w))
        return [0] * n

    def word_tokens(self, w):
        return self.seg(w)

    def word_boundaries(self, w):
        spans, pos = [], 0
        for m in self.seg(w):
            spans.append((pos, pos + len(m)))
            pos += len(m)
        return spans


def resolve_ollama(model):
    """Map an Ollama model name (e.g. 'llama3.2:3b') to its GGUF blob on disk."""
    name, _, tag = model.partition(":")
    tag = tag or "latest"
    roots = [os.environ.get("OLLAMA_MODELS", ""), os.path.expanduser("~/.ollama/models"),
             "/usr/share/ollama/.ollama/models", "/var/lib/ollama/.ollama/models"]
    ns = name if "/" in name else f"library/{name}"
    for root in filter(None, roots):
        man = os.path.join(root, "manifests", "registry.ollama.ai", ns, tag)
        if os.path.isfile(man):
            with open(man) as f:
                layers = json.load(f)["layers"]
            for layer in layers:
                if layer["mediaType"].endswith("image.model"):
                    blob = os.path.join(root, "blobs", layer["digest"].replace(":", "-"))
                    if os.path.isfile(blob):
                        return blob
    raise FileNotFoundError(f"Ollama model '{model}' not found under {roots}. "
                            "Run `ollama list` to see exact names.")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def grapheme_boundaries(w):
    b, pos = {0}, 0
    for g in regex.findall(r"\X", w):
        pos += len(g)
        b.add(pos)
    return b


def splits_inside_akshara(w, spans):
    """True if any token boundary falls inside a grapheme cluster (akshara).
    Byte-level splits inside a single code point are caught as negative or
    overlapping spans; other boundaries are checked against grapheme boundaries."""
    if spans is None:
        return None
    gb = grapheme_boundaries(w)
    prev_end = None
    starts = []
    for a, b in spans:
        if a < 0 or b < 0:
            return True
        if b <= a:  # empty span: e.g. the leading-space token, ignore
            continue
        if prev_end is not None and a < prev_end:  # overlaps previous token => split inside a character
            return True
        starts.append(a)
        prev_end = b
    for st in starts[1:]:
        if st not in gb:
            return True
    return False


def evaluate(tok, ta_sents, en_sents, wfr_words):
    if hasattr(tok, "count_batch"):
        n_words = sum(len(words_of(s, tamil_only=False)) for s in ta_sents)
        n_chars = sum(len(s.replace(" ", "")) for s in ta_sents)
        n_graph = sum(len(regex.findall(r"\X", s.replace(" ", ""))) for s in ta_sents)
        n_tok = tok.count_batch(ta_sents, "Tamil")
        en_tok = tok.count_batch(en_sents, "English")
        en_words = sum(len(words_of(s, tamil_only=False)) for s in en_sents)
        nan = float("nan")
        return {"fertility": n_tok / n_words, "CPT": n_chars / n_tok, "GPT": n_graph / n_tok,
                "WFR_%": nan, "akshara_split_%": nan, "en_fertility": en_tok / en_words, "tokens_total": n_tok}
    n_tok = n_words = n_chars = n_graph = 0
    for s in ta_sents:
        ids = tok.encode_text(s)
        n_tok += len(ids)
        ws = words_of(s, tamil_only=False)
        n_words += len(ws)
        n_chars += len(s.replace(" ", ""))
        n_graph += len(regex.findall(r"\X", s.replace(" ", "")))
    en_tok = en_words = 0
    for s in en_sents:
        en_tok += len(tok.encode_text(s))
        en_words += len(words_of(s, tamil_only=False))

    split_words = 0
    aks_split, aks_checked = 0, 0
    for w in wfr_words:
        toks = tok.word_tokens(w)
        if len(toks) > 1:
            split_words += 1
        r = splits_inside_akshara(w, tok.word_boundaries(w))
        if r is not None:
            aks_checked += 1
            aks_split += int(r)

    # Round-trip check: does decode(encode(s)) give back the same Tamil text?
    # Catches tokenizers that silently delete characters (e.g. accent stripping) or map words to <unk>.
    rt_ok = rt_n = 0
    if hasattr(tok, "decode"):
        for s in ta_sents[:2000]:
            try:
                back = tok.decode(tok.encode_text(s))
            except Exception:  # noqa: BLE001
                continue
            norm = lambda x: unicodedata.normalize("NFC", re.sub(r"\s+", "", x))
            rt_n += 1
            rt_ok += int(norm(back) == norm(s))
    return {
        "roundtrip_%": (100 * rt_ok / rt_n) if rt_n else float("nan"),
        "fertility": n_tok / max(n_words, 1),
        "CPT": n_chars / max(n_tok, 1),
        "GPT": n_graph / max(n_tok, 1),
        "WFR_%": 100 * split_words / max(len(wfr_words), 1),
        "akshara_split_%": (100 * aks_split / aks_checked) if aks_checked else float("nan"),
        "en_fertility": (en_tok / en_words) if en_words else float("nan"),
        "tokens_total": n_tok,
    }


# ---------------------------------------------------------------------------
# Baselines trained on the Tamil training split
# ---------------------------------------------------------------------------
def train_spm(train_sents, outdir, vocab, model_type):
    import sentencepiece as spm
    path = os.path.join(outdir, "train_tamil.txt")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(train_sents))
    prefix = os.path.join(outdir, f"spm_{model_type}_{vocab // 1000}k")
    spm.SentencePieceTrainer.train(
        input=path, model_prefix=prefix, vocab_size=vocab, model_type=model_type,
        character_coverage=1.0, byte_fallback=True, input_sentence_size=2_000_000,
        shuffle_input_sentence=True, minloglevel=2, hard_vocab_limit=False,
    )
    return prefix + ".model"


def train_morfessor(train_sents, max_types=100_000):
    import morfessor
    counts = Counter(w for s in train_sents for w in words_of(s))
    data = [(c, w) for w, c in counts.most_common(max_types)]
    model = morfessor.BaselineModel()
    model.load_data(data, count_modifier=lambda x: 1 + int(__import__("math").log(x)))
    model.train_batch()
    return model


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tamil_file", help="Plain-text Tamil corpus (else Tamil Wikipedia is streamed)")
    ap.add_argument("--english_file", help="Plain-text English reference (else English Wikipedia)")
    ap.add_argument("--n_test", type=int, default=10_000, help="held-out Tamil test sentences")
    ap.add_argument("--n_train", type=int, default=200_000, help="Tamil sentences for trained baselines")
    ap.add_argument("--n_english", type=int, default=5_000)
    ap.add_argument("--wiki_docs", type=int, default=40_000, help="Tamil Wikipedia docs to stream")
    ap.add_argument("--source", choices=["hf", "wikiapi"], default="hf",
                    help="hf = Hugging Face Wikipedia dump (needs pyarrow); "
                         "wikiapi = Wikipedia API fallback (use on Windows if pyarrow is blocked)")
    ap.add_argument("--api_articles", type=int, default=12000, help="articles to fetch with --source wikiapi")
    ap.add_argument("--contact", default="", help="your email, sent in the User-Agent as Wikipedia's API policy asks")
    ap.add_argument("--api_delay", type=float, default=1.0, help="seconds between Wikipedia API requests")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--skip_baselines", action="store_true")
    ap.add_argument("--local", nargs="*", default=[], metavar="NAME=PATH",
                    help="extra tokenizers from disk: a Hugging Face model folder or a .gguf file, "
                         "e.g. --local \"Llama-3.2-3B (local)=/path/to/models/Llama-3.2-3B\"")
    ap.add_argument("--ollama", nargs="*", default=[], metavar="MODEL",
                    help="Ollama model names, e.g. --ollama llama3.2:3b llama3.1:8b")
    ap.add_argument("--gemini", nargs="*", default=[], metavar="MODEL",
                    help="count with the free Gemini countTokens API (needs GEMINI_API_KEY), e.g. --gemini gemini-2.5-flash")
    ap.add_argument("--skip_gated", action="store_true",
                    help="skip gated Hugging Face downloads (Llama, Gemma, Mistral, Sarvam)")
    ap.add_argument("--only", nargs="*", help="evaluate only tokenizers whose name contains one of these")
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # ---- data ----
    print("[data] loading Tamil text ...", flush=True)
    if args.tamil_file:
        src = load_lines_from_file(args.tamil_file)
    elif args.source == "wikiapi":
        src = load_wikipedia_api("ta", args.api_articles, args.seed, args.out, args.contact, args.api_delay)
    else:
        src = load_wikipedia("ta", args.wiki_docs, args.seed)
    ta = list(clean_tamil(src))
    random.shuffle(ta)
    need = args.n_test + 1000
    if len(ta) < need:
        sys.exit(f"Only {len(ta)} clean Tamil sentences found; need at least {need}. "
                 f"Increase --wiki_docs or supply a larger --tamil_file.")
    test = ta[: args.n_test]
    train = ta[args.n_test: args.n_test + args.n_train]
    print(f"[data] Tamil: {len(test)} test / {len(train)} train sentences", flush=True)

    print("[data] loading English reference ...", flush=True)
    if args.english_file:
        en_src = load_lines_from_file(args.english_file)
    elif args.source == "wikiapi":
        en_src = load_wikipedia_api("en", 1500, args.seed, args.out, args.contact, args.api_delay)
    else:
        en_src = load_wikipedia("en", 3000, args.seed)
    en = list(clean_english(en_src))
    random.shuffle(en)
    en = en[: args.n_english]
    print(f"[data] English: {len(en)} sentences", flush=True)

    # word list for WFR / akshara-split: all Tamil word tokens in the test set (with repeats)
    wfr_words = [w for s in test for w in words_of(s)]
    with open(os.path.join(args.out, "test_tamil.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(test))

    # ---- tokenizers ----
    gated = ("meta-llama/", "meta-models/", "google/gemma", "mistralai/", "sarvamai/", "CohereLabs/")
    toks = []
    for name, kind, ident in DEFAULT_TOKENIZERS:
        if args.only and not any(o.lower() in name.lower() for o in args.only):
            continue
        if args.skip_gated and ident.startswith(gated):
            continue
        toks.append((name, kind, ident))
    for spec in args.local:
        name, _, path = spec.partition("=")
        if not path:
            sys.exit(f"--local expects NAME=PATH, got: {spec}")
        toks.append((name.strip(), "hf", os.path.expanduser(path.strip())))
    for m in args.ollama:
        try:
            toks.append((f"{m} (Ollama)", "hf", resolve_ollama(m)))
        except FileNotFoundError as e:
            print(f"[skip] {m}: {e}", flush=True)

    results, failures = [], []

    def run(name, family, factory):
        try:
            t = time.time()
            tok = factory()
            r = evaluate(tok, test, en, wfr_words)
            r.update(tokenizer=name, family=family, vocab_size=getattr(tok, "vocab_size", None))
            rt = r.get("roundtrip_%")
            if rt == rt and rt is not None and rt < 95:
                reason = f"only {rt:.1f}% of sentences decode back to the original text (tokenizer alters Tamil)"
            elif r.get("vocab_size") is not None and r["vocab_size"] < 1000 and family != "Trained baseline":
                reason = f"vocabulary of only {r['vocab_size']} (tokenizer did not load correctly)"
            else:
                reason = None
            r["valid"] = reason is None
            if reason:
                print(f"[INVALID] {name}: {reason} -- kept in results.csv but excluded from table and figure",
                      flush=True)
            target = re.search(r"(\d+)k$", name)
            if target and r["vocab_size"] and r["vocab_size"] < 0.8 * int(target.group(1)) * 1000:
                print(f"[warn] {name}: only {r['vocab_size']} pieces learned (corpus too small?)", flush=True)
            results.append(r)
            print(f"[{'ok' if r['valid'] else 'bad'}]   {name:38s} fertility={r['fertility']:.2f}  WFR={r['WFR_%']:.1f}%  "
                  f"akshara_split={r['akshara_split_%']:.1f}%  ({time.time() - t:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            failures.append({"tokenizer": name, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"[skip] {name}: {type(e).__name__}: {str(e)[:160]}", flush=True)

    for name, kind, ident in toks:
        fam = "OpenAI" if kind == "tiktoken" else "Hugging Face"
        run(name, fam, (lambda i=ident: HFTok(i)) if kind == "hf" else (lambda i=ident: TiktokenTok(i)))

    for m in args.gemini:
        run(f"Gemini {m} (API count)", "API count", lambda m=m: APICountTok("gemini", m))

    if not args.skip_baselines and not args.only:
        bdir = os.path.join(args.out, "baselines")
        os.makedirs(bdir, exist_ok=True)
        for vocab in (16_000, 32_000):
            for mt in ("bpe", "unigram"):
                run(f"Tamil-only SPM-{mt.upper()} {vocab // 1000}k", "Trained baseline",
                    lambda v=vocab, m=mt: SPMTok(train_spm(train, bdir, v, m)))
        run("Morfessor (morphological)", "Trained baseline",
            lambda: MorfessorTok(train_morfessor(train)))

    # ---- outputs ----
    import pandas as pd
    df = pd.DataFrame(results)
    if df.empty:
        sys.exit("No tokenizer could be evaluated; see failures above.")
    cols = ["tokenizer", "family", "valid", "roundtrip_%", "vocab_size", "fertility", "CPT", "GPT", "WFR_%",
            "akshara_split_%", "en_fertility", "tokens_total"]
    for c in cols:
        if c not in df.columns:
            df[c] = float("nan")
    df = df[cols]
    prev_csv = os.path.join(args.out, "results.csv")
    if os.path.exists(prev_csv):  # keep rows from earlier runs; newer rows replace same-name ones
        prev = pd.read_csv(prev_csv)
        prev = prev[[c for c in cols if c in prev.columns]]
        prev = prev[~prev["tokenizer"].isin(df["tokenizer"])]
        if len(prev):
            print(f"[merge] keeping {len(prev)} row(s) from the previous run in {prev_csv}", flush=True)
            df = pd.concat([prev, df], ignore_index=True)
    df = df.sort_values("fertility")
    df["ta_en_ratio"] = df["fertility"] / df["en_fertility"]
    # Tamil-only baselines were never trained on English, so their English fertility
    # (and the Ta/En ratio) is not meaningful.
    df.loc[df["family"] == "Trained baseline", ["en_fertility", "ta_en_ratio"]] = float("nan")
    df.to_csv(os.path.join(args.out, "results.csv"), index=False)

    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False, floatfmt=".2f"))

    rep = df[df["valid"] != False]  # noqa: E712  (rows flagged invalid are kept in the CSV only)
    with open(os.path.join(args.out, "table_fertility.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n\\small\n")
        f.write(f"\\caption{{Tokenizer efficiency on {len(test):,} held-out Tamil sentences "
                f"({len(wfr_words):,} Tamil words). Fertility = tokens per word (lower is better); "
                "CPT = characters per token; WFR = share of words split into more than one token; "
                "Akshara split = share of words with a token boundary inside a grapheme cluster; "
                "Ta/En = Tamil fertility divided by English fertility for the same tokenizer.}\n")
        f.write("\\label{tab:fertility_measured}\n\\begin{tabular}{lrrrrr}\n\\toprule\n")
        f.write("Tokenizer & Fertility & CPT & WFR (\\%) & Akshara split (\\%) & Ta/En \\\\\n\\midrule\n")
        for _, r in rep.iterrows():
            name = r["tokenizer"].replace("_", "\\_").replace("&", "\\&")
            aks = "--" if pd.isna(r["akshara_split_%"]) else f"{r['akshara_split_%']:.1f}"
            ratio = "--" if pd.isna(r["ta_en_ratio"]) else f"{r['ta_en_ratio']:.2f}"
            f.write(f"{name} & {r['fertility']:.2f} & {r['CPT']:.2f} & {r['WFR_%']:.1f} & {aks} & {ratio} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"Hugging Face": "#3b6ea8", "OpenAI": "#8a8a8a", "API count": "#c0782f",
                  "Trained baseline": "#2e8b57"}
        d = rep.sort_values("fertility", ascending=True)
        fig, ax = plt.subplots(figsize=(8, 0.38 * len(d) + 1.2))
        ax.barh(d["tokenizer"], d["fertility"], color=[colors.get(x, "#555") for x in d["family"]])
        for y, v in enumerate(d["fertility"]):
            ax.text(v + 0.05, y, f"{v:.2f}", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Tamil fertility (tokens per word, lower is better)")
        ax.spines[["top", "right"]].set_visible(False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
        ax.legend(handles, colors.keys(), frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fertility.png"), dpi=200)
        fig.savefig(os.path.join(args.out, "fertility.pdf"))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] plot failed: {e}")

    meta = {
        "n_test_sentences": len(test), "n_test_tamil_words": len(wfr_words),
        "n_train_sentences": len(train), "n_english_sentences": len(en),
        "tamil_source": args.tamil_file or ("ta.wikipedia.org API, random article intros, fetched "
                                            + time.strftime("%Y-%m-%d") if args.source == "wikiapi"
                                            else "wikimedia/wikipedia 20231101.ta"),
        "english_source": args.english_file or ("en.wikipedia.org API, random article intros"
                                                if args.source == "wikiapi" else "wikimedia/wikipedia 20231101.en"),
        "seed": args.seed, "failures": failures, "runtime_s": round(time.time() - t0),
        "python": sys.version.split()[0],
    }
    try:
        import transformers, sentencepiece  # noqa: E401
        meta.update(transformers=transformers.__version__, sentencepiece=sentencepiece.__version__)
    except Exception:  # noqa: BLE001
        pass
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSaved to {args.out}/  (results.csv, results.md, table_fertility.tex, fertility.png, run_info.json)")
    if failures:
        print(f"{len(failures)} tokenizer(s) skipped -- see run_info.json")


if __name__ == "__main__":
    main()
