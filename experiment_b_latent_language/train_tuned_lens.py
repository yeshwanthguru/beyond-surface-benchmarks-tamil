#!/usr/bin/env python3
"""
Train a tuned lens (Belrose et al., 2023) for one model, for Experiment B.

For every layer l a translator T_l (a d x d linear map plus bias, initialised to zero) is trained so that
    lens_l(h) = softmax(W_U * norm(h + T_l(h)))
matches the model's own final next-token distribution (KL divergence). The logit lens is the special case
T_l = 0. Training text is a 50/50 mix of Tamil and English sentences, so the lens is not biased towards
either language.

Usage (one model at a time; ~10-20 min for a 1B model on an 8 GB GPU):
  python train_tuned_lens.py --model google/gemma-3-1b-pt
      --tamil ../experiment_a_tokenization/results/baselines/train_tamil.txt
      --english ../experiment_a_tokenization/results/wiki_en_api.txt
  (one command; the arguments are on separate lines only for readability)
Output: tuned_lens/<model>/translators.pt and eval.csv (held-out KL per layer, logit vs tuned lens).
Then:  python latent_language.py --models google/gemma-3-1b-pt --tuned_lens tuned_lens --out results_tuned_lens
"""
import argparse
import csv
import json
import os
import random
import re
import time

import platform as _platform
_orig_libc_ver = _platform.libc_ver
def _safe_libc_ver(*a, **k):  # Microsoft Store Python: python.exe alias cannot be opened (Errno 22)
    try:
        return _orig_libc_ver(*a, **k)
    except OSError:
        return ("", "")
_platform.libc_ver = _safe_libc_ver
os.environ.setdefault("USE_HUB_KERNELS", "0")
import torch
import torch.nn.functional as F

from latent_language import find_final_norm


def read_lines(path, n, rng, min_chars=40):
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if len(l.strip()) >= min_chars]
    rng.shuffle(lines)
    return lines[:n]


def chunks(tok, texts, seq_len):
    """Concatenate tokenized texts and cut into fixed-length chunks."""
    ids = []
    for t in texts:
        ids.extend(tok(t + "\n", add_special_tokens=False)["input_ids"])
    return [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len, seq_len)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tamil", required=True, help="Tamil text, one sentence or paragraph per line")
    ap.add_argument("--english", required=True, help="English text, one sentence or paragraph per line")
    ap.add_argument("--out", default="tuned_lens")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--positions", type=int, default=96, help="positions per batch used in the loss")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_batches", type=int, default=20)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--gpu_gb", type=float, default=6.5)
    ap.add_argument("--cpu_gb", type=float, default=20)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {"dtype": torch.bfloat16 if device == "cuda" else torch.float32}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = "auto"
    elif args.offload and device == "cuda":
        kw["device_map"] = "auto"
        kw["max_memory"] = {0: f"{args.gpu_gb}GiB", "cpu": f"{args.cpu_gb}GiB"}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if "device_map" not in kw:
        model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = next(model.parameters()).device
    norm = find_final_norm(model)
    head = model.get_output_embeddings()
    cfg = model.config
    softcap = getattr(cfg, "final_logit_softcapping", None) or \
        getattr(getattr(cfg, "text_config", None), "final_logit_softcapping", None)
    logit_scale = getattr(cfg, "logit_scale", None) or getattr(getattr(cfg, "text_config", None), "logit_scale", None)

    def logits_of(h):
        z = head(h.to(head.weight.dtype)).float()
        if logit_scale:
            z = z * logit_scale
        if softcap:
            z = torch.tanh(z / softcap) * softcap
        return z

    # ---- data: 50/50 Tamil / English, held-out split for evaluation ----
    n_need = (args.steps + args.eval_batches) * args.batch * 4
    ta = chunks(tok, read_lines(args.tamil, n_need, rng), args.seq_len)
    en = chunks(tok, read_lines(args.english, n_need, rng), args.seq_len)
    k = min(len(ta), len(en))
    if k < (args.eval_batches + 10) * args.batch:
        raise SystemExit(f"not enough text: {len(ta)} Tamil and {len(en)} English chunks of {args.seq_len} tokens")
    data = [c for pair in zip(ta[:k], en[:k]) for c in pair]
    n_eval = args.eval_batches * args.batch
    eval_data, train_data = data[:n_eval], data[n_eval:]
    print(f"[data] {len(ta)} Tamil + {len(en)} English chunks; train {len(train_data)}, held out {len(eval_data)}", flush=True)

    with torch.no_grad():
        probe = model(input_ids=torch.tensor([data[0][:8]], device=dev), output_hidden_states=True)
    n_layers = len(probe.hidden_states) - 1          # hidden_states[L] is the (normalised) final layer
    d = probe.hidden_states[0].shape[-1]
    # translators for layers 0 .. L-1; the last layer needs none
    T = torch.nn.ModuleList([torch.nn.Linear(d, d) for _ in range(n_layers)]).to(dev).float()
    for t in T:
        torch.nn.init.zeros_(t.weight)
        torch.nn.init.zeros_(t.bias)
    opt = torch.optim.Adam(T.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.0, 1 - s / args.steps))
    print(f"[model] {args.model}: {n_layers} layers, d={d}, translators {sum(p.numel() for p in T.parameters())/1e6:.1f}M params", flush=True)

    def batch_states(batch):
        x = torch.tensor(batch, device=dev)
        with torch.no_grad():
            out = model(input_ids=x, output_hidden_states=True)
        hs = [h.detach() for h in out.hidden_states]
        target = F.log_softmax(logits_of(hs[-1]), -1)  # hidden_states[-1] is already normalised
        return hs, target

    def kl_per_layer(hs, target, pos, use_T):
        """KL(final || lens_l) at the sampled positions, for every layer l < L."""
        res = []
        tgt = target.reshape(-1, target.shape[-1])[pos]
        for l in range(n_layers):
            h = hs[l].reshape(-1, d)[pos].float()
            if use_T:
                h = h + T[l](h)
            lp = F.log_softmax(logits_of(norm(h.to(hs[l].dtype))), -1)
            res.append(F.kl_div(lp, tgt, log_target=True, reduction="batchmean"))
        return res

    def evaluate():
        tot_logit = torch.zeros(n_layers)
        tot_tuned = torch.zeros(n_layers)
        g = torch.Generator().manual_seed(0)
        for b in range(args.eval_batches):
            hs, target = batch_states(eval_data[b * args.batch:(b + 1) * args.batch])
            pos = torch.randperm(target.shape[0] * target.shape[1], generator=g)[:args.positions].to(dev)
            with torch.no_grad():
                tot_logit += torch.tensor([v.item() for v in kl_per_layer(hs, target, pos, False)])
                tot_tuned += torch.tensor([v.item() for v in kl_per_layer(hs, target, pos, True)])
        return tot_logit / args.eval_batches, tot_tuned / args.eval_batches

    t0 = time.time()
    for step in range(args.steps):
        batch = [train_data[rng.randrange(len(train_data))] for _ in range(args.batch)]
        hs, target = batch_states(batch)
        pos = torch.randperm(target.shape[0] * target.shape[1], device=dev)[:args.positions]
        opt.zero_grad()
        total = 0.0
        for l, loss in enumerate(kl_per_layer(hs, target, pos, True)):
            loss.backward()   # one layer at a time keeps memory small
            total += loss.item()
        opt.step()
        sched.step()
        if (step + 1) % 50 == 0 or step == 0:
            print(f"  step {step + 1}/{args.steps}  mean KL {total / n_layers:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    kl_logit, kl_tuned = evaluate()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    out_dir = os.path.join(args.out, safe)
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"model": args.model, "n_layers": n_layers, "d": d,
                "state_dict": {k: v.cpu() for k, v in T.state_dict().items()}}, os.path.join(out_dir, "translators.pt"))
    with open(os.path.join(out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "rel_depth", "kl_logit_lens", "kl_tuned_lens"])
        for l in range(n_layers):
            w.writerow([l, round(l / n_layers, 4), float(kl_logit[l]), float(kl_tuned[l])])
    with open(os.path.join(out_dir, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "steps": args.steps, "batch": args.batch, "seq_len": args.seq_len,
                   "positions": args.positions, "lr": args.lr, "tamil": os.path.basename(args.tamil),
                   "english": os.path.basename(args.english), "train_chunks": len(train_data),
                   "heldout_chunks": len(eval_data), "seconds": round(time.time() - t0),
                   "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__}, f, indent=2)
    print("\nHeld-out KL to the final layer (lower is better):")
    for l in range(0, n_layers, max(1, n_layers // 8)):
        print(f"  layer {l:3d}  logit lens {kl_logit[l]:7.3f}   tuned lens {kl_tuned[l]:7.3f}")
    print(f"  mean       logit lens {kl_logit.mean():7.3f}   tuned lens {kl_tuned.mean():7.3f}")
    print(f"\nSaved to {out_dir}/ (translators.pt, eval.csv, train_info.json)")


if __name__ == "__main__":
    main()
