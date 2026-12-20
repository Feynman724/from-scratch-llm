#!/usr/bin/env python3
"""
Controlled Generalization Laboratory:
  Part A — Memorization vs ID Generalization Phase Transition ("Grokking"):
    Modular addition (a + b) mod 97, 40% train / 60% held-out ID val.
    Compares Weight Decay = 1.0 (Grokking phase transition!) vs Weight Decay = 0.0 (pure memorization).
  Part B — ID Generalization vs Compositional Length-OOD:
    Multi-digit integer addition trained strictly on 1..4 digit operands,
    evaluated on unseen 1..4 digit (ID) and 5..6 digit (Compositional Length-OOD).
    Compares:
      1) Standard forward answer + RoPE  (e.g. 1234+5678=6912)
      2) Reversed answer + RoPE          (e.g. 1234+5678=2196, carry-aligned)
      3) Reversed answer + NoPE          (carry-aligned, no positional encoding)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import LanguageModel, ModelConfig


# =====================================================================
# Part A: Grokking (a + b) mod P
# =====================================================================
def run_grokking_experiment(device: torch.device, P: int = 97, train_frac: float = 0.4, max_steps: int = 6000) -> Dict:
    """
    Tokens: 0..P-1 are residues, P is '+', P+1 is '='.
    Sequence: [a, +, b, =] -> predict target (a + b) % P at the '=' position (index 3).
    """
    all_pairs = [(a, b) for a in range(P) for b in range(P)]
    rng = random.Random(42)
    rng.shuffle(all_pairs)
    n_train = int(len(all_pairs) * train_frac)
    tr_pairs = all_pairs[:n_train]
    va_pairs = all_pairs[n_train:]

    def make_tensors(pairs):
        xs = torch.tensor([[a, P, b, P + 1] for a, b in pairs], dtype=torch.long, device=device)
        ys = torch.tensor([(a + b) % P for a, b in pairs], dtype=torch.long, device=device)
        return xs, ys

    tr_x, tr_y = make_tensors(tr_pairs)
    va_x, va_y = make_tensors(va_pairs)

    results = {}
    for tag, wd in [("wd_1.0_grokking", 1.0), ("wd_0.0_memorize", 0.0)]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        cfg = ModelConfig(
            arch="modern",
            vocab_size=P + 2,
            context_length=8,
            n_layers=2,
            d_model=128,
            n_heads=4,
            n_kv_heads=4,
            d_ff=512,
            qk_norm=False,
            tie_weights=False,
        )
        model = LanguageModel(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=wd)

        hist = []
        t0 = time.time()
        for step in range(1, max_steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            logits, _ = model(tr_x)
            pred_logits = logits[:, -1, :P]
            loss = F.cross_entropy(pred_logits, tr_y)
            loss.backward()
            opt.step()

            if step == 1 or step % 50 == 0 or step == max_steps:
                model.eval()
                with torch.no_grad():
                    tr_acc = float((pred_logits.argmax(dim=-1) == tr_y).float().mean().item() * 100.0)
                    va_logits, _ = model(va_x)
                    va_pred = va_logits[:, -1, :P]
                    va_loss = float(F.cross_entropy(va_pred, va_y).item())
                    va_acc = float((va_pred.argmax(dim=-1) == va_y).float().mean().item() * 100.0)
                    w_norm = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in model.parameters()))
                hist.append({
                    "step": step,
                    "train_loss": round(float(loss.item()), 6),
                    "val_loss": round(va_loss, 6),
                    "train_acc": round(tr_acc, 2),
                    "val_acc": round(va_acc, 2),
                    "weight_l2_norm": round(w_norm, 3),
                })
                if step % 1000 == 0 or step == max_steps:
                    print(
                        f"  [grok/{tag}] step {step:5d} | tr_acc={tr_acc:6.2f}% | val_acc={va_acc:6.2f}% | "
                        f"val_loss={va_loss:.4f} | ||W||={w_norm:.2f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
        results[tag] = {
            "weight_decay": wd,
            "P": P,
            "n_train": n_train,
            "n_val": len(va_pairs),
            "history": hist,
            "final": hist[-1],
        }
    return results


# =====================================================================
# Part B: Compositional Length-OOD Multi-Digit Addition (1..4d -> 5..6d)
# =====================================================================
CHARS = "0123456789+=\n"
C2I = {c: i for i, c in enumerate(CHARS)}
I2C = {i: c for i, c in enumerate(CHARS)}
PAD_ID = len(CHARS)
VOCAB_ARITH = len(CHARS) + 1  # 14


def format_addition(a: int, b: int, reverse_ans: bool) -> Tuple[str, str]:
    prompt = f"{a}+{b}="
    ans = str(a + b)
    if reverse_ans:
        ans = ans[::-1]
    return prompt, ans + "\n"


def sample_ndigit(rng: random.Random, d: int) -> int:
    lo = 0 if d == 1 else 10 ** (d - 1)
    hi = 10 ** d - 1
    return rng.randint(lo, hi)


def build_addition_dataset(seed: int, n_per_digit: Dict[int, int], reverse_ans: bool, exclude_set=None):
    rng = random.Random(seed)
    pairs = []
    seen = set(exclude_set) if exclude_set else set()
    for d, count in n_per_digit.items():
        got = 0
        tries = 0
        while got < count and tries < count * 20:
            tries += 1
            # Sample max operand digits = d (at least one operand has d digits)
            if rng.random() < 0.7:
                a = sample_ndigit(rng, d)
                b = sample_ndigit(rng, d)
            else:
                d2 = rng.randint(1, d)
                a = sample_ndigit(rng, d)
                b = sample_ndigit(rng, d2)
                if rng.random() < 0.5:
                    a, b = b, a
            if (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append((a, b, d))
            got += 1
    rng.shuffle(pairs)
    return pairs, seen


def encode_arith_batch(pairs, reverse_ans: bool, device: torch.device):
    seqs = []
    prompt_lens = []
    for a, b, _ in pairs:
        p, ans = format_addition(a, b, reverse_ans)
        ids = [C2I[c] for c in (p + ans)]
        seqs.append(ids)
        prompt_lens.append(len(p))
    max_len = max(len(s) for s in seqs)
    x = torch.full((len(seqs), max_len - 1), PAD_ID, dtype=torch.long, device=device)
    y = torch.full((len(seqs), max_len - 1), -100, dtype=torch.long, device=device)
    for i, (s, pl) in enumerate(zip(seqs, prompt_lens)):
        L = len(s)
        x[i, : L - 1] = torch.tensor(s[:-1], dtype=torch.long)
        # Only supervise answer digits (including final '\n')
        for pos in range(pl - 1, L - 1):
            y[i, pos] = s[pos + 1]
    return x, y


@torch.no_grad()
def eval_addition_exact(model: LanguageModel, pairs, reverse_ans: bool, device: torch.device) -> float:
    model.eval()
    correct = 0
    # Group by prompt length so we can batch greedy decoding fast!
    by_len: Dict[int, List[Tuple[int, int, str, str]]] = {}
    for a, b, _ in pairs:
        p, ans = format_addition(a, b, reverse_ans)
        by_len.setdefault(len(p), []).append((a, b, p, ans[:-1]))

    for plen, group in by_len.items():
        bs = 128
        for s_i in range(0, len(group), bs):
            sub = group[s_i : s_i + bs]
            max_gen = max(len(x[3]) for x in sub) + 2
            ids = torch.tensor([[C2I[c] for c in x[2]] for x in sub], dtype=torch.long, device=device)
            for _ in range(max_gen):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(ids)
                nxt = logits[:, -1, : len(CHARS)].argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, nxt], dim=1)
            out_list = ids[:, plen:].tolist()
            for row, (_, _, _, gt) in zip(out_list, sub):
                pred_chars = []
                for tid in row:
                    ch = I2C[tid]
                    if ch == "\n":
                        break
                    pred_chars.append(ch)
                if "".join(pred_chars) == gt:
                    correct += 1
    return round(100.0 * correct / max(len(pairs), 1), 2)


def run_addition_ood_experiment(device: torch.device, max_steps: int = 3000) -> Dict:
    # Build strictly disjoint train (1..4 digits) and test (1..4 ID, 5..6 OOD) sets
    # Note: 1-digit has only 100 total pairs -> put 70 in train, 30 in test
    tr_counts = {1: 70, 2: 2000, 3: 15000, 4: 45000}
    te_counts = {1: 30, 2: 400, 3: 500, 4: 500, 5: 500, 6: 500}

    tr_pairs, seen = build_addition_dataset(42, tr_counts, reverse_ans=False)
    te_by_digit = {}
    for d, cnt in te_counts.items():
        ps, seen = build_addition_dataset(1000 + d, {d: cnt}, reverse_ans=False, exclude_set=seen)
        te_by_digit[d] = ps

    conditions = [
        ("std_forward_rope", False, False, "标准正序输出 + RoPE (123+456=579)"),
        ("rev_carry_rope", True, False, "进位对齐倒序 + RoPE (123+456=975)"),
        ("rev_carry_nope", True, True, "进位对齐倒序 + NoPE (无位置编码)"),
    ]

    results = {}
    for key, rev, no_rope, desc in conditions:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        cfg = ModelConfig(
            arch="modern",
            vocab_size=VOCAB_ARITH,
            context_length=48,
            n_layers=4,
            d_model=256,
            n_heads=4,
            n_kv_heads=4,
            d_ff=704,
            qk_norm=True,
            tie_weights=False,
            disable_rope=no_rope,
        )
        model = LanguageModel(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.05)

        rng = random.Random(42)
        t0 = time.time()
        bs = 256
        for step in range(1, max_steps + 1):
            # Cosine LR with 5% warmup
            if step < 150:
                lr = 1.5e-3 * step / 150
            else:
                p = (step - 150) / max(1, max_steps - 150)
                lr = 1.5e-3 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * p)))
            for g in opt.param_groups:
                g["lr"] = lr

            batch = [tr_pairs[rng.randrange(len(tr_pairs))] for _ in range(bs)]
            x, y = encode_arith_batch(batch, rev, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        acc_by_d = {}
        for d in sorted(te_by_digit.keys()):
            acc_by_d[str(d)] = eval_addition_exact(model, te_by_digit[d], rev, device)
        id_avg = round(float(np.mean([acc_by_d[str(d)] for d in [1, 2, 3, 4]])), 2)
        ood_avg = round(float(np.mean([acc_by_d[str(d)] for d in [5, 6]])), 2)
        print(
            f"  [arith/{key}] ID(1-4d)={id_avg:.1f}% { {k: acc_by_d[k] for k in ['1','2','3','4']} } | "
            f"OOD(5-6d)={ood_avg:.1f}% { {k: acc_by_d[k] for k in ['5','6']} } ({time.time()-t0:.1f}s)",
            flush=True,
        )
        results[key] = {
            "description": desc,
            "reverse_ans": rev,
            "disable_rope": no_rope,
            "acc_by_digit": acc_by_d,
            "id_avg_1to4": id_avg,
            "ood_avg_5to6": ood_avg,
            "elapsed_s": round(time.time() - t0, 1),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    print("=== Generalization Lab Part A: Grokking ((a+b) mod 97) ===", flush=True)
    grok = run_grokking_experiment(device)

    print("=== Generalization Lab Part B: Compositional Length-OOD Addition (1..4d -> 5..6d) ===", flush=True)
    arith = run_addition_ood_experiment(device)

    out = {"grokking": grok, "addition_length_ood": arith}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Generalization Lab results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
