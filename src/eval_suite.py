#!/usr/bin/env python3
"""
Comprehensive Evaluation & Internal Interpretability Probe Suite:
1. High-precision FineWeb-Edu Validation Loss & BPB (2.09M tokens)
2. HellaSwag zero-shot 4-way completion accuracy (acc & acc_norm, exact llm.c / GPT-2 protocol)
3. ARC-Easy zero-shot science QA accuracy (acc_norm)
4. Real-world knowledge & reasoning generation probes across scales
5. Muon vs AdamW update singular-value spectrum probe (real gradient SVD!)
6. Attention head specialization heatmap extraction from the flagship model
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch
import torch.nn.functional as F

from model import LanguageModel, ModelConfig
from optimizers import _newton_schulz_5


KNOWLEDGE_PROMPTS = [
    ("Physics / Gravity", "In classical physics, Isaac Newton formulated the law of universal gravitation, which states that"),
    ("Biology / Photosynthesis", "Photosynthesis is the biological process by which green plants convert sunlight into chemical energy. Specifically,"),
    ("Computer Science / Sorting", "In computer science, the merge sort algorithm uses a divide-and-conquer strategy to sort an array. First,"),
    ("History / Industrial Rev", "The Industrial Revolution began in Great Britain in the late eighteenth century and fundamentally transformed society because"),
    ("Python Code / Fibonacci", "def fibonacci(n: int) -> list:\n    \"\"\"Return the first n Fibonacci numbers as a list.\"\"\"\n"),
]


def load_model_from_ckpt(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = LanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def eval_val_high_precision(
    model: LanguageModel, val_bin: Path, val_bytes_per_tok: float, device: torch.device, num_seqs: int = 2048, batch_size: int = 16
) -> Dict[str, float]:
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    T = model.cfg.context_length
    losses = []
    for start in range(0, num_seqs, batch_size):
        xs, ys = [], []
        for j in range(start, min(start + batch_size, num_seqs)):
            pos = j * T
            if pos + T + 1 > len(val_data):
                break
            xs.append(val_data[pos : pos + T])
            ys.append(val_data[pos + 1 : pos + T + 1])
        if not xs:
            break
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    mean_loss = float(np.mean(losses))
    return {
        "val_loss_2m": round(mean_loss, 6),
        "val_ppl_2m": round(math.exp(mean_loss), 3),
        "val_bpb_2m": round(mean_loss / (math.log(2.0) * val_bytes_per_tok), 6),
        "num_eval_tokens": len(losses) * batch_size * T,
    }


@torch.no_grad()
def eval_hellaswag(
    model: LanguageModel, parquet_path: Path, device: torch.device, max_examples: Optional[int] = None
) -> Dict[str, float]:
    """Exact standard HellaSwag zero-shot evaluation (acc and length-normalized acc_norm)."""
    enc = tiktoken.get_encoding("gpt2")
    tbl = pq.read_table(parquet_path, columns=["ctx", "endings", "label"])
    ctxs = tbl["ctx"].to_pylist()
    endings_list = tbl["endings"].to_pylist()
    labels = tbl["label"].to_pylist()

    n_total = len(ctxs) if max_examples is None else min(len(ctxs), max_examples)
    num_correct = 0
    num_correct_norm = 0
    T_max = model.cfg.context_length
    q_batch = 16  # 16 questions * 4 choices = 64 sequences per GPU forward

    for start in range(0, n_total, q_batch):
        end_i = min(start + q_batch, n_total)
        tok_rows = []
        mask_rows = []
        batch_labels = []
        for i in range(start, end_i):
            ctx_toks = enc.encode_ordinary(ctxs[i])
            batch_labels.append(int(labels[i]))
            for end in endings_list[i]:
                end_toks = enc.encode_ordinary(" " + end)
                row = (ctx_toks + end_toks)[-T_max:]
                ctx_len = max(0, len(row) - len(end_toks))
                m = [0] * ctx_len + [1] * (len(row) - ctx_len)
                tok_rows.append(row)
                mask_rows.append(m)

        bsz = len(tok_rows)
        max_len = max(len(r) for r in tok_rows)
        tokens = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
        for r_idx, (r, m) in enumerate(zip(tok_rows, mask_rows)):
            tokens[r_idx, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[r_idx, : len(m)] = torch.tensor(m, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(tokens)
        shift_logits = logits[:, :-1, :].float().contiguous()
        shift_tokens = tokens[:, 1:].contiguous()
        shift_mask = mask[:, 1:].contiguous()

        flat_losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)), shift_tokens.view(-1), reduction="none"
        ).view(bsz, -1)
        masked_losses = flat_losses * shift_mask
        sum_loss = masked_losses.sum(dim=1).view(-1, 4)
        avg_loss = (masked_losses.sum(dim=1) / shift_mask.sum(dim=1).clamp_min(1.0)).view(-1, 4)

        preds_sum = sum_loss.argmin(dim=1).tolist()
        preds_norm = avg_loss.argmin(dim=1).tolist()
        for p_s, p_n, lbl in zip(preds_sum, preds_norm, batch_labels):
            if p_s == lbl:
                num_correct += 1
            if p_n == lbl:
                num_correct_norm += 1

    return {
        "n_examples": n_total,
        "acc": round(100.0 * num_correct / max(n_total, 1), 2),
        "acc_norm": round(100.0 * num_correct_norm / max(n_total, 1), 2),
    }


@torch.no_grad()
def eval_arc(
    model: LanguageModel, parquet_path: Path, device: torch.device, max_examples: Optional[int] = None
) -> Dict[str, float]:
    """Zero-shot ARC-Easy / ARC-Challenge multiple-choice evaluation (acc_norm)."""
    enc = tiktoken.get_encoding("gpt2")
    tbl = pq.read_table(parquet_path, columns=["question", "choices", "answerKey"])
    questions = tbl["question"].to_pylist()
    choices_list = tbl["choices"].to_pylist()
    answer_keys = tbl["answerKey"].to_pylist()

    n_total = len(questions) if max_examples is None else min(len(questions), max_examples)
    num_correct_norm = 0
    evaluated = 0
    T_max = model.cfg.context_length

    for i in range(n_total):
        q = f"Question: {questions[i]}\nAnswer:"
        ch = choices_list[i]
        texts = ch["text"]
        labels = ch["label"]
        ans_key = answer_keys[i]
        if ans_key not in labels:
            continue
        target_idx = labels.index(ans_key)
        ctx_toks = enc.encode_ordinary(q)

        tok_rows, mask_rows = [], []
        for t in texts:
            end_toks = enc.encode_ordinary(" " + t)
            row = (ctx_toks + end_toks)[-T_max:]
            ctx_len = max(0, len(row) - len(end_toks))
            mask = [0] * ctx_len + [1] * (len(row) - ctx_len)
            tok_rows.append(row)
            mask_rows.append(mask)

        n_c = len(tok_rows)
        max_len = max(len(r) for r in tok_rows)
        tokens = torch.zeros((n_c, max_len), dtype=torch.long, device=device)
        mask = torch.zeros((n_c, max_len), dtype=torch.float32, device=device)
        for r_idx, (r, m) in enumerate(zip(tok_rows, mask_rows)):
            tokens[r_idx, : len(r)] = torch.tensor(r, dtype=torch.long)
            mask[r_idx, : len(m)] = torch.tensor(m, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(tokens)
        shift_logits = logits[:, :-1, :].float().contiguous()
        shift_tokens = tokens[:, 1:].contiguous()
        shift_mask = mask[:, 1:].contiguous()
        flat_losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)), shift_tokens.view(-1), reduction="none"
        ).view(n_c, -1)
        avg_loss = (flat_losses * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp_min(1.0)
        if int(avg_loss.argmin().item()) == target_idx:
            num_correct_norm += 1
        evaluated += 1

    return {
        "n_examples": evaluated,
        "acc_norm": round(100.0 * num_correct_norm / max(evaluated, 1), 2),
    }


@torch.no_grad()
def run_generation_probes(model: LanguageModel, device: torch.device) -> List[Dict[str, str]]:
    enc = tiktoken.get_encoding("gpt2")
    results = []
    for title, prompt in KNOWLEDGE_PROMPTS:
        torch.manual_seed(1234)
        ids = enc.encode_ordinary(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=96, temperature=0.65, top_p=0.9, eos_token_id=50256)
        gen_ids = [t for t in out[0].tolist() if t < 50257]
        full_text = enc.decode(gen_ids)
        completion = full_text[len(prompt) :]
        results.append({"topic": title, "prompt": prompt, "completion": completion.strip()})
    return results


def probe_muon_vs_adam_svd(ckpt_path: Path, val_bin: Path, device: torch.device) -> Dict:
    """Compute exact SVD singular value spectra of real gradients vs AdamW vs Muon updates."""
    model, _ = load_model_from_ckpt(ckpt_path, device)
    model.train()
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    T = min(512, model.cfg.context_length)
    # Run 8 mini-batches to accumulate realistic Adam second moments & momentum
    xs = [torch.from_numpy(np.stack([val_data[(b * 4 + j) * T : (b * 4 + j + 1) * T] for j in range(4)]).astype(np.int64)).to(device) for b in range(8)]
    ys = [torch.from_numpy(np.stack([val_data[(b * 4 + j) * T + 1 : (b * 4 + j + 1) * T + 1] for j in range(4)]).astype(np.int64)).to(device) for b in range(8)]

    target_layer = model.blocks[len(model.blocks) // 2].mlp.w_up.weight
    m = torch.zeros_like(target_layer, dtype=torch.float32)
    v = torch.zeros_like(target_layer, dtype=torch.float32)
    muon_buf = torch.zeros_like(target_layer, dtype=torch.float32)

    for step, (x, y) in enumerate(zip(xs, ys), start=1):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        g = target_layer.grad.detach().float()
        m = 0.9 * m + 0.1 * g
        v = 0.95 * v + 0.05 * (g * g)
        muon_buf = 0.95 * muon_buf + g

    m_hat = m / (1.0 - 0.9 ** 8)
    v_hat = v / (1.0 - 0.95 ** 8)
    adam_upd = m_hat / (v_hat.sqrt() + 1e-8)
    muon_upd = _newton_schulz_5(g + 0.95 * muon_buf, steps=5).float()

    def norm_sv(mat: torch.Tensor) -> List[float]:
        s = torch.linalg.svdvals(mat.float()).cpu().numpy()
        s = s / max(float(s[0]), 1e-12)
        return [round(float(x), 5) for x in s[:128]]

    def effective_rank(mat: torch.Tensor) -> float:
        s = torch.linalg.svdvals(mat.float()).cpu().numpy()
        p = (s ** 2) / np.sum(s ** 2)
        p = p[p > 1e-12]
        return round(float(np.exp(-np.sum(p * np.log(p)))), 2)

    return {
        "layer": f"blocks.{len(model.blocks)//2}.mlp.w_up",
        "shape": list(target_layer.shape),
        "raw_grad_sv": norm_sv(g),
        "adamw_upd_sv": norm_sv(adam_upd),
        "muon_upd_sv": norm_sv(muon_upd),
        "effective_rank": {
            "raw_grad": effective_rank(g),
            "adamw_update": effective_rank(adam_upd),
            "muon_update": effective_rank(muon_upd),
        },
    }


@torch.no_grad()
def probe_attention_maps(ckpt_path: Path, device: torch.device) -> Dict:
    """Extract real attention patterns from a trained model on a crisp scientific sentence."""
    model, _ = load_model_from_ckpt(ckpt_path, device)
    enc = tiktoken.get_encoding("gpt2")
    sentence = (
        "Newton discovered that gravity attracts every mass toward every other mass. "
        "Because gravity weakens with distance squared, planets orbit the Sun in ellipses."
    )
    ids = enc.encode_ordinary(sentence)
    tokens_str = [enc.decode([i]) for i in ids]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    layer_stats, attn_maps = model.inspect_attention(x, return_probs=True)

    # Pick 4 informative heads across early/mid/late layers
    n_L = len(attn_maps)
    picks = [
        ("Layer 0 · Head 0 (Local/Syntax)", 0, 0),
        ("Layer 2 · Head 3 (Previous-Token / Bigram)", min(2, n_L - 1), min(3, attn_maps[0].shape[1] - 1)),
        ("Mid Layer · Head 1 (Semantic / Repetition)", n_L // 2, 1),
        ("Top Layer · Head 0 (Global Aggregation)", n_L - 1, 0),
    ]
    extracted = []
    for label, l_idx, h_idx in picks:
        mat = attn_maps[l_idx][0, h_idx].numpy()
        extracted.append({
            "label": label,
            "layer": l_idx,
            "head": h_idx,
            "weights": np.round(mat, 4).tolist(),
        })
    return {
        "sentence": sentence,
        "tokens": tokens_str,
        "layer_stats": layer_stats,
        "selected_heads": extracted,
    }


@torch.no_grad()
def eval_per_position_loss(
    model: LanguageModel, val_bin: Path, device: torch.device, num_seqs: int = 256, batch_size: int = 8
) -> List[float]:
    """Compute average cross-entropy loss at each token position t in [0, T-1]."""
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    T = model.cfg.context_length
    pos_sum = torch.zeros(T, device=device, dtype=torch.float64)
    total_n = 0
    for start in range(0, num_seqs, batch_size):
        xs, ys = [], []
        for j in range(start, min(start + batch_size, num_seqs)):
            pos = j * T
            if pos + T + 1 > len(val_data):
                break
            xs.append(val_data[pos : pos + T])
            ys.append(val_data[pos + 1 : pos + T + 1])
        if not xs:
            break
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        losses = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")  # (B, T)
        pos_sum += losses.double().sum(dim=0)
        total_n += x.shape[0]
    mean_per_pos = (pos_sum / max(total_n, 1)).cpu().numpy()
    return [round(float(v), 5) for v in mean_per_pos]


@torch.no_grad()
def eval_length_ood_2048(
    ckpt_path: Path, val_bin: Path, device: torch.device, rope_theta_override: Optional[float] = None, num_seqs: int = 128
) -> List[float]:
    """Evaluate per-position loss up to T_test=2048 (2x T_train=1024) for Length-OOD generalization."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["model_config"])
    if cfg_dict.get("arch") == "gpt2":
        # Learned positional embeddings cannot extrapolate beyond training context_length!
        return []
    cfg_dict["context_length"] = 2048
    if rope_theta_override is not None:
        cfg_dict["rope_theta"] = rope_theta_override
    cfg = ModelConfig(**cfg_dict)
    model = LanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    res = eval_per_position_loss(model, val_bin, device, num_seqs=num_seqs, batch_size=4)
    del model
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def probe_doc_boundary_leakage(ckpt_path: Path, device: torch.device) -> Dict:
    """Test whether Article 2 actually peeks at Article 1 across <|endoftext|>."""
    model, _ = load_model_from_ckpt(ckpt_path, device)
    enc = tiktoken.get_encoding("gpt2")
    eot = 50256
    doc_a = (
        "Quantum electrodynamics describes how light and matter interact via photon exchange. "
        "Richard Feynman introduced diagrams to calculate scattering amplitudes in perturbation theory."
    )
    doc_b = (
        "To bake a traditional French baguette, mix flour, water, salt, and yeast thoroughly. "
        "Allow the dough to ferment slowly until it doubles in volume."
    )
    ids_a = enc.encode_ordinary(doc_a)
    ids_b = enc.encode_ordinary(doc_b)
    packed = ids_a + [eot] + ids_b
    b_start = len(ids_a) + 1

    # 1. Compare loss on Doc B alone vs Doc B packed after unrelated Doc A + <|endoftext|>
    x_alone = torch.tensor([ids_b[:-1]], dtype=torch.long, device=device)
    y_alone = torch.tensor([ids_b[1:]], dtype=torch.long, device=device)
    x_pack = torch.tensor([packed[:-1]], dtype=torch.long, device=device)
    y_pack = torch.tensor([packed[1:]], dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_alone, _ = model(x_alone)
        logits_pack, _ = model(x_pack)
    loss_alone = float(F.cross_entropy(logits_alone.float().view(-1, logits_alone.size(-1)), y_alone.view(-1)).item())
    loss_pack_b = float(
        F.cross_entropy(
            logits_pack[:, b_start:, :].float().contiguous().view(-1, logits_pack.size(-1)),
            y_pack[:, b_start:].contiguous().view(-1),
        ).item()
    )
    kl_shift = float(
        F.kl_div(
            F.log_softmax(logits_pack[:, b_start:, :].float(), dim=-1),
            F.softmax(logits_alone.float(), dim=-1),
            reduction="batchmean",
        ).item()
    )

    # 2. Measure actual attention weight from Doc B queries leaking into Doc A (before <|endoftext|>)
    # and attention weight dumped onto <|endoftext|> itself (attention sink / reset!)
    leak_frac = 0.0
    eos_sink_frac = 0.0
    if not model.cfg.doc_mask:
        _, attn_maps = model.inspect_attention(x_pack, return_probs=True)
        # attn_maps[l]: (1, H, T, T)
        leaks, sinks = [], []
        for am in attn_maps:
            m = am[0, :, b_start:, :]  # queries in Doc B
            leaks.append(float(m[:, :, : len(ids_a)].sum(dim=-1).mean().item()))
            sinks.append(float(m[:, :, len(ids_a)].mean().item()))
        leak_frac = round(100.0 * float(np.mean(leaks)), 2)
        eos_sink_frac = round(100.0 * float(np.mean(sinks)), 2)

    is_doc_mask = bool(model.cfg.doc_mask)
    del model
    torch.cuda.empty_cache()
    return {
        "doc_mask_enabled": is_doc_mask,
        "doc_b_loss_alone": round(loss_alone, 5),
        "doc_b_loss_after_doc_a": round(loss_pack_b, 5),
        "delta_loss": round(loss_pack_b - loss_alone, 5),
        "output_kl_shift": round(kl_shift, 6),
        "doc_b_attn_leaking_to_doc_a_pct": leak_frac,
        "doc_b_attn_on_eos_sink_pct": eos_sink_frac,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--mix-dir", type=str, default="")
    parser.add_argument("--bench-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--flagship-run", type=str, default="scale_127m_flagship")
    parser.add_argument("--hellaswag-full", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    runs_dir = Path(args.runs_dir)
    data_dir = Path(args.data_dir)
    mix_dir = Path(args.mix_dir) if args.mix_dir else None
    bench_dir = Path(args.bench_dir)
    with open(data_dir / "data_audit.json") as f:
        val_bpt = float(json.load(f)["val_bytes_per_token"])

    mix_audit = {}
    if mix_dir and (mix_dir / "mix_corpora_audit.json").exists():
        mix_audit = json.load(open(mix_dir / "mix_corpora_audit.json"))

    hs_path = bench_dir / "hellaswag_val.parquet"
    arc_e_path = bench_dir / "arc_easy_test.parquet"

    eval_results: Dict = {"models": {}, "flagship_trajectory": [], "probes": {}, "per_position_loss": {}}

    # Evaluate every completed run's ckpt_final.pt
    for run_path in sorted(runs_dir.iterdir()):
        ckpt_final = run_path / "ckpt_final.pt"
        if not ckpt_final.exists():
            continue
        run_name = run_path.name
        t0 = time.time()
        print(f"=== Evaluating {run_name} ===", flush=True)
        model, ckpt = load_model_from_ckpt(ckpt_final, device)
        val_res = eval_val_high_precision(model, data_dir / "val.bin", val_bpt, device, num_seqs=1024, batch_size=8)

        # Cross-domain eval (Python code & TinyStories) for data-mixture runs, baseline, and flagship
        cross_domain = {}
        if mix_dir and (run_name.startswith("mix_") or run_name in ("dissect_00_baseline", args.flagship_run)):
            if (mix_dir / "val_code.bin").exists():
                bpt_c = float(mix_audit.get("codeparrot_py", {}).get("val_bytes_per_token", 3.5))
                cross_domain["python_code"] = eval_val_high_precision(
                    model, mix_dir / "val_code.bin", bpt_c, device, num_seqs=512, batch_size=8
                )
            if (mix_dir / "val_stories.bin").exists():
                bpt_s = float(mix_audit.get("tinystories", {}).get("val_bytes_per_token", 4.4))
                cross_domain["tinystories"] = eval_val_high_precision(
                    model, mix_dir / "val_stories.bin", bpt_s, device, num_seqs=512, batch_size=8
                )

        # Per-position loss for surgical dissection runs
        if run_name.startswith("dissect_"):
            eval_results["per_position_loss"][run_name] = eval_per_position_loss(
                model, data_dir / "val.bin", device, num_seqs=256, batch_size=8
            )

        # Full HellaSwag (10,042) on flagship & scaling ladder; 2,500 on fast ablations/dissections
        hs_limit = None if (args.hellaswag_full or run_name.startswith("scale_")) else 2500
        hs_res = eval_hellaswag(model, hs_path, device, max_examples=hs_limit)
        arc_res = eval_arc(model, arc_e_path, device) if arc_e_path.exists() else {}
        gens = run_generation_probes(model, device)

        summary_path = run_path / "summary.json"
        summary = json.load(open(summary_path)) if summary_path.exists() else {}
        eval_results["models"][run_name] = {
            "summary": summary,
            "val_high_precision": val_res,
            "cross_domain": cross_domain,
            "hellaswag": hs_res,
            "arc_easy": arc_res,
            "generations": gens,
            "eval_seconds": round(time.time() - t0, 1),
        }
        cd_str = ""
        if "python_code" in cross_domain:
            cd_str = f" | CodeLoss={cross_domain['python_code']['val_loss_2m']:.3f} | StoryLoss={cross_domain.get('tinystories',{}).get('val_loss_2m',0):.3f}"
        print(
            f"  -> val_loss={val_res['val_loss_2m']:.4f} (bpb={val_res['val_bpb_2m']:.4f}){cd_str} | "
            f"HellaSwag={hs_res['acc_norm']:.2f}% (n={hs_res['n_examples']}) | "
            f"ARC-Easy={arc_res.get('acc_norm', 0):.2f}% | ({time.time()-t0:.1f}s)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Evaluate flagship intermediate checkpoints for HellaSwag emergence trajectory
    flagship_dir = runs_dir / args.flagship_run
    if flagship_dir.exists():
        ckpts = sorted(flagship_dir.glob("ckpt_step*.pt"), key=lambda p: int(p.stem.replace("ckpt_step", "")))
        if (flagship_dir / "ckpt_final.pt").exists():
            ckpts.append(flagship_dir / "ckpt_final.pt")
        print(f"=== Evaluating {args.flagship_run} emergence trajectory ({len(ckpts)} ckpts) ===", flush=True)
        for cp in ckpts:
            model, meta = load_model_from_ckpt(cp, device)
            hs_lim = None if cp.name == "ckpt_final.pt" else 2000
            hs = eval_hellaswag(model, hs_path, device, max_examples=hs_lim)
            arc = eval_arc(model, arc_e_path, device) if arc_e_path.exists() else {}
            eval_results["flagship_trajectory"].append({
                "ckpt": cp.name,
                "step": meta["step"],
                "tokens_seen": meta["tokens_seen"],
                "val_loss": round(float(meta["val_loss"]), 5),
                "val_bpb": round(float(meta["val_bpb"]), 5),
                "hellaswag_acc_norm": hs["acc_norm"],
                "hellaswag_n": hs["n_examples"],
                "arc_easy_acc_norm": arc.get("acc_norm"),
            })
            print(
                f"  -> {cp.name} ({meta['tokens_seen']/1e6:.0f}M tok): val={meta['val_loss']:.4f}, "
                f"HS={hs['acc_norm']:.2f}%, ARC-E={arc.get('acc_norm', 0):.2f}%",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()

        # Internal Probes on Flagship final ckpt
        final_cp = flagship_dir / "ckpt_final.pt"
        if final_cp.exists():
            print("=== Running SVD Muon-vs-AdamW Spectrum & Attention Head Probes ===", flush=True)
            eval_results["probes"]["muon_svd"] = probe_muon_vs_adam_svd(final_cp, data_dir / "val.bin", device)
            eval_results["probes"]["attention_maps"] = probe_attention_maps(final_cp, device)

    # Length-Extrapolation OOD (T_train=1024 -> T_test=2048): RoPE vanilla vs RoPE NTK-40k vs NoPE
    print("=== Running Length-Extrapolation OOD Probe (T=1024 -> T=2048) ===", flush=True)
    length_ood = {}
    for key, label, theta_ov in [
        (args.flagship_run, "127M Flagship · RoPE (默认 θ=10k)", None),
        (args.flagship_run, "127M Flagship · RoPE NTK缩放 (θ=40k，零重训)", 40000.0),
        ("dissect_00_baseline", "35M Baseline · RoPE (默认 θ=10k)", None),
        ("dissect_00_baseline", "35M Baseline · RoPE NTK缩放 (θ=40k)", 40000.0),
        ("dissect_04_no_rope", "35M NoPE (无位置编码)", None),
    ]:
        cp = runs_dir / key / "ckpt_final.pt"
        if cp.exists():
            out_key = f"{key}__theta{int(theta_ov)}" if theta_ov else key
            pos_2048 = eval_length_ood_2048(cp, data_dir / "val.bin", device, rope_theta_override=theta_ov, num_seqs=128)
            if pos_2048:
                id_mean = round(float(np.mean(pos_2048[:1024])), 4)
                ood_mean = round(float(np.mean(pos_2048[1024:])), 4)
                length_ood[out_key] = {
                    "label": label,
                    "id_loss_0_1023": id_mean,
                    "ood_loss_1024_2047": ood_mean,
                    "per_pos": pos_2048,
                }
                print(f"  -> [Length-OOD] {label}: ID(0..1023)={id_mean:.4f} | OOD(1024..2047)={ood_mean:.4f}", flush=True)
    eval_results["length_ood_2048"] = length_ood

    # Cross-document peeking probe (GPT-2 packing vs Llama-3 Document Mask)
    print("=== Running Cross-Document Boundary Peeking Probe ===", flush=True)
    doc_probe = {}
    for key in [args.flagship_run, "dissect_00_baseline", "dissect_09_doc_mask"]:
        cp = runs_dir / key / "ckpt_final.pt"
        if cp.exists():
            res = probe_doc_boundary_leakage(cp, device)
            doc_probe[key] = res
            print(f"  -> [DocLeak] {key}: {res}", flush=True)
    eval_results["probes"]["doc_boundary_leakage"] = doc_probe

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"Saved complete evaluation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
