#!/usr/bin/env python3
"""
High-throughput single-GPU and multi-GPU DDP pre-training engine for FineWeb-Edu.
Features:
- Deterministic memmap data loader (no cross-rank overlap, identical across runs for fixed seed)
- torch.compile + BF16 mixed precision + Flash SDPA
- Cosine / WSD LR schedules, Muon+AdamW or AdamW
- Real-time MFU, throughput, peak VRAM, validation loss + BPB, and optional attention logit diagnostics
- Milestone checkpoints for downstream emergence evaluation (HellaSwag, ARC-Easy)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import LanguageModel, ModelConfig, PRESETS
from optimizers import build_optimizer

# RTX 4090 BF16 peak TFLOPS (FP32 accumulate = 165.2; FP16 accumulate = 330.3).
# Standard PyTorch BF16 matmul on Ada uses FP32 accumulation -> 165.2 TFLOPS dense peak.
GPU_PEAK_BF16_TFLOPS = {
    "RTX 4090": 165.2,
    "RTX PRO 6000": 251.9,
    "H100": 989.0,
    "A100": 312.0,
}


def detect_peak_tflops(device: torch.device) -> float:
    name = torch.cuda.get_device_name(device)
    for key, val in GPU_PEAK_BF16_TFLOPS.items():
        if key in name:
            return val
    return 165.2


class DeterministicTokenStream:
    """Zero-copy uint16 memmap stream with deterministic shuffling, optional max-unique cap, and optional mixture."""

    def __init__(
        self,
        bin_path: Path,
        seq_len: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
        max_unique_tokens: Optional[int] = None,
    ):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        usable_len = len(self.data)
        if max_unique_tokens is not None and max_unique_tokens > 0:
            usable_len = min(usable_len, max_unique_tokens)
        self.seq_len = seq_len
        self.n_chunks = (usable_len - 1) // seq_len
        assert self.n_chunks > world_size * 4, f"Dataset too small: {self.n_chunks} chunks"
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(self.n_chunks)
        self.rank = rank
        self.world_size = world_size
        self.cursor = rank

    def next_batch_np(self, batch_size: int):
        idx = []
        for _ in range(batch_size):
            if self.cursor >= self.n_chunks:
                self.cursor = self.cursor % self.n_chunks
            idx.append(int(self.order[self.cursor]))
            self.cursor += self.world_size
        x_np = np.stack([self.data[i * self.seq_len : (i + 1) * self.seq_len] for i in idx]).astype(np.int64)
        y_np = np.stack([self.data[i * self.seq_len + 1 : (i + 1) * self.seq_len + 1] for i in idx]).astype(np.int64)
        return x_np, y_np

    def next_batch(self, batch_size: int, device: torch.device):
        x_np, y_np = self.next_batch_np(batch_size)
        x = torch.from_numpy(x_np).pin_memory().to(device, non_blocking=True)
        y = torch.from_numpy(y_np).pin_memory().to(device, non_blocking=True)
        return x, y


class MixedTokenStream:
    """Deterministic mixture of primary stream (1 - mix_ratio) and secondary stream (mix_ratio)."""

    def __init__(self, primary: DeterministicTokenStream, secondary: DeterministicTokenStream, mix_ratio: float, seed: int):
        self.primary = primary
        self.secondary = secondary
        self.mix_ratio = float(mix_ratio)
        self.rng = np.random.default_rng(seed + 99991)

    def next_batch(self, batch_size: int, device: torch.device):
        use_sec = self.rng.random(batch_size) < self.mix_ratio
        n_sec = int(use_sec.sum())
        n_pri = batch_size - n_sec
        xs, ys = [], []
        if n_pri > 0:
            xp, yp = self.primary.next_batch_np(n_pri)
            xs.append(xp)
            ys.append(yp)
        if n_sec > 0:
            xb, yb = self.secondary.next_batch_np(n_sec)
            xs.append(xb)
            ys.append(yb)
        x_np = np.concatenate(xs, axis=0)
        y_np = np.concatenate(ys, axis=0)
        x = torch.from_numpy(x_np).pin_memory().to(device, non_blocking=True)
        y = torch.from_numpy(y_np).pin_memory().to(device, non_blocking=True)
        return x, y


@torch.no_grad()
def evaluate_val(
    model: torch.nn.Module,
    val_data: np.memmap,
    seq_len: int,
    batch_size: int,
    val_batches: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> float:
    model.eval()
    total_loss = torch.zeros(1, device=device, dtype=torch.float64)
    count = 0
    for b_idx in range(rank, val_batches, world_size):
        start_chunk = b_idx * batch_size
        xs, ys = [], []
        for j in range(batch_size):
            pos = (start_chunk + j) * seq_len
            if pos + seq_len + 1 > len(val_data):
                break
            xs.append(val_data[pos : pos + seq_len])
            ys.append(val_data[pos + 1 : pos + seq_len + 1])
        if not xs:
            break
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total_loss += loss.double()
        count += 1
    count_t = torch.tensor([count], device=device, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(count_t, op=dist.ReduceOp.SUM)
    model.train()
    return float((total_loss / count_t.clamp_min(1.0)).item())


def get_lr_scale(step: int, max_steps: int, warmup_steps: int, min_ratio: float = 0.1, schedule: str = "cosine") -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    if schedule == "cosine":
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    elif schedule == "wsd":
        # Warmup-Stable-Decay (last 20% linear cooldown to 0.05)
        if progress < 0.8:
            return 1.0
        decay_p = (progress - 0.8) / 0.2
        return 1.0 - (1.0 - min_ratio) * decay_p
    return 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--preset", type=str, default="mini", choices=list(PRESETS.keys()))
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--no-norm", action="store_true")
    parser.add_argument("--norm-placement", type=str, default="pre", choices=["pre", "post"])
    parser.add_argument("--no-rope", action="store_true")
    parser.add_argument("--no-mlp", action="store_true")
    parser.add_argument("--no-attn", action="store_true")
    parser.add_argument("--single-head", action="store_true")
    parser.add_argument("--mlp-act", type=str, default="swiglu", choices=["swiglu", "relu"])
    parser.add_argument("--doc-mask", action="store_true", help="Enable Llama-3 intra-document causal masking")
    parser.add_argument("--train-bin", type=str, default="", help="Optional override path for primary train.bin")
    parser.add_argument("--mix-train-bin", type=str, default="", help="Optional secondary .bin file for data mixture experiments")
    parser.add_argument("--mix-ratio", type=float, default=0.0, help="Fraction of batches sampled from --mix-train-bin")
    parser.add_argument("--max-unique-tokens", type=int, default=0, help="If >0, cap unique training tokens (e.g. 20M for 10-epoch repetition)")
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--optimizer", type=str, default="muon", choices=["muon", "adamw"])
    parser.add_argument("--lr", type=float, default=1.5e-3, help="AdamW LR (or AdamW head/emb LR in Muon hybrid)")
    parser.add_argument("--muon-lr", type=float, default=0.02, help="Muon LR for 2D hidden weights")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["cosine", "wsd"])
    parser.add_argument("--total-tokens", type=int, required=True, help="Total training tokens budget")
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=64, help="Fixed validation batches (total seqs = val_batches * micro_bs)")
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--save-milestones", type=str, default="", help="Comma-separated fractional milestones e.g. 0.1,0.25,0.5,0.75")
    parser.add_argument("--log-attn-diag", action="store_true", help="Log per-layer max attention logit & entropy at eval intervals")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Setup DDP if launched with torchrun
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        device = torch.device("cuda:0")

    is_master = rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    with open(data_dir / "data_audit.json") as f:
        data_audit = json.load(f)
    val_bytes_per_tok = float(data_audit["val_bytes_per_token"])

    run_dir = Path(args.out_dir) / args.run_name
    if is_master:
        run_dir.mkdir(parents=True, exist_ok=True)

    # Build model config
    base_cfg = PRESETS[args.preset]
    cfg = ModelConfig(
        arch=base_cfg.arch,
        vocab_size=base_cfg.vocab_size,
        context_length=args.context_length,
        n_layers=base_cfg.n_layers,
        d_model=base_cfg.d_model,
        n_heads=(1 if args.single_head else base_cfg.n_heads),
        n_kv_heads=(1 if args.single_head else base_cfg.n_kv_heads),
        d_ff=base_cfg.d_ff,
        qk_norm=(False if (args.no_qk_norm or args.no_norm) else base_cfg.qk_norm),
        tie_weights=base_cfg.tie_weights,
        disable_residual=args.no_residual,
        disable_norm=args.no_norm,
        norm_placement=args.norm_placement,
        disable_rope=args.no_rope,
        disable_mlp=args.no_mlp,
        disable_attn=args.no_attn,
        mlp_act=args.mlp_act,
        doc_mask=args.doc_mask,
    )

    raw_model = LanguageModel(cfg).to(device)
    counts = raw_model.param_counts()
    flops_info = raw_model.flops_per_token(args.context_length)
    peak_tflops_per_gpu = detect_peak_tflops(device)

    tokens_per_step = args.micro_batch_size * args.grad_accum_steps * args.context_length * world_size
    max_steps = max(1, round(args.total_tokens / tokens_per_step))
    actual_total_tokens = max_steps * tokens_per_step
    warmup_steps = max(10, int(max_steps * args.warmup_ratio))

    # Parse checkpoint milestones
    milestone_steps = set()
    if args.save_milestones.strip():
        for frac in args.save_milestones.split(","):
            frac_f = float(frac.strip())
            if 0.0 < frac_f < 1.0:
                milestone_steps.add(max(1, int(round(max_steps * frac_f))))

    # Build optimizer on raw_model before compile/DDP
    opt = build_optimizer(
        raw_model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
    )

    model: torch.nn.Module = raw_model
    if not args.no_compile:
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[local_rank])

    primary_bin = Path(args.train_bin) if args.train_bin else (data_dir / "train.bin")
    max_uniq = args.max_unique_tokens if args.max_unique_tokens > 0 else None
    primary_stream = DeterministicTokenStream(
        primary_bin, seq_len=args.context_length, seed=args.seed, rank=rank, world_size=world_size, max_unique_tokens=max_uniq
    )
    if args.mix_train_bin and args.mix_ratio > 0.0:
        sec_stream = DeterministicTokenStream(
            Path(args.mix_train_bin), seq_len=args.context_length, seed=args.seed + 17, rank=rank, world_size=world_size
        )
        train_stream = MixedTokenStream(primary_stream, sec_stream, mix_ratio=args.mix_ratio, seed=args.seed + rank)
    else:
        train_stream = primary_stream
    val_memmap = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    # Fixed small probe batch for attention diagnostics
    probe_x = torch.from_numpy(
        np.stack([val_memmap[i * args.context_length : (i + 1) * args.context_length] for i in range(2)]).astype(np.int64)
    ).to(device)

    # Align val_batches so every run evaluates the exact same ~524k tokens regardless of micro_batch_size
    val_total_seqs = 512
    eval_batches = max(1, val_total_seqs // args.micro_batch_size)

    meta = {
        "run_name": args.run_name,
        "preset": args.preset,
        "model_config": cfg.to_dict(),
        "param_counts": counts,
        "flops_per_token": flops_info,
        "optimizer": args.optimizer,
        "optimizer_params": opt.param_summary,
        "lr": args.lr,
        "muon_lr": args.muon_lr if args.optimizer == "muon" else None,
        "weight_decay": args.weight_decay,
        "schedule": args.schedule,
        "world_size": world_size,
        "gpu_name": torch.cuda.get_device_name(device),
        "peak_bf16_tflops_per_gpu": peak_tflops_per_gpu,
        "micro_batch_size": args.micro_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "tokens_per_step": tokens_per_step,
        "max_steps": max_steps,
        "actual_total_tokens": actual_total_tokens,
        "tokens_per_param_total": round(actual_total_tokens / counts["total"], 3),
        "tokens_per_param_non_emb": round(actual_total_tokens / counts["non_emb"], 3),
        "total_flops_6nd": actual_total_tokens * flops_info["linear_6nd_per_tok"],
        "total_flops_exact": actual_total_tokens * flops_info["total_per_tok"],
        "warmup_steps": warmup_steps,
        "seed": args.seed,
        "val_bytes_per_token": val_bytes_per_tok,
        "train_bin": str(primary_bin),
        "mix_train_bin": args.mix_train_bin or None,
        "mix_ratio": args.mix_ratio,
        "max_unique_tokens": max_uniq,
    }
    if is_master:
        with open(run_dir / "config.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(
            f"[{args.run_name}] preset={args.preset} ({cfg.arch}, qk_norm={cfg.qk_norm}) | "
            f"params={counts['total']/1e6:.2f}M (non_emb={counts['non_emb']/1e6:.2f}M) | "
            f"opt={args.optimizer} lr={args.lr} muon_lr={args.muon_lr} | "
            f"world={world_size}x | tok/step={tokens_per_step:,} | steps={max_steps:,} | "
            f"tokens={actual_total_tokens/1e6:.1f}M ({actual_total_tokens/counts['total']:.1f}N)",
            flush=True,
        )

    metrics_file = open(run_dir / "metrics.jsonl", "w") if is_master else None
    best_val_loss = float("inf")
    max_grad_norm_seen = 0.0
    nan_detected = False

    def save_ckpt(tag: str, step: int, tokens_seen: int, val_loss: float):
        if not is_master:
            return
        torch.cuda.synchronize(device)
        ckpt_path = run_dir / f"ckpt_{tag}.pt"
        tmp_path = run_dir / f"ckpt_{tag}.pt.tmp"
        # Move weights cleanly to CPU BF16 before serializing to prevent DDP/CUDA writer races
        cpu_state = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in raw_model.state_dict().items()}
        payload = {
            "model_state_dict": cpu_state,
            "model_config": cfg.to_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "val_loss": val_loss,
            "val_bpb": val_loss / (math.log(2.0) * val_bytes_per_tok),
            "run_name": args.run_name,
        }
        for attempt in range(3):
            try:
                torch.save(payload, tmp_path)
                tmp_path.replace(ckpt_path)
                return
            except Exception as e:
                print(f"[{args.run_name}] WARN save_ckpt({tag}) attempt {attempt+1} failed: {e}", flush=True)
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                time.sleep(1.0)

    # Step 0 evaluation
    val0 = evaluate_val(model, val_memmap, args.context_length, args.micro_batch_size, eval_batches, device, rank, world_size)
    bpb0 = val0 / (math.log(2.0) * val_bytes_per_tok)
    if is_master:
        rec0 = {
            "step": 0,
            "tokens_seen": 0,
            "flops_6nd": 0.0,
            "train_loss": val0,
            "val_loss": round(val0, 6),
            "val_bpb": round(bpb0, 6),
            "lr_scale": 0.0,
            "grad_norm": 0.0,
            "tok_per_sec": 0.0,
            "mfu_pct": 0.0,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
            "elapsed_s": 0.0,
        }
        if args.log_attn_diag:
            st_list, _ = raw_model.inspect_attention(probe_x, return_probs=False)
            rec0["attn_max_logit"] = round(max(s["max_logit"] for s in st_list), 4)
            rec0["attn_mean_entropy"] = round(sum(s["mean_entropy"] for s in st_list) / len(st_list), 4)
        metrics_file.write(json.dumps(rec0) + "\n")
        metrics_file.flush()
        print(f"[{args.run_name}] step 0 | val_loss={val0:.4f} | val_bpb={bpb0:.4f}", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()
    t_window = t_start
    window_tokens = 0
    window_loss = 0.0
    window_steps = 0

    model.train()
    for step in range(1, max_steps + 1):
        lr_scale = get_lr_scale(step - 1, max_steps, warmup_steps, min_ratio=0.1, schedule=args.schedule)
        opt.set_lr_scale(lr_scale)
        opt.zero_grad(set_to_none=True)

        step_loss = torch.zeros(1, device=device, dtype=torch.float32)
        for micro in range(args.grad_accum_steps):
            x, y = train_stream.next_batch(args.micro_batch_size, device)
            sync_ctx = model.no_sync() if (ddp and micro < args.grad_accum_steps - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    loss_scaled = loss / args.grad_accum_steps
                loss_scaled.backward()
            step_loss += loss.detach().float() / args.grad_accum_steps

        if ddp:
            dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
        if math.isnan(grad_norm) or math.isinf(grad_norm) or math.isnan(float(step_loss.item())):
            nan_detected = True
            if is_master:
                print(f"[{args.run_name}] WARNING: NaN/Inf at step {step} (loss={step_loss.item()}, gnorm={grad_norm})", flush=True)
            break
        max_grad_norm_seen = max(max_grad_norm_seen, grad_norm)
        opt.step()

        # Skip compile warmup on step 1-2 from steady-state speed measurement
        if step == 3:
            torch.cuda.synchronize(device)
            t_window = time.time()
            window_tokens = 0
            window_loss = 0.0
            window_steps = 0
        else:
            window_tokens += tokens_per_step
            window_loss += float(step_loss.item())
            window_steps += 1

        tokens_seen = step * tokens_per_step
        is_eval = (step % args.eval_interval == 0) or (step == max_steps) or (step in milestone_steps)
        is_log = (step % args.log_interval == 0) or is_eval

        if is_log:
            torch.cuda.synchronize(device)
            now = time.time()
            dt = max(now - t_window, 1e-6)
            tps = window_tokens / dt if window_steps > 0 else 0.0
            avg_tr_loss = window_loss / max(window_steps, 1) if window_steps > 0 else float(step_loss.item())
            achieved_tflops = (tps * flops_info["total_per_tok"]) / 1e12
            mfu = 100.0 * achieved_tflops / (peak_tflops_per_gpu * world_size)
            vram_gb = torch.cuda.max_memory_allocated(device) / 1e9

            val_loss = None
            val_bpb = None
            if is_eval:
                val_loss = evaluate_val(
                    model, val_memmap, args.context_length, args.micro_batch_size, eval_batches, device, rank, world_size
                )
                val_bpb = val_loss / (math.log(2.0) * val_bytes_per_tok)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                if step in milestone_steps:
                    save_ckpt(f"step{step}", step, tokens_seen, val_loss)

            if is_master:
                rec = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "flops_6nd": tokens_seen * flops_info["linear_6nd_per_tok"],
                    "flops_exact": tokens_seen * flops_info["total_per_tok"],
                    "train_loss": round(avg_tr_loss, 6),
                    "val_loss": round(val_loss, 6) if val_loss is not None else None,
                    "val_bpb": round(val_bpb, 6) if val_bpb is not None else None,
                    "lr_scale": round(lr_scale, 6),
                    "grad_norm": round(grad_norm, 4),
                    "tok_per_sec": round(tps, 1),
                    "achieved_tflops": round(achieved_tflops, 2),
                    "mfu_pct": round(mfu, 2),
                    "peak_vram_gb": round(vram_gb, 3),
                    "elapsed_s": round(now - t_start, 2),
                }
                if args.log_attn_diag and is_eval:
                    st_list, _ = raw_model.inspect_attention(probe_x, return_probs=False)
                    rec["attn_max_logit"] = round(max(s["max_logit"] for s in st_list), 4)
                    rec["attn_mean_entropy"] = round(sum(s["mean_entropy"] for s in st_list) / len(st_list), 4)
                metrics_file.write(json.dumps(rec) + "\n")
                metrics_file.flush()

                if is_eval or step % (args.log_interval * 4) == 0:
                    v_str = f" | val={val_loss:.4f} (bpb={val_bpb:.4f})" if val_loss is not None else ""
                    a_str = f" | max_logit={rec['attn_max_logit']:.1f}" if "attn_max_logit" in rec else ""
                    print(
                        f"[{args.run_name}] step {step:5d}/{max_steps} ({tokens_seen/1e6:6.1f}M tok) | "
                        f"tr={avg_tr_loss:.4f}{v_str} | gnorm={grad_norm:.2f} | "
                        f"{tps/1e3:.1f}k tok/s ({achieved_tflops:.0f} TF, MFU {mfu:.1f}%) | "
                        f"vram={vram_gb:.2f}G{a_str}",
                        flush=True,
                    )

            t_window = time.time()
            window_tokens = 0
            window_loss = 0.0
            window_steps = 0

    # Final checkpoint & summary
    total_elapsed = time.time() - t_start
    if not nan_detected:
        final_val = evaluate_val(
            model, val_memmap, args.context_length, args.micro_batch_size, eval_batches, device, rank, world_size
        )
        save_ckpt("final", max_steps, actual_total_tokens, final_val)
    else:
        final_val = float("nan")

    if is_master:
        metrics_file.close()
        summary = {
            **meta,
            "final_val_loss": None if math.isnan(final_val) else round(final_val, 6),
            "final_val_bpb": None if math.isnan(final_val) else round(final_val / (math.log(2.0) * val_bytes_per_tok), 6),
            "best_val_loss": None if math.isinf(best_val_loss) else round(best_val_loss, 6),
            "best_val_bpb": None if math.isinf(best_val_loss) else round(best_val_loss / (math.log(2.0) * val_bytes_per_tok), 6),
            "max_grad_norm": round(max_grad_norm_seen, 4),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
            "total_elapsed_s": round(total_elapsed, 2),
            "avg_tok_per_sec": round(actual_total_tokens / max(total_elapsed, 1e-6), 1),
            "nan_detected": nan_detected,
        }
        with open(run_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[{args.run_name}] FINISHED in {total_elapsed/60:.1f} min | "
            f"best_val={summary['best_val_loss']} (bpb={summary['best_val_bpb']}) | "
            f"avg_tps={summary['avg_tok_per_sec']/1e3:.1f}k tok/s | peak_vram={summary['peak_vram_gb']:.2f} GB",
            flush=True,
        )

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
