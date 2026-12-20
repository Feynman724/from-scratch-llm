#!/usr/bin/env python3
"""Quick throughput and peak VRAM benchmark for all model presets on 1 GPU."""
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import LanguageModel, PRESETS
from optimizers import build_optimizer


def main():
    torch.set_float32_matmul_precision("high")
    configs = [
        ("nano", 8, 8, "muon"),
        ("micro", 6, 8, "muon"),
        ("mini", 8, 8, "muon"),
        ("mini_gpt2", 8, 8, "adamw"),
        ("small", 8, 8, "muon"),
    ]
    for name, bs, ga, opt_name in configs:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = PRESETS[name]
        m = LanguageModel(cfg).cuda()
        c = m.param_counts()
        fl = m.flops_per_token(1024)
        opt = build_optimizer(m, opt_name, lr=1.5e-3, muon_lr=0.02, weight_decay=0.1)
        cm = torch.compile(m)
        x = torch.randint(0, 50257, (bs, 1024), device="cuda")
        y = torch.randint(0, 50257, (bs, 1024), device="cuda")
        for _ in range(2):
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = cm(x, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.time()
        n_steps = 4
        for _ in range(n_steps):
            opt.zero_grad()
            for _ in range(ga):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = cm(x, y)
                (loss / ga).backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        tps = (n_steps * ga * bs * 1024) / dt
        tf = tps * fl["total_per_tok"] / 1e12
        vram = torch.cuda.max_memory_allocated() / 1e9
        tot_m = c["total"] / 1e6
        ne_m = c["non_emb"] / 1e6
        print(
            f"{name:10s} | total={tot_m:6.2f}M (ne={ne_m:5.2f}M) | bs={bs:2d}x{ga} | "
            f"{tps/1e3:6.1f}k tok/s | {tf:5.1f} TFLOPS ({100*tf/165.2:4.1f}% MFU) | vram={vram:5.2f} GB",
            flush=True,
        )
        del cm, m, opt


if __name__ == "__main__":
    main()
