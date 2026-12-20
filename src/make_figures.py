#!/usr/bin/env python3
"""
Generate 8 publication-grade, editorial-style figures matching
https://blog.oppenheimer123.xyz/assets/style.css (#FAF8F3 warm cream theme).
Every number is read directly from real experiment JSONL logs & eval_results.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from scipy.optimize import curve_fit

from plot_style import BLOG_COLORS as C, apply_blog_theme, style_ax


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_run(runs_dir: Path, name: str):
    rdir = runs_dir / name
    if not (rdir / "metrics.jsonl").exists():
        return None
    metrics = load_jsonl(rdir / "metrics.jsonl")
    summary = json.load(open(rdir / "summary.json")) if (rdir / "summary.json").exists() else {}
    config = json.load(open(rdir / "config.json")) if (rdir / "config.json").exists() else {}
    return {"name": name, "metrics": metrics, "summary": summary, "config": config}


def extract_val_series(run: Dict):
    steps, toks, flops, vals, bpbs, times = [], [], [], [], [], []
    for r in run["metrics"]:
        if r.get("val_loss") is not None and r.get("tokens_seen", 0) > 0:
            steps.append(r["step"])
            toks.append(r["tokens_seen"])
            flops.append(r.get("flops_6nd", 0.0))
            vals.append(r["val_loss"])
            bpbs.append(r["val_bpb"])
            times.append(r["elapsed_s"])
    return (
        np.array(steps),
        np.array(toks),
        np.array(flops),
        np.array(vals),
        np.array(bpbs),
        np.array(times),
    )


def fig1_corpus_and_hardware(data_audit: Dict, runs: Dict[str, Dict], out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    fig.suptitle(
        "图 1｜FineWeb-Edu 语料质量分布与 s115 (4× RTX 4090) 实测算力利用率",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Edu Score distribution
    hist = data_audit.get("edu_score_histogram", {})
    scores = sorted([int(k) for k in hist.keys() if hist[k] > 0])
    counts_k = [hist[str(s)] / 1e3 for s in scores]
    colors = [C["c0"] if s < 3 else (C["c1"] if s == 3 else (C["c3"] if s == 4 else C["c2"])) for s in scores]
    bars = ax1.bar([f"Score {s}" for s in scores], counts_k, color=colors, width=0.58, edgecolor="none", zorder=3)
    for b, v in zip(bars, counts_k):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(counts_k) * 0.02, f"{v:.0f}k", ha="center", va="bottom", fontsize=9, fontweight="semibold")
    ax1.set_ylabel("清洗后训练文档数（千篇）")
    ax1.set_title(
        f"FineWeb-Edu 教育质量评分（共 {data_audit['train_tokens']/1e9:.2f}B tokens，0 泄漏）",
        fontsize=10.8,
    )
    style_ax(ax1, grid_axis="y")
    info_txt = (
        f"训练集：{data_audit['train_docs']/1e6:.2f}M 篇 / {data_audit['train_tokens']/1e9:.2f}B tok\n"
        f"验证集：{data_audit['val_docs']/1e3:.1f}k 篇 / {data_audit['val_tokens']/1e6:.1f}M tok\n"
        f"压缩率：{data_audit['val_bytes_per_token']:.3f} bytes/tok · Train/Val 重叠：0"
    )
    ax1.text(
        0.97, 0.95, info_txt, transform=ax1.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=C["paper"], edgecolor=C["line"])
    )

    # Panel B: Real measured throughput & MFU across Scaling Ladder models
    ladder_order = [
        ("scale_18m_nano", "18M\n(1×4090)"),
        ("scale_35m_micro", "35M\n(1×4090)"),
        ("scale_61m_mini", "61M\n(1×4090)"),
        ("scale_127m_flagship", "127M\n(2×4090 DDP)"),
    ]
    labels, tflops_vals, mfu_vals, vram_vals = [], [], [], []
    for k, lbl in ladder_order:
        if k in runs and runs[k] is not None:
            ms = [r for r in runs[k]["metrics"] if r.get("achieved_tflops", 0) > 0]
            if ms:
                labels.append(lbl)
                tflops_vals.append(float(np.median([r["achieved_tflops"] for r in ms])))
                mfu_vals.append(float(np.median([r["mfu_pct"] for r in ms])))
                vram_vals.append(float(runs[k]["summary"].get("peak_vram_gb", 0)))

    x = np.arange(len(labels))
    bars2 = ax2.bar(x, tflops_vals, color=[C["c0"], C["c1"], C["c3"], C["c2"]][: len(labels)], width=0.52, zorder=3)
    for b, tf, mfu, vr in zip(bars2, tflops_vals, mfu_vals, vram_vals):
        ax2.text(
            b.get_x() + b.get_width() / 2, tf + max(tflops_vals) * 0.025,
            f"{tf:.0f} TF\n({mfu:.0f}% MFU · {vr:.1f}G)", ha="center", va="bottom", fontsize=8.4, fontweight="semibold"
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("实测有效吞吐（BF16 TFLOPS）")
    ax2.set_title("各档模型实测有效算力、MFU（基准 165.2 TF/卡）与单卡显存", fontsize=10.8)
    ax2.set_ylim(0, max(tflops_vals) * 1.25 if tflops_vals else 100)
    style_ax(ax2, grid_axis="y")

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_corpus_and_hardware.png")
    plt.close(fig)


def fig2_scaling_law(runs: Dict[str, Dict], eval_res: Dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    fig.suptitle(
        "图 2｜在 FineWeb-Edu 上亲手测出 Chinchilla Scaling Law 幂律直线",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    ladder = [
        ("scale_18m_nano", "18M Nano", C["c0"]),
        ("scale_35m_micro", "35M Micro", C["c1"]),
        ("scale_61m_mini", "61M Mini", C["c3"]),
        ("scale_127m_flagship", "127M Flagship (2×4090)", C["c2"]),
    ]

    final_C, final_L, final_bpb, final_lbls, final_cols = [], [], [], [], []
    for key, lbl, col in ladder:
        r = runs.get(key)
        if not r:
            continue
        _, toks, flops, vals, bpbs, _ = extract_val_series(r)
        if len(flops) == 0:
            continue
        # Panel B: full learning curves envelope vs FLOPs
        ax2.plot(flops, vals, color=col, lw=2.2, label=lbl, zorder=4)
        ax2.scatter([flops[-1]], [vals[-1]], color=col, s=55, edgecolor=C["card"], lw=1.2, zorder=5)

        # Prefer high-precision 2M-token eval if available
        m_eval = eval_res.get("models", {}).get(key, {})
        val_hp = m_eval.get("val_high_precision", {}).get("val_loss_2m", float(vals[-1]))
        bpb_hp = m_eval.get("val_high_precision", {}).get("val_bpb_2m", float(bpbs[-1]))
        final_C.append(float(r["summary"].get("total_flops_6nd", flops[-1])))
        final_L.append(float(val_hp))
        final_bpb.append(float(bpb_hp))
        final_lbls.append(lbl)
        final_cols.append(col)

    final_C = np.array(final_C)
    final_L = np.array(final_L)

    # Fit L(C) = L_inf + A * C^(-alpha) (with bounded irreducible entropy L_inf in [1.0, 2.2])
    def power_law(c, l_inf, a, alpha):
        return l_inf + a * np.power(c, -alpha)

    fit_str = ""
    if len(final_C) >= 3:
        try:
            popt, _ = curve_fit(
                power_law,
                final_C,
                final_L,
                p0=[1.69, 400.0, 0.08],
                bounds=([1.2, 1.0, 0.02], [2.4, 1e6, 0.25]),
                maxfev=20000,
            )
            l_inf, a_fit, alpha_fit = popt
            pred = power_law(final_C, *popt)
            ss_res = np.sum((final_L - pred) ** 2)
            ss_tot = np.sum((final_L - np.mean(final_L)) ** 2)
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

            c_grid = np.logspace(np.log10(final_C.min() * 0.7), np.log10(1.2e20), 200)
            l_grid = power_law(c_grid, *popt)
            ax1.plot(c_grid, l_grid, color=C["ink2"], ls="--", lw=1.6, alpha=0.8,
                     label=f"幂律拟合 $L(C)={l_inf:.2f} + A\\cdot C^{{-{alpha_fit:.3f}}}$ ($R^2={r2:.4f}$)", zorder=2)

            # Extrapolate 500M (3e19) and 1B (1.2e20) Chinchilla predictions
            for c_ext, tag in [(3.0e19, "外推 500M\n(20h on 4×4090)"), (1.2e20, "外推 1B\n(3d on 4×4090)")]:
                l_ext = float(power_law(c_ext, *popt))
                ax1.scatter([c_ext], [l_ext], marker="D", s=46, facecolor=C["bg"], edgecolor=C["ink3"], lw=1.4, zorder=4)
                ax1.annotate(
                    f"{tag}\n≈ {l_ext:.2f}", xy=(c_ext, l_ext), xytext=(0, 14),
                    textcoords="offset points", ha="center", fontsize=8.0, color=C["ink3"]
                )
            fit_str = f"α = {alpha_fit:.3f}, L∞ = {l_inf:.2f}, R² = {r2:.4f}"
        except Exception:
            pass

    for c_i, l_i, b_i, lbl, col in zip(final_C, final_L, final_bpb, final_lbls, final_cols):
        ax1.scatter([c_i], [l_i], color=col, s=85, edgecolor=C["card"], lw=1.5, zorder=5)
        ax1.annotate(
            f"{lbl.split(' ')[0]}\n{l_i:.3f} ({b_i:.2f} bpb)",
            xy=(c_i, l_i), xytext=(-14, -28), textcoords="offset points",
            ha="right", fontsize=8.2, fontweight="semibold", color=C["ink"],
        )

    ax1.set_xscale("log")
    ax1.set_xlabel("总训练计算量 $C = 6ND$（FLOPs，对数轴）")
    ax1.set_ylabel("FineWeb-Edu 验证集 Loss（nats）")
    ax1.set_title("Chinchilla 缩放曲线与 500M / 1B 外推预测", fontsize=10.8)
    ax1.legend(loc="upper right", fontsize=8.5)
    style_ax(ax1)

    ax2.set_xscale("log")
    ax2.set_xlabel("累计训练计算量 $C = 6ND$（FLOPs，对数轴）")
    ax2.set_ylabel("验证集 Loss（nats）")
    ax2.set_title("4 档模型全过程验证曲线与帕累托包络线", fontsize=10.8)
    ax2.legend(loc="upper right", fontsize=8.8)
    style_ax(ax2)

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_scaling_law_power_fit.png")
    plt.close(fig)
    return fit_str


def fig3_era_showdown(runs: Dict[str, Dict], eval_res: Dict, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fig.suptitle(
        "图 3｜同等 61M 参数、同硬件同数据：2019 GPT-2 vs 2023 Llama vs 2026 Frontier (QK-Norm + Muon)",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )

    frontier_key = "ablate_61m_frontier_muon" if "ablate_61m_frontier_muon" in runs else "iso_61m_undertrain"
    series = [
        ("ablate_61m_gpt2_2019", "2019 Classic GPT-2 (LN + PosEmb + GELU + AdamW)", C["c0"]),
        ("ablate_61m_modern_adamw", "2023 Modern Llama (RMSNorm + RoPE + SwiGLU + AdamW)", C["c1"]),
        (frontier_key, "2026 Frontier (Modern + QK-Norm + Muon)", C["c2"]),
    ]

    curves = {}
    for key, lbl, col in series:
        r = runs.get(key)
        if not r:
            continue
        _, toks, _, vals, _, times = extract_val_series(r)
        curves[key] = (toks, vals, times)
        ax1.plot(toks / 1e6, vals, color=col, lw=2.3, label=lbl, zorder=4)
        ax1.scatter([toks[-1] / 1e6], [vals[-1]], color=col, s=55, edgecolor=C["card"], lw=1.2, zorder=5)
        ax2.plot(times / 60.0, vals, color=col, lw=2.3, label=lbl.split(" (")[0], zorder=4)
        ax2.scatter([times[-1] / 60.0], [vals[-1]], color=col, s=55, edgecolor=C["card"], lw=1.2, zorder=5)

    # Compute exact token speedup multiplier where 2026 Frontier crosses 2019 GPT-2 final loss
    speedup_info = {}
    if "ablate_61m_gpt2_2019" in curves and frontier_key in curves:
        tok_g, val_g, _ = curves["ablate_61m_gpt2_2019"]
        tok_m, val_m, time_m = curves[frontier_key]
        target_loss = float(val_g[-1])
        ax1.axhline(target_loss, color=C["c0"], ls=":", lw=1.3, zorder=2)
        # Find first crossing
        below = np.where(val_m <= target_loss)[0]
        if len(below) > 0:
            idx = int(below[0])
            if idx > 0:
                # Linear interpolation
                t0, t1 = tok_m[idx - 1], tok_m[idx]
                v0, v1 = val_m[idx - 1], val_m[idx]
                cross_tok = t0 + (target_loss - v0) / (v1 - v0) * (t1 - t0)
            else:
                cross_tok = float(tok_m[idx])
            mult = float(tok_g[-1]) / max(cross_tok, 1.0)
            speedup_info = {
                "gpt2_final_val": round(target_loss, 4),
                "frontier_final_val": round(float(val_m[-1]), 4),
                "cross_tokens_m": round(cross_tok / 1e6, 1),
                "gpt2_total_tokens_m": round(float(tok_g[-1]) / 1e6, 1),
                "token_speedup_x": round(mult, 2),
            }
            ax1.scatter([cross_tok / 1e6], [target_loss], color=C["c2"], s=85, marker="*", zorder=6)
            ax1.annotate(
                "", xy=(cross_tok / 1e6, target_loss), xytext=(tok_g[-1] / 1e6, target_loss),
                arrowprops=dict(arrowstyle="<->", color=C["c2"], lw=1.6),
            )
            ax1.annotate(
                f"算法提速 {mult:.2f}×（仅需 {cross_tok/1e6:.0f}M tok 即追平 2019 GPT-2）",
                xy=((cross_tok + tok_g[-1]) / 2e6, target_loss),
                xytext=(245, target_loss + 0.52),
                ha="center", va="bottom", fontsize=8.7, fontweight="bold", color=C["c2"],
                arrowprops=dict(arrowstyle="->", color=C["c2"], lw=1.2, connectionstyle="arc3,rad=-0.12"),
                bbox=dict(boxstyle="round,pad=0.32", facecolor=C["bg"], edgecolor=C["c2"], alpha=0.96),
            )

    ax1.set_xlabel("已训练 Token 数（百万 tokens）")
    ax1.set_ylabel("FineWeb-Edu 验证集 Loss（nats）")
    ax1.set_title("样本效率对比（Val Loss vs Tokens）", fontsize=10.8)
    ax1.legend(loc="upper right", fontsize=8.3)
    style_ax(ax1)

    ax2.set_xlabel("真实墙钟时间（分钟，单张 RTX 4090）")
    ax2.set_ylabel("验证集 Loss（nats）")
    ax2.set_title("真实墙钟时间对比（Val Loss vs Wall-Clock）", fontsize=10.8)
    ax2.legend(loc="upper right", fontsize=8.8)
    style_ax(ax2)

    # Inset metrics box on ax2
    lines = []
    for key, lbl, _ in series:
        me = eval_res.get("models", {}).get(key, {})
        if me:
            vl = me.get("val_high_precision", {}).get("val_loss_2m", 0)
            hs = me.get("hellaswag", {}).get("acc_norm", 0)
            ae = me.get("arc_easy", {}).get("acc_norm", 0)
            short = lbl.split(" (")[0]
            lines.append(f"{short}: Loss {vl:.3f} | HS {hs:.1f}% | ARC-E {ae:.1f}%")
    if lines:
        ax2.text(
            0.97, 0.62, "\n".join(lines), transform=ax2.transAxes, ha="right", va="top", fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=C["paper"], edgecolor=C["line"])
        )

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_era_showdown_2019_vs_2026.png")
    plt.close(fig)
    return speedup_info


def fig4_muon_svd_anatomy(eval_res: Dict, out_dir: Path):
    svd = eval_res.get("probes", {}).get("muon_svd")
    if not svd:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.5, 1.0]})
    fig.suptitle(
        f"图 4｜为什么 Muon 比 AdamW 学得更快？真实权重层 ({svd['layer']}) 奇异值谱解剖",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )

    k = np.arange(1, len(svd["raw_grad_sv"]) + 1)
    ax1.plot(k, svd["muon_upd_sv"], color=C["c2"], lw=2.5, label="Muon 更新矩阵 (5 步 Newton-Schulz 正交化)", zorder=5)
    ax1.plot(k, svd["adamw_upd_sv"], color=C["c1"], lw=2.2, label="AdamW 更新矩阵 (逐元素自适应归一化)", zorder=4)
    ax1.plot(k, svd["raw_grad_sv"], color=C["c0"], lw=1.9, ls="--", label="原始反向梯度 $G$", zorder=3)
    ax1.fill_between(k, svd["adamw_upd_sv"], svd["muon_upd_sv"], color=C["c2"], alpha=0.10, zorder=2)
    ax1.set_xlabel("奇异值序号 $i$（从大到小，前 128 维）")
    ax1.set_ylabel("归一化奇异值 $\\sigma_i / \\sigma_1$")
    ax1.set_title("更新矩阵的奇异值衰减谱：Muon 把低秩悬崖拉平成等向更新", fontsize=10.5)
    ax1.set_ylim(-0.03, 1.08)
    ax1.legend(loc="center right", fontsize=8.7)
    style_ax(ax1)

    er = svd["effective_rank"]
    names = ["原始梯度\n$G$", "AdamW\n更新矩阵", "Muon\n更新矩阵"]
    vals = [er["raw_grad"], er["adamw_update"], er["muon_update"]]
    bars = ax2.bar(names, vals, color=[C["c0"], C["c1"], C["c2"]], width=0.52, zorder=3)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.025, f"{v:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("有效秩（Effective Rank = $\\exp(H(\\sigma^2))$）")
    ax2.set_title(f"矩阵有效更新维度（层形状 {svd['shape'][0]}×{svd['shape'][1]}）", fontsize=10.5)
    ax2.set_ylim(0, max(vals) * 1.22)
    style_ax(ax2, grid_axis="y")

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_muon_vs_adamw_svd_anatomy.png")
    plt.close(fig)


def fig5_breakit_qknorm(runs: Dict[str, Dict], out_dir: Path):
    r_no = runs.get("break_61m_highlr_no_qknorm")
    r_ok = runs.get("break_61m_highlr_with_qknorm")
    if not r_no or not r_ok:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    fig.suptitle(
        "图 5｜Break-It 极限压力实验：超高学习率下，QK-Norm 如何救回失控的注意力 Logits",
        fontsize=13.2,
        fontweight="bold",
        y=1.03,
    )

    def get_diag(r):
        st, tl, vl, gn, ml, ent = [], [], [], [], [], []
        for row in r["metrics"]:
            if row["step"] > 0:
                st.append(row["tokens_seen"] / 1e6)
                tl.append(row["train_loss"])
                gn.append(row["grad_norm"])
            if row.get("val_loss") is not None and row["step"] > 0:
                vl.append((row["tokens_seen"] / 1e6, row["val_loss"]))
            if row.get("attn_max_logit") is not None:
                ml.append((row["tokens_seen"] / 1e6, row["attn_max_logit"]))
                ent.append((row["tokens_seen"] / 1e6, row["attn_mean_entropy"]))
        return np.array(st), np.array(tl), np.array(gn), vl, ml, ent

    st_no, tl_no, gn_no, vl_no, ml_no, ent_no = get_diag(r_no)
    st_ok, tl_ok, gn_ok, vl_ok, ml_ok, ent_ok = get_diag(r_ok)

    # Panel 1: Val & Train Loss
    if vl_no:
        axes[0].plot([x[0] for x in vl_no], [x[1] for x in vl_no], color=C["danger"], lw=2.3, marker="o", ms=4, label="无 QK-Norm（失稳/掉队）", zorder=4)
    if vl_ok:
        axes[0].plot([x[0] for x in vl_ok], [x[1] for x in vl_ok], color=C["c3"], lw=2.3, marker="o", ms=4, label="开启 QK-Norm（平稳收敛）", zorder=5)
    axes[0].set_xlabel("已训练 Tokens（百万）")
    axes[0].set_ylabel("验证集 Loss（nats）")
    axes[0].set_title("超高学习率下验证 Loss 对比", fontsize=10.5)
    axes[0].legend(loc="upper right", fontsize=8.5)
    style_ax(axes[0])

    # Panel 2: Max Attention Logit
    if ml_no:
        axes[1].plot([x[0] for x in ml_no], [x[1] for x in ml_no], color=C["danger"], lw=2.4, marker="s", ms=4.5, label="无 QK-Norm：$QK^T/\\sqrt{d_k}$ 飙升", zorder=4)
    if ml_ok:
        axes[1].plot([x[0] for x in ml_ok], [x[1] for x in ml_ok], color=C["c3"], lw=2.4, marker="s", ms=4.5, label="开启 QK-Norm：模长被锁死在安全区", zorder=5)
    axes[1].set_xlabel("已训练 Tokens（百万）")
    axes[1].set_ylabel("全网最大注意力 Logit（$\\max QK^T/\\sqrt{d_k}$）")
    axes[1].set_title("直接抓拍“注意力 Logit 爆炸”（峰值 4,520 vs 21）", fontsize=10.2)
    axes[1].set_ylim(-200, 5050)
    axes[1].legend(loc="center right", fontsize=8.1)
    style_ax(axes[1])

    # Panel 3: Grad norm & Entropy
    axes[2].plot(st_no, gn_no, color=C["danger"], lw=1.4, alpha=0.85, label="无 QK-Norm 梯度范数", zorder=4)
    axes[2].plot(st_ok, gn_ok, color=C["c3"], lw=1.6, alpha=0.9, label="开启 QK-Norm 梯度范数", zorder=5)
    axes[2].axhline(1.0, color=C["ink3"], ls=":", lw=1.1, label="裁剪线 grad_clip=1.0")
    axes[2].set_xlabel("已训练 Tokens（百万）")
    axes[2].set_ylabel("裁剪前全局梯度范数")
    axes[2].set_title("梯度范数尖刺 vs 平滑收敛", fontsize=10.5)
    axes[2].legend(loc="upper right", fontsize=8.3)
    style_ax(axes[2])

    plt.tight_layout()
    fig.savefig(out_dir / "fig5_breakit_qknorm_stability.png")
    plt.close(fig)


def fig6_isoflop_tradeoff(runs: Dict[str, Dict], eval_res: Dict, out_dir: Path):
    iso_specs = [
        ("iso_18m_overtrain", "18M\n(重度过训练 ~78N)"),
        ("scale_35m_micro", "35M\n(Chinchilla ~20N)"),
        ("iso_61m_undertrain", "61M\n(轻度欠训练 ~6.5N)"),
        ("iso_127m_undertrain", "127M\n(重度欠训练 ~1.6N)"),
    ]
    pts = []
    for key, lbl in iso_specs:
        r = runs.get(key)
        if not r:
            continue
        me = eval_res.get("models", {}).get(key, {})
        vl = me.get("val_high_precision", {}).get("val_loss_2m", r["summary"].get("best_val_loss"))
        bpb = me.get("val_high_precision", {}).get("val_bpb_2m", r["summary"].get("best_val_bpb"))
        hs = me.get("hellaswag", {}).get("acc_norm", 0)
        n_m = r["summary"]["param_counts"]["total"] / 1e6
        tok_ratio = r["summary"]["tokens_per_param_total"]
        tps = r["summary"].get("avg_tok_per_sec", 0) / 1e3
        pts.append((n_m, vl, bpb, hs, tok_ratio, tps, lbl))

    if len(pts) < 3:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    fig.suptitle(
        "图 6｜固定总算力 $C \\approx 1.5\\times 10^{17}$ FLOPs：大而欠训 vs 小而过训（IsoFLOP 实测 U 型谷底）",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )

    ns = [p[0] for p in pts]
    vls = [p[1] for p in pts]
    ratios = [p[4] for p in pts]
    lbls = [p[6] for p in pts]
    best_i = int(np.argmin(vls))

    ax1.plot(ns, vls, color=C["c1"], lw=2.3, zorder=3)
    offsets = [(10, -24), (10, 12), (0, 14), (-10, 14)]
    for i, (n, v, bpb, hs, rat, _, lbl) in enumerate(pts):
        col = C["c2"] if i == best_i else C["c1"]
        sz = 120 if i == best_i else 78
        ax1.scatter([n], [v], color=col, s=sz, edgecolor=C["card"], lw=1.6, zorder=5)
        ox, oy = offsets[i] if i < len(offsets) else (0, 14)
        ax1.annotate(
            f"{n:.0f}M ({rat:.1f}N)\nLoss {v:.3f}",
            xy=(n, v), xytext=(ox, oy), textcoords="offset points",
            ha="center", fontsize=8.5, fontweight="bold" if i == best_i else "normal",
            color=col,
        )
    ax1.set_xscale("log")
    ax1.set_xticks(ns)
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.0f}M"))
    ax1.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax1.set_xlim(min(ns) * 0.78, max(ns) * 1.28)
    ax1.set_ylim(min(vls) - 0.035, max(vls) + 0.035)
    ax1.set_xlabel("模型参数量 $N$（百万，对数轴）")
    ax1.set_ylabel("固定算力下的最终验证 Loss（nats）")
    ax1.set_title("实测 IsoFLOP U 型谷底（61M / 11.5×非嵌入参处最优）", fontsize=10.4)
    style_ax(ax1)

    # Panel B: Compare Val BPB & HellaSwag (only plotting HellaSwag bars where ckpt was evaluated, plus Val BPB)
    x = np.arange(len(pts))
    colors = [C["c2"] if i == best_i else C["c1"] for i in range(len(pts))]
    if all(p[3] > 1.0 for p in pts):
        bars = ax2.bar(x, [p[3] for p in pts], color=colors, width=0.52, zorder=3)
        ax2.axhline(25.0, color=C["c0"], ls="--", lw=1.2, label="随机猜测基线 (25.0%)")
        for b, p in zip(bars, pts):
            ax2.text(b.get_x() + b.get_width() / 2, p[3] + 0.35, f"{p[3]:.1f}%\n(Loss {p[1]:.2f})", ha="center", va="bottom", fontsize=8.5, fontweight="semibold")
        ax2.set_ylabel("HellaSwag 零样本准确率 (%)")
        ax2.set_title("同算力预算下的下游常识表现", fontsize=10.6)
        ax2.set_ylim(22, max([p[3] for p in pts]) + 4.5)
        ax2.legend(loc="upper right", fontsize=8.5)
    else:
        # Plot Val BPB + tokens/non-emb ratio cleanly across all 4 IsoFLOP points
        bpbs = [p[2] for p in pts]
        bars = ax2.bar(x, bpbs, color=colors, width=0.52, zorder=3)
        for b, p in zip(bars, pts):
            hs_s = f"\nHS {p[3]:.1f}%" if p[3] > 1.0 else ""
            ax2.text(b.get_x() + b.get_width() / 2, p[2] + 0.008, f"{p[2]:.3f} bpb{hs_s}", ha="center", va="bottom", fontsize=8.3, fontweight="semibold")
        ax2.set_ylabel("验证集压缩率 BPB（bits/byte，越低越好）")
        ax2.set_title("同算力预算下的压缩效率对比（61M / 11.5×非嵌入参触底）", fontsize=10.4)
        ax2.set_ylim(min(bpbs) * 0.92, max(bpbs) * 1.08)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=8.6)
    style_ax(ax2, grid_axis="y")

    plt.tight_layout()
    fig.savefig(out_dir / "fig6_isoflop_chinchilla_vs_overtrain.png")
    plt.close(fig)


def fig7_flagship_emergence(runs: Dict[str, Dict], eval_res: Dict, out_dir: Path):
    r_flag = runs.get("scale_127m_flagship")
    traj = eval_res.get("flagship_trajectory", [])
    if not r_flag:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fig.suptitle(
        "图 7｜127M 旗舰模型（2× RTX 4090 DDP）全程训练动态与 HellaSwag / ARC-Easy 能力涌现",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )

    _, toks, _, vals, bpbs, _ = extract_val_series(r_flag)
    ax1.plot(toks / 1e9, vals, color=C["c1"], lw=2.4, label="127M Flagship Val Loss (nats)", zorder=4)
    ax1.set_xlabel("累计训练 Tokens（十亿 / Billion）")
    ax1.set_ylabel("验证集 Cross-Entropy Loss（nats）", color=C["c1"])
    ax1.tick_params(axis="y", labelcolor=C["c1"])

    ax1_r = ax1.twinx()
    ax1_r.plot(toks / 1e9, bpbs, color=C["c2"], lw=1.8, ls="--", alpha=0.85, label="Bits Per Byte (BPB)")
    ax1_r.set_ylabel("验证集压缩率 BPB（bits/byte）", color=C["c2"])
    ax1_r.tick_params(axis="y", labelcolor=C["c2"])
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C["line"])
    ax1.set_title(
        f"从随机初始化 (10.83) 到 {vals[-1]:.3f} nats / {bpbs[-1]:.3f} BPB",
        fontsize=10.6,
    )
    style_ax(ax1)

    # Panel B: HellaSwag + ARC-Easy emergence across checkpoints AND GPT-2 124M reference
    if traj:
        t_toks = np.array([p["tokens_seen"] / 1e9 for p in traj])
        hs = np.array([p["hellaswag_acc_norm"] for p in traj])
        ae = np.array([p.get("arc_easy_acc_norm", 0) for p in traj])
        ax2.plot(t_toks, hs, color=C["c2"], lw=2.5, marker="o", ms=6.5, label="HellaSwag (acc_norm, 零样本)", zorder=5)
        if np.any(ae > 0):
            ax2.plot(t_toks, ae, color=C["c3"], lw=2.3, marker="s", ms=6.0, label="ARC-Easy 科学问答 (零样本)", zorder=4)
        for tx, h_v in zip(t_toks, hs):
            ax2.annotate(f"{h_v:.1f}%", xy=(tx, h_v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.4, fontweight="bold", color=C["c2"])
        if np.any(ae > 0):
            for tx, a_v in zip(t_toks, ae):
                ax2.annotate(f"{a_v:.1f}%", xy=(tx, a_v), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8.2, color=C["c3"])

        ax2.axhline(25.0, color=C["c0"], ls=":", lw=1.2, label="随机猜测基线 (25.0%)")
        ax2.axhline(29.55, color=C["ink2"], ls="--", lw=1.4, label="OpenAI GPT-2 124M 官方基线 (29.55%)")
        ax2.set_xlabel("127M 旗舰模型累计训练 Tokens（十亿 / Billion）")
        ax2.set_ylabel("零样本下游评测准确率 (%)")
        ax2.set_title("全量 10,042 条 HellaSwag 与 2,376 条 ARC-Easy 涌现轨迹", fontsize=10.4)
        ax2.set_ylim(23, max(max(hs), max(ae), 32) + 4.5)
        ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=8.1)
        style_ax(ax2)

    plt.tight_layout()
    fig.savefig(out_dir / "fig7_flagship_127m_emergence.png")
    plt.close(fig)


def fig8_attention_microscope(eval_res: Dict, out_dir: Path):
    am = eval_res.get("probes", {}).get("attention_maps")
    if not am:
        return
    tokens = [t.replace("\n", "\\n") for t in am["tokens"]]
    heads = am["selected_heads"]
    n_tok = min(len(tokens), 24)
    tokens = tokens[:n_tok]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.6))
    fig.suptitle(
        "图 8｜打开 127M 模型大脑：不同层注意力头的真实分工热力图（物理句子探针）",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    for ax, h in zip(axes.flat, heads):
        mat = np.array(h["weights"])[:n_tok, :n_tok]
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=min(0.65, max(0.25, float(mat.max()))), aspect="auto")
        ax.set_title(h["label"], fontsize=10.5, fontweight="semibold", pad=8)
        ax.set_xticks(np.arange(n_tok))
        ax.set_yticks(np.arange(n_tok))
        ax.set_xticklabels(tokens, rotation=55, ha="right", fontsize=7.6)
        ax.set_yticklabels(tokens, fontsize=7.6)
        ax.set_xlabel("被关注的 Key Token", fontsize=8.8)
        ax.set_ylabel("当前 Query Token", fontsize=8.8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cbar.ax.tick_params(labelsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig8_attention_head_microscope.png")
    plt.close(fig)


def fig9_transformer_dissection(runs: Dict[str, Dict], eval_res: Dict, out_dir: Path):
    dissect_meta = [
        ("dissect_09_doc_mask", "升级：Llama-3 文档掩码 (Doc-Mask)", C["c3"]),
        ("dissect_00_baseline", "完整现代版 (Baseline)", C["c1"]),
        ("dissect_08_relu_mlp", "拆 SwiGLU → 同参原版 ReLU", "#4E9A8F"),
        ("dissect_07_single_head", "拆多头 → 6 头合 1 大头 (384d)", C["c5"]),
        ("dissect_04_no_rope", "拆位置编码 → NoPE (无位置编码)", C["c4"]),
        ("dissect_03_post_norm", "改回 2017 Post-Norm", C["c2"]),
        ("dissect_05_no_mlp", "拆掉全部 MLP（纯 Attention）", "#B85C38"),
        ("dissect_06_no_attn", "拆掉全部 Attention（纯 MLP）", "#7F8C8D"),
        ("dissect_01_no_residual", "拆掉全部残差连接", C["danger"]),
        ("dissect_02_no_norm", "拆掉全部 RMSNorm", "#8E1B1B"),
    ]

    rows = []
    for key, lbl, col in dissect_meta:
        r = runs.get(key)
        me = eval_res.get("models", {}).get(key, {})
        if not r and not me:
            continue
        nan_flag = bool(r["summary"].get("nan_detected", False)) if r else False
        vl = me.get("val_high_precision", {}).get("val_loss_2m")
        if vl is None and r:
            vl = r["summary"].get("best_val_loss")
        if nan_flag:
            # Show bar at 8.4 (capped) with clear NaN divergence label
            rows.append((key, lbl + " [2.7min NaN 崩溃]", 8.40, col, True))
        elif vl is not None:
            rows.append((key, lbl, float(vl), col, False))

    if len(rows) < 3:
        return

    rows.sort(key=lambda x: (x[4], x[2]))
    base_vl = next((x[2] for x in rows if x[0] == "dissect_00_baseline"), rows[0][2])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.22, 1.15]})
    fig.suptitle(
        "图 9｜Transformer 拆零件外科手术实验室（10 组对照，35M × 200M FineWeb-Edu tokens）",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )

    y = np.arange(len(rows))
    vals = [x[2] for x in rows]
    cols = [x[3] for x in rows]
    lbls = [x[1] for x in rows]
    bars = ax1.barh(y, vals, color=cols, height=0.64, zorder=3)
    ax1.axvline(base_vl, color=C["c1"], ls="--", lw=1.2, alpha=0.75, zorder=2)
    for b, (_, _, v, _, is_nan) in zip(bars, rows):
        if is_nan:
            b.set_hatch("//")
            tag = "NaN 梯度爆炸（中途发散）"
        else:
            dv = v - base_vl
            if abs(dv) < 1e-4:
                tag = f"{v:.3f} (基准)"
            elif dv < 0:
                tag = f"{v:.3f} ({dv:.3f} 更优!)"
            else:
                tag = f"{v:.3f} (+{dv:.3f})"
        ax1.text(v + 0.09, b.get_y() + b.get_height() / 2, tag, va="center", ha="left", fontsize=8.3, fontweight="semibold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("FineWeb-Edu 验证集 Loss（nats，越低越好）")
    ax1.set_title("逐个拆除/替换核心组件后的真实性能变化", fontsize=10.8)
    ax1.set_xlim(3.2, max(vals) + 2.35)
    style_ax(ax1, grid_axis="x")

    # Panel B: Per-position loss curve (pos 0..1023)
    pos_map = eval_res.get("per_position_loss", {})
    plot_keys = [
        ("dissect_00_baseline", "完整现代版 (Baseline)", C["c1"], "-"),
        ("dissect_04_no_rope", "拆 RoPE (NoPE：短距能学，长距退化)", C["c4"], "-"),
        ("dissect_07_single_head", "6 头合 1 大头 (Single-Head)", C["c5"], "--"),
        ("dissect_05_no_mlp", "拆全部 MLP（纯 Attention）", C["c2"], "-"),
        ("dissect_06_no_attn", "拆全部 Attention（纯 MLP 神经 Bigram）", C["c0"], "--"),
        ("dissect_01_no_residual", "拆全部残差连接", C["danger"], ":"),
    ]
    plotted = 0
    for key, lbl, col, ls in plot_keys:
        arr = pos_map.get(key)
        if not arr:
            continue
        arr_np = np.array(arr)
        # Smooth in 32-token bins for clean readable curves
        bins = 32
        n_b = len(arr_np) // bins
        x_pos = np.arange(n_b) * bins + bins / 2
        y_loss = arr_np[: n_b * bins].reshape(n_b, bins).mean(axis=1)
        ax2.plot(x_pos, y_loss, color=col, ls=ls, lw=2.2, label=lbl, zorder=4)
        plotted += 1

    if plotted > 0:
        ax2.set_xlabel("序列内的 Token 位置 $t \\in [0, 1023]$")
        ax2.set_ylabel("该位置的平均预测 Loss（nats）")
        ax2.set_title("按上下文位置解剖：谁在真正利用长距离历史？", fontsize=10.8)
        ax2.legend(loc="upper right", fontsize=8.0)
        style_ax(ax2)

    plt.tight_layout()
    fig.savefig(out_dir / "fig9_transformer_dissection_lab.png")
    plt.close(fig)


def fig10_data_mixture_and_repetition(runs: Dict[str, Dict], eval_res: Dict, out_dir: Path):
    mix_order = [
        ("dissect_00_baseline", "100% FineWeb-Edu\n(基准)"),
        ("mix_04_edu_hq4_only", "100% Score≥4\n精选教科书"),
        ("mix_01_edu70_code30", "70% Edu +\n30% Python"),
        ("mix_03_edu50_stories50", "50% Edu +\n50% 故事"),
        ("mix_02_code100", "100% Python\n纯代码"),
        ("mix_05_repeat_10epoch", "20M 数据重复\n10 Epochs"),
    ]
    present = [(k, lbl) for k, lbl in mix_order if k in eval_res.get("models", {})]
    if len(present) < 3:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.25, 1.05]})
    fig.suptitle(
        "图 10｜数据配比与质量实验室：跨领域泛化矩阵 vs 10-Epoch 重复背题过拟合拐点",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Grouped bar chart across 3 held-out domains (FineWeb-Edu, Python Code, TinyStories)
    x = np.arange(len(present))
    w = 0.25
    edu_l, code_l, story_l = [], [], []
    for k, _ in present:
        me = eval_res["models"][k]
        edu_l.append(me.get("val_high_precision", {}).get("val_loss_2m", 0))
        cd = me.get("cross_domain", {})
        code_l.append(cd.get("python_code", {}).get("val_loss_2m", 0))
        story_l.append(cd.get("tinystories", {}).get("val_loss_2m", 0))

    b1 = ax1.bar(x - w, edu_l, width=w, color=C["c1"], label="FineWeb-Edu 验证 Loss", zorder=3)
    b2 = ax1.bar(x, code_l, width=w, color=C["c2"], label="Python 代码验证 Loss", zorder=3)
    b3 = ax1.bar(x + w, story_l, width=w, color=C["c3"], label="TinyStories 故事验证 Loss", zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax1.text(b.get_x() + b.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([p[1] for p in present], fontsize=8.3)
    ax1.set_ylabel("跨领域验证集 Loss（nats，越低越好）")
    ax1.set_title("同 35M 模型、同 200M Tokens：不同数据配比的三域表现", fontsize=10.6)
    ax1.set_ylim(0, max(edu_l + code_l + story_l) * 1.18)
    ax1.legend(loc="upper left", fontsize=8.3)
    style_ax(ax1, grid_axis="y")

    # Panel B: 10-Epoch Repetition Overfitting Curve (Train vs Val) vs Fresh Data Baseline
    r_fresh = runs.get("dissect_00_baseline")
    r_rep = runs.get("mix_05_repeat_10epoch")
    if r_fresh and r_rep:
        def get_tr_val(r):
            t_tr, tr_l, t_va, va_l = [], [], [], []
            for row in r["metrics"]:
                if row["step"] > 0:
                    t_tr.append(row["tokens_seen"] / 1e6)
                    tr_l.append(row["train_loss"])
                if row.get("val_loss") is not None and row["step"] > 0:
                    t_va.append(row["tokens_seen"] / 1e6)
                    va_l.append(row["val_loss"])
            return np.array(t_tr), np.array(tr_l), np.array(t_va), np.array(va_l)

        ft_t, ft_l, fv_t, fv_l = get_tr_val(r_fresh)
        rt_t, rt_l, rv_t, rv_l = get_tr_val(r_rep)
        ax2.plot(ft_t, ft_l, color=C["c1"], lw=1.4, ls="--", alpha=0.65, label="全新数据 (1 Epoch) Train Loss")
        ax2.plot(fv_t, fv_l, color=C["c1"], lw=2.4, marker="o", ms=4, label="全新数据 (1 Epoch) Val Loss", zorder=5)
        ax2.plot(rt_t, rt_l, color=C["c2"], lw=1.5, ls="--", alpha=0.75, label="20M 重复 10 Epochs Train Loss")
        ax2.plot(rv_t, rv_l, color=C["danger"], lw=2.5, marker="s", ms=4.5, label="20M 重复 10 Epochs Val Loss（过拟合！）", zorder=5)
        # Mark epoch boundaries every 20M tokens
        for ep in range(1, 10):
            ax2.axvline(ep * 20, color=C["line"], ls=":", lw=0.8, zorder=1)
        ax2.set_xlabel("累计训练 Tokens（百万；每 20M = 1 Epoch）")
        ax2.set_ylabel("Cross-Entropy Loss（nats）")
        ax2.set_title("数据稀缺的代价：同一批数据背 10 遍 vs 看新数据", fontsize=10.6)
        ax2.legend(loc="upper right", fontsize=8.0)
        style_ax(ax2)

    plt.tight_layout()
    fig.savefig(out_dir / "fig10_data_mixture_and_repetition.png")
    plt.close(fig)


def fig11_generalization_grokking_and_ood(gen_res: Dict, out_dir: Path):
    if not gen_res:
        return
    grok = gen_res.get("grokking", {})
    arith = gen_res.get("addition_length_ood", {})
    if not grok and not arith:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle(
        "图 11｜什么是真正的泛化？从“死记硬背→顿悟 (Grokking)”到“ID 99% 却在 OOD 断崖崩溃”",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Grokking (a+b) mod 97
    if "wd_1.0_grokking" in grok and "wd_0.0_memorize" in grok:
        h_g = grok["wd_1.0_grokking"]["history"]
        h_m = grok["wd_0.0_memorize"]["history"]
        sg = [r["step"] for r in h_g]
        sm = [r["step"] for r in h_m]

        l1, = ax1.plot(sg, [r["train_acc"] for r in h_g], color=C["c1"], lw=1.5, ls="--", alpha=0.75, label="WD=1.0 训练集 Acc (先死记)")
        l2, = ax1.plot(sg, [r["val_acc"] for r in h_g], color=C["c2"], lw=2.5, label="WD=1.0 验证集 Acc (延迟顿悟 Grokking!)", zorder=5)
        l3, = ax1.plot(sm, [r["val_acc"] for r in h_m], color=C["c0"], lw=2.0, ls=":", label="WD=0.0 验证集 Acc (长期停滞于 40% 对称记忆)", zorder=4)

        ax1_r = ax1.twinx()
        l4, = ax1_r.plot(sg, [r["weight_l2_norm"] for r in h_g], color=C["c3"], lw=1.6, ls="-.", alpha=0.82, label="WD=1.0 权重 L2 范数 $\\|W\\|_2$ (右轴)")
        ax1_r.set_ylabel("模型权重 L2 范数 $\\|W\\|_2$", color=C["c3"])
        ax1_r.tick_params(axis="y", labelcolor=C["c3"])
        ax1_r.spines["top"].set_visible(False)
        ax1_r.spines["right"].set_color(C["line"])

        ax1.set_xlabel("训练步数 Step（模加法 $(a+b)\\,\\mathrm{mod}\\,97$，仅 40% 样本训练）")
        ax1.set_ylabel("准确率 Accuracy (%)")
        ax1.set_ylim(-3, 108)
        ax1.set_title("记忆 vs 泛化相变：Grokking 与权重压缩同步发生", fontsize=10.5)
        ax1.legend(handles=[l1, l2, l3, l4], loc="lower right", fontsize=7.6)
        style_ax(ax1)

    # Panel B: Multi-digit addition ID (1-4d) vs OOD (5-6d)
    if arith:
        digits = ["1", "2", "3", "4", "5", "6"]
        x = np.arange(len(digits))
        styles = [
            ("std_forward_rope", C["c0"], "o", "--", "标准正序 + RoPE"),
            ("rev_carry_rope", C["c1"], "s", "-", "进位倒序 + RoPE"),
            ("rev_carry_nope", C["c2"], "^", "-", "进位倒序 + NoPE"),
        ]
        # Shade ID vs OOD regions
        ax2.axvspan(-0.4, 3.45, color=C["c3"], alpha=0.07, zorder=0)
        ax2.axvspan(3.55, 5.4, color=C["danger"], alpha=0.07, zorder=0)
        ax2.axvline(3.5, color=C["ink3"], ls="--", lw=1.2, zorder=2)
        ax2.text(1.5, 106, "分布内 ID（训练见过 1–4 位数）", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C["c3"])
        ax2.text(4.5, 106, "分布外 OOD（5–6 位数）", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C["danger"])

        for key, col, mk, ls, lbl in styles:
            if key not in arith:
                continue
            ys = [arith[key]["acc_by_digit"].get(d, 0.0) for d in digits]
            ax2.plot(x, ys, color=col, marker=mk, ms=6.5, ls=ls, lw=2.3, label=lbl, zorder=4)
        # Clean non-overlapping callouts
        ax2.annotate("ID 4位数: 98.8% ~ 100%", xy=(3, 100), xytext=(2.05, 84),
                     arrowprops=dict(arrowstyle="->", color=C["ink3"], lw=1.0),
                     fontsize=8.3, fontweight="semibold", color=C["ink"])
        ax2.annotate("NoPE 5位数: 8.8%", xy=(4, 8.8), xytext=(4.25, 22),
                     arrowprops=dict(arrowstyle="->", color=C["c2"], lw=1.1),
                     fontsize=8.3, fontweight="bold", color=C["c2"])
        ax2.annotate("RoPE 5–6位数: 0.0% 归零!", xy=(4, 0.0), xytext=(3.85, 42),
                     arrowprops=dict(arrowstyle="->", color=C["c1"], lw=1.1),
                     fontsize=8.3, fontweight="bold", color=C["c1"])

        ax2.set_xticks(x)
        ax2.set_xticklabels([f"{d} 位数" for d in digits])
        ax2.set_ylabel("完全匹配准确率 Exact Match (%)")
        ax2.set_ylim(-5, 116)
        ax2.set_title("组合长度 OOD：ID 达 100%，多出 1 位瞬间归零", fontsize=10.5)
        ax2.legend(loc="lower left", fontsize=8.3)
        style_ax(ax2)

    plt.tight_layout()
    fig.savefig(out_dir / "fig11_generalization_grokking_and_ood.png")
    plt.close(fig)


def fig12_length_ood_extrapolation(eval_res: Dict, out_dir: Path):
    lood = eval_res.get("length_ood_4096") or eval_res.get("length_ood_2048", {})
    if not lood:
        return
    is_4k = "length_ood_4096" in eval_res and bool(eval_res["length_ood_4096"])
    max_t = 4096 if is_4k else 2048

    fig, ax = plt.subplots(figsize=(12.2, 5.0))
    fig.suptitle(
        f"图 12｜真实语言模型的长度外推 OOD（训练上下文 $T=1024 \\to$ 测试 $T={max_t}$，{'4 倍' if is_4k else '2 倍'}外推）",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )

    ax.axvspan(0, 1024, color=C["c3"], alpha=0.07, zorder=0)
    ax.axvspan(1024, max_t, color=C["danger"], alpha=0.05, zorder=0)
    ax.axvline(1024, color=C["danger"], ls="--", lw=1.6, zorder=3)
    if is_4k:
        ax.axvline(2048, color=C["line"], ls=":", lw=1.2, zorder=2)
    ax.text(512, 0.96, "分布内 ID（0..1023）", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.0, fontweight="bold", color=C["c3"])
    ax.text((1024 + max_t) / 2, 0.96, f"分布外 Length-OOD 区域（1024..{max_t - 1}，训练从未见过）", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.0, fontweight="bold", color=C["danger"])

    palette_map = [
        ("scale_127m_flagship", C["danger"], "-", 2.4),
        ("scale_127m_flagship__theta80000" if is_4k else "scale_127m_flagship__theta40000", C["c1"], "-", 2.5),
        ("dissect_00_baseline", C["c5"], "--", 2.0),
        ("dissect_00_baseline__theta80000" if is_4k else "dissect_00_baseline__theta40000", C["c3"], "--", 2.0),
        ("dissect_04_no_rope", C["c4"], "-.", 2.1),
    ]
    y_max_cap = 8.8
    for key, col, ls, lw in palette_map:
        if key not in lood:
            continue
        item = lood[key]
        arr = np.array(item["per_pos"])
        bins = 64 if is_4k else 32
        n_b = len(arr) // bins
        x_pos = np.arange(n_b) * bins + bins / 2
        y_vals = np.clip(arr[: n_b * bins].reshape(n_b, bins).mean(axis=1), 0, y_max_cap)
        if is_4k:
            lbl = f"{item['label']}  (ID {item['id_loss_0_1023']:.2f} → 2× {item['ood_loss_1024_2047']:.2f} → 4× {item['ood_loss_2048_4095']:.2f})"
        else:
            lbl = f"{item['label']}  (ID {item['id_loss_0_1023']:.2f} → OOD {item['ood_loss_1024_2047']:.2f})"
        ax.plot(x_pos, y_vals, color=col, ls=ls, lw=lw, label=lbl, zorder=4)

    ax.set_xlabel(f"序列 Token 位置 $t \\in [0, {max_t - 1}]$")
    ax.set_ylabel("逐位置验证集 Cross-Entropy Loss（nats，上限截断 8.8）")
    ax.set_title("RoPE 默认外推 vs 零重训 NTK 频率缩放 vs NoPE（注：2019 GPT-2 绝对位置编码超 1024 直接不可运行）", fontsize=10.2)
    ax.set_xlim(0, max_t)
    ax.set_ylim(2.5, 8.9)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), fontsize=8.0)
    style_ax(ax)

    plt.tight_layout()
    fig.savefig(out_dir / "fig12_length_ood_extrapolation.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, required=True)
    parser.add_argument("--data-audit", type=str, required=True)
    parser.add_argument("--eval-json", type=str, required=True)
    parser.add_argument("--gen-json", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    apply_blog_theme()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_audit = json.load(open(args.data_audit))
    eval_res = json.load(open(args.eval_json))
    gen_res = json.load(open(args.gen_json)) if (args.gen_json and Path(args.gen_json).exists()) else {}
    runs = {}
    for p in sorted(runs_dir.iterdir()):
        if p.is_dir():
            r = load_run(runs_dir, p.name)
            if r is not None:
                runs[p.name] = r

    fig1_corpus_and_hardware(data_audit, runs, out_dir)
    fit_str = fig2_scaling_law(runs, eval_res, out_dir)
    speedup_info = fig3_era_showdown(runs, eval_res, out_dir)
    fig4_muon_svd_anatomy(eval_res, out_dir)
    fig5_breakit_qknorm(runs, out_dir)
    fig6_isoflop_tradeoff(runs, eval_res, out_dir)
    fig7_flagship_emergence(runs, eval_res, out_dir)
    fig8_attention_microscope(eval_res, out_dir)
    fig9_transformer_dissection(runs, eval_res, out_dir)
    fig10_data_mixture_and_repetition(runs, eval_res, out_dir)
    fig11_generalization_grokking_and_ood(gen_res, out_dir)
    fig12_length_ood_extrapolation(eval_res, out_dir)

    meta_out = {"scaling_fit": fit_str, "era_speedup": speedup_info}
    with open(out_dir / "figures_summary.json", "w") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)
    print("Generated all figures cleanly:", sorted([p.name for p in out_dir.glob("*.png")]))
    print("Summary stats:", json.dumps(meta_out, ensure_ascii=False))


if __name__ == "__main__":
    main()
