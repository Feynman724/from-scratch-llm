#!/usr/bin/env python3
"""
Precision verification & supplement for eval_results.json:
1. Run FULL 10,042 HellaSwag on ALL flagship trajectory checkpoints + Era Showdown + IsoFLOP
   (eliminating the unshuffled first-2500 vs full-10042 domain bias!).
2. Also check standard hellaswag domain distribution (first 2500 vs full 10042) to document why!
3. Run Length-OOD up to T=4096 (4x training length 1024) comparing vanilla RoPE (10k) vs NTK (40k, 100k) vs NoPE.
4. Verify Cross-Document Peeking Probe & test `<|endoftext|> + Doc B` (Attention Sink hypothesis!).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_suite import eval_arc, eval_hellaswag, eval_per_position_loss, load_model_from_ckpt
from model import LanguageModel, ModelConfig


@torch.no_grad()
def eval_length_ood_custom(ckpt_path: Path, val_bin: Path, device: torch.device, T_test: int = 4096, rope_theta_override=None, num_seqs: int = 64):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["model_config"])
    if cfg_dict.get("arch") == "gpt2":
        return []
    cfg_dict["context_length"] = T_test
    if rope_theta_override is not None:
        cfg_dict["rope_theta"] = rope_theta_override
    cfg = ModelConfig(**cfg_dict)
    model = LanguageModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    res = eval_per_position_loss(model, val_bin, device, num_seqs=num_seqs, batch_size=2)
    del model
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def verify_doc_sink(ckpt_path: Path, device: torch.device):
    """Test Doc B alone vs [<|endoftext|> + Doc B] vs [Doc A + <|endoftext|> + Doc B]."""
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

    def eval_span(seq, b_start):
        x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([seq[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)
        # Predict ids_b[1:] given context up to ids_b[:-1]
        sub_logits = logits[:, b_start:, :].float().contiguous()
        sub_y = y[:, b_start:].contiguous()
        loss = float(F.cross_entropy(sub_logits.view(-1, sub_logits.size(-1)), sub_y.view(-1)).item())
        return loss, sub_logits

    l_alone, lg_alone = eval_span(ids_b, 0)
    l_bos, lg_bos = eval_span([eot] + ids_b, 1)
    l_packed, lg_packed = eval_span(ids_a + [eot] + ids_b, len(ids_a) + 1)

    kl_bos_vs_packed = float(
        F.kl_div(F.log_softmax(lg_packed, dim=-1), F.softmax(lg_bos, dim=-1), reduction="batchmean").item()
    )
    kl_alone_vs_bos = float(
        F.kl_div(F.log_softmax(lg_bos, dim=-1), F.softmax(lg_alone, dim=-1), reduction="batchmean").item()
    )

    is_dm = bool(model.cfg.doc_mask)
    del model
    torch.cuda.empty_cache()
    return {
        "doc_mask_enabled": is_dm,
        "loss_doc_b_alone_no_bos": round(l_alone, 4),
        "loss_doc_b_with_bos": round(l_bos, 4),
        "loss_doc_b_after_unrelated_doc_a": round(l_packed, 4),
        "kl_bos_vs_after_doc_a": round(kl_bos_vs_packed, 5),
        "kl_alone_vs_bos": round(kl_alone_vs_bos, 5),
    }


def main():
    import os
    repo_root = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
    shm = Path(os.environ.get("SHM_ROOT", repo_root / "data"))
    runs_dir = repo_root / "runs"
    val_bin = shm / "fineweb_edu_gpt2/val.bin"
    hs_path = repo_root / "data/benchmarks/hellaswag_val.parquet"
    arc_path = repo_root / "data/benchmarks/arc_easy_test.parquet"
    eval_path = repo_root / "reports/eval_results.json"

    ev = json.load(open(eval_path))
    device = torch.device("cuda:0")

    # 1. Check HellaSwag source_id ordering in parquet
    tbl = pq.read_table(hs_path, columns=["source_id"])
    sids = tbl["source_id"].to_pylist()
    first2500_act = sum(1 for s in sids[:2500] if "activitynet" in s)
    full_act = sum(1 for s in sids if "activitynet" in s)
    print(f"HellaSwag parquet order check: first 2500 ActivityNet={first2500_act}/2500 ({100*first2500_act/2500:.1f}%), full 10042 ActivityNet={full_act}/10042 ({100*full_act/len(sids):.1f}%)", flush=True)

    # 2. Run FULL 10,042 HellaSwag on all 5 Flagship trajectory ckpts
    print("=== Re-evaluating Flagship 5 checkpoints on FULL 10,042 HellaSwag ===", flush=True)
    flag_dir = runs_dir / "scale_127m_flagship"
    ckpts = sorted(flag_dir.glob("ckpt_step*.pt"), key=lambda p: int(p.stem.replace("ckpt_step", ""))) + [flag_dir / "ckpt_final.pt"]
    new_traj = []
    for cp in ckpts:
        t0 = time.time()
        m, meta = load_model_from_ckpt(cp, device)
        hs = eval_hellaswag(m, hs_path, device, max_examples=None)
        arc = eval_arc(m, arc_path, device)
        new_traj.append({
            "ckpt": cp.name,
            "step": meta["step"],
            "tokens_seen": meta["tokens_seen"],
            "val_loss": round(float(meta["val_loss"]), 5),
            "val_bpb": round(float(meta["val_bpb"]), 5),
            "hellaswag_acc": hs["acc"],
            "hellaswag_acc_norm": hs["acc_norm"],
            "hellaswag_n": hs["n_examples"],
            "arc_easy_acc_norm": arc["acc_norm"],
        })
        print(f"  {cp.name:18s} ({meta['tokens_seen']/1e6:6.0f}M tok) | val={meta['val_loss']:.4f} | HS_full={hs['acc_norm']:.2f}% | ARC-E={arc['acc_norm']:.2f}% ({time.time()-t0:.1f}s)", flush=True)
        del m
        torch.cuda.empty_cache()
    ev["flagship_trajectory"] = new_traj

    # 3. Run FULL 10,042 HellaSwag on Era Showdown + IsoFLOP + Key Data Mixtures for 100% fair comparison
    fair_keys = [
        "ablate_61m_gpt2_2019",
        "ablate_61m_modern_adamw",
        "iso_61m_undertrain",
        "iso_18m_overtrain",
        "dissect_00_baseline",
        "dissect_09_doc_mask",
        "mix_01_edu70_code30",
        "mix_03_edu50_stories50",
        "mix_04_edu_hq4_only",
        "mix_05_repeat_10epoch",
    ]
    print("=== Running FULL 10,042 HellaSwag on key comparison models ===", flush=True)
    for k in fair_keys:
        cp = runs_dir / k / "ckpt_final.pt"
        if not cp.exists() or k not in ev["models"]:
            continue
        t0 = time.time()
        m, _ = load_model_from_ckpt(cp, device)
        hs = eval_hellaswag(m, hs_path, device, max_examples=None)
        ev["models"][k]["hellaswag"] = hs
        print(f"  {k:28s} | HS_full(10042)={hs['acc_norm']:.2f}% (acc={hs['acc']:.2f}%) ({time.time()-t0:.1f}s)", flush=True)
        del m
        torch.cuda.empty_cache()

    # 4. Length-OOD up to T=4096 (4x training length 1024!)
    print("=== Running 4x Length-OOD Probe (T=1024 -> T=4096) ===", flush=True)
    lood4k = {}
    for key, label, theta_ov in [
        ("scale_127m_flagship", "127M Flagship · RoPE 默认 (θ=10k)", None),
        ("scale_127m_flagship", "127M Flagship · RoPE NTK缩放 (θ=80k，零重训)", 80000.0),
        ("dissect_00_baseline", "35M Baseline · RoPE 默认 (θ=10k)", None),
        ("dissect_00_baseline", "35M Baseline · RoPE NTK缩放 (θ=80k)", 80000.0),
        ("dissect_04_no_rope", "35M NoPE (无位置编码)", None),
    ]:
        cp = runs_dir / key / "ckpt_final.pt"
        if cp.exists():
            out_k = f"{key}__theta{int(theta_ov)}" if theta_ov else key
            p4k = eval_length_ood_custom(cp, val_bin, device, T_test=4096, rope_theta_override=theta_ov, num_seqs=64)
            if p4k:
                id_l = round(float(np.mean(p4k[:1024])), 4)
                ood2k = round(float(np.mean(p4k[1024:2048])), 4)
                ood4k = round(float(np.mean(p4k[2048:4096])), 4)
                lood4k[out_k] = {
                    "label": label,
                    "id_loss_0_1023": id_l,
                    "ood_loss_1024_2047": ood2k,
                    "ood_loss_2048_4095": ood4k,
                    "per_pos": p4k,
                }
                print(f"  [4x-OOD] {label}: ID(0..1k)={id_l:.3f} | 2x(1k..2k)={ood2k:.3f} | 4x(2k..4k)={ood4k:.3f}", flush=True)
    ev["length_ood_4096"] = lood4k

    # 5. Verify Attention Sink vs Cross-Document Peeking Probe
    print("=== Verifying Doc-Boundary Sink vs Peeking ===", flush=True)
    sink_res = {}
    for k in ["scale_127m_flagship", "dissect_00_baseline", "dissect_09_doc_mask"]:
        cp = runs_dir / k / "ckpt_final.pt"
        if cp.exists():
            r = verify_doc_sink(cp, device)
            # Merge attention leakage stats from existing eval
            old = ev["probes"].get("doc_boundary_leakage", {}).get(k, {})
            r["doc_b_attn_leaking_to_doc_a_pct"] = old.get("doc_b_attn_leaking_to_doc_a_pct", 0.0)
            r["doc_b_attn_on_eos_sink_pct"] = old.get("doc_b_attn_on_eos_sink_pct", 0.0)
            sink_res[k] = r
            print(f"  [Sink] {k}: {r}", flush=True)
    ev["probes"]["doc_boundary_leakage"] = sink_res

    with open(eval_path, "w") as f:
        json.dump(ev, f, indent=2)
    print("Updated eval_results.json cleanly!", flush=True)


if __name__ == "__main__":
    main()
