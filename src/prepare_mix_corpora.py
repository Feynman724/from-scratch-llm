#!/usr/bin/env python3
"""
Fast builder for the Data Mixture & Quality Lab corpora (all sharing tiktoken/gpt2):
  1. fineweb_hq4:  Score >= 4 elite educational subset from local FineWeb-Edu parquets (~300M tokens)
  2. codeparrot:   Real clean Python code from codeparrot/codeparrot-clean (train + held-out val_code.bin)
  3. tinystories:  Cached roneneldan/TinyStories re-tokenized with gpt2 (train + held-out val_stories.bin)
Writes directly to fast NVMe (/tmp/n1_llm_nvme/data/mix_corpora).
"""
import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
import tiktoken

_ENC = None
_EOT = None


def _init_w():
    global _ENC, _EOT
    _ENC = tiktoken.get_encoding("gpt2")
    _EOT = _ENC._special_tokens["<|endoftext|>"]


def _enc_batch(texts):
    toks = []
    nbytes = 0
    for t in texts:
        nbytes += len(t.encode("utf-8", errors="ignore"))
        ids = _ENC.encode_ordinary(t)
        ids.append(_EOT)
        toks.extend(ids)
    return np.array(toks, dtype=np.uint16), nbytes


def tokenize_to_bin(pool, texts, out_path: Path):
    batches = [texts[i : i + 256] for i in range(0, len(texts), 256)]
    total_toks = 0
    total_bytes = 0
    tmp = out_path.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        for arr, nb in pool.imap(_enc_batch, batches, chunksize=2):
            f.write(arr.tobytes())
            total_toks += len(arr)
            total_bytes += nb
    tmp.replace(out_path)
    return total_toks, total_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-fineweb-dir", type=str, required=True)
    parser.add_argument("--raw-code-dir", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _ = tiktoken.get_encoding("gpt2")  # warm cache

    stats = {}

    # 1. Download 2 shards of codeparrot/codeparrot-clean (~200MB total -> ~150M+ Python tokens)
    code_raw_dir = Path(args.raw_code_dir) if args.raw_code_dir else (out_dir / "raw_code")
    code_raw_dir.mkdir(parents=True, exist_ok=True)
    code_files = ["file-000000000001.json.gz", "file-000000000002.json.gz"]
    for cf in code_files:
        dest = code_raw_dir / cf
        if not dest.exists():
            url = f"https://huggingface.co/datasets/codeparrot/codeparrot-clean/resolve/main/{cf}"
            t0 = time.time()
            print(f"[dl] {cf} ...", flush=True)
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(dest.with_suffix(".part"), "wb") as f:
                    for ch in r.iter_content(1024 * 1024):
                        if ch:
                            f.write(ch)
            dest.with_suffix(".part").rename(dest)
            print(f"[dl] {cf} done ({dest.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_w) as pool:
        # --- Corpus A: Clean Python Code ---
        if not (out_dir / "train_code.bin").exists():
            t0 = time.time()
            code_texts = []
            for cf in code_files:
                with gzip.open(code_raw_dir / cf, "rt", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            c = obj.get("content", "")
                            if len(c) >= 100:
                                code_texts.append(c)
                        except Exception:
                            continue
            val_code = code_texts[-3000:]
            tr_code = code_texts[:-3000]
            vt, vb = tokenize_to_bin(pool, val_code, out_dir / "val_code.bin")
            tt, tb = tokenize_to_bin(pool, tr_code, out_dir / "train_code.bin")
            stats["codeparrot_py"] = {
                "train_docs": len(tr_code), "val_docs": len(val_code),
                "train_tokens": tt, "val_tokens": vt,
                "val_bytes_per_token": round(vb / max(vt, 1), 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(f"[code] train={tt/1e6:.1f}M tok, val={vt/1e6:.2f}M tok ({time.time()-t0:.1f}s)", flush=True)

        # --- Corpus B: Cached TinyStories (GPT-2 tokenizer) ---
        if not (out_dir / "train_stories.bin").exists():
            t0 = time.time()
            from datasets import load_dataset
            ds = load_dataset("roneneldan/TinyStories", cache_dir=os.environ.get("HF_DATASETS_CACHE"))
            tr_st = [x["text"] for x in ds["train"].select(range(min(600000, len(ds["train"])))) if len(x["text"]) >= 50]
            val_st = [x["text"] for x in ds["validation"] if len(x["text"]) >= 50]
            vt, vb = tokenize_to_bin(pool, val_st, out_dir / "val_stories.bin")
            tt, tb = tokenize_to_bin(pool, tr_st, out_dir / "train_stories.bin")
            stats["tinystories"] = {
                "train_docs": len(tr_st), "val_docs": len(val_st),
                "train_tokens": tt, "val_tokens": vt,
                "val_bytes_per_token": round(vb / max(vt, 1), 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(f"[stories] train={tt/1e6:.1f}M tok, val={vt/1e6:.2f}M tok ({time.time()-t0:.1f}s)", flush=True)

        # --- Corpus C: FineWeb-Edu Elite Score >= 4 Subset (zero overlap with val) ---
        if not (out_dir / "train_hq4.bin").exists():
            t0 = time.time()
            raw_fw = Path(args.raw_fineweb_dir)
            shard0 = pq.ParquetFile(raw_fw / "000_00000.parquet")
            val_start_rg = max(1, shard0.num_row_groups - 18)
            val_hashes = set()
            t_val = shard0.read_row_groups(list(range(val_start_rg, shard0.num_row_groups)), columns=["text"])
            for txt in t_val["text"].to_pylist():
                if isinstance(txt, str):
                    val_hashes.add(hashlib.md5(txt.encode("utf-8", errors="ignore")).digest())

            hq4_texts = []
            for s_idx, fname in enumerate(["000_00000.parquet", "001_00000.parquet", "002_00000.parquet"]):
                pf = pq.ParquetFile(raw_fw / fname)
                n_rg = val_start_rg if s_idx == 0 else pf.num_row_groups
                for rg_start in range(0, n_rg, 64):
                    rg_ids = list(range(rg_start, min(n_rg, rg_start + 64)))
                    tbl = pf.read_row_groups(rg_ids, columns=["text", "int_score"])
                    for txt, sc in zip(tbl["text"].to_pylist(), tbl["int_score"].to_pylist()):
                        if sc is not None and int(sc) >= 4 and isinstance(txt, str) and len(txt) >= 50:
                            if hashlib.md5(txt.encode("utf-8", errors="ignore")).digest() not in val_hashes:
                                hq4_texts.append(txt)
            tt, tb = tokenize_to_bin(pool, hq4_texts, out_dir / "train_hq4.bin")
            stats["fineweb_hq4"] = {
                "train_docs": len(hq4_texts),
                "train_tokens": tt,
                "bytes_per_token": round(tb / max(tt, 1), 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            print(f"[hq4] train={tt/1e6:.1f}M tok from {len(hq4_texts):,} elite docs ({time.time()-t0:.1f}s)", flush=True)

    with open(out_dir / "mix_corpora_audit.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("=== MIX CORPORA READY ===", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
