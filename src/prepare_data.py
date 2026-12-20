#!/usr/bin/env python3
"""
Parallel downloader, auditor, and GPT-2 BPE tokenizer for FineWeb-Edu (sample-10BT)
plus downstream zero-shot benchmarks (HellaSwag + ARC-Easy).
"""
import argparse
import concurrent.futures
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

HF_BASE = "https://huggingface.co/datasets"
MIRROR_BASE = "https://hf-mirror.com/datasets"

FINEWEB_SHARDS = [
    "sample/10BT/000_00000.parquet",
    "sample/10BT/001_00000.parquet",
    "sample/10BT/002_00000.parquet",
    "sample/10BT/003_00000.parquet",
]


def download_file_parallel(url: str, dest: Path, num_threads: int = 8) -> int:
    """Download a large file using parallel HTTP range requests with fallback."""
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest.stat().st_size

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    # Resolve redirect URL and size
    r = requests.head(url, allow_redirects=True, timeout=30)
    r.raise_for_status()
    final_url = r.url
    total_size = int(r.headers.get("content-length", 0))
    accept_ranges = r.headers.get("accept-ranges", "").lower()

    t0 = time.time()
    if total_size > 20 * 1024 * 1024 and accept_ranges == "bytes":
        # Pre-allocate file
        with open(tmp_path, "wb") as f:
            f.truncate(total_size)

        chunk_size = (total_size + num_threads - 1) // num_threads
        ranges = []
        for i in range(num_threads):
            start = i * chunk_size
            end = min(total_size - 1, (i + 1) * chunk_size - 1)
            if start <= end:
                ranges.append((i, start, end))

        def fetch_range(idx_start_end):
            idx, start, end = idx_start_end
            for attempt in range(5):
                try:
                    headers = {"Range": f"bytes={start}-{end}"}
                    with requests.get(final_url, headers=headers, stream=True, timeout=60) as resp:
                        resp.raise_for_status()
                        with open(tmp_path, "r+b") as f:
                            f.seek(start)
                            written = 0
                            for block in resp.iter_content(chunk_size=1024 * 1024):
                                if block:
                                    f.write(block)
                                    written += len(block)
                        if written != (end - start + 1):
                            raise IOError(f"Short read chunk {idx}: {written} vs {end-start+1}")
                        return written
                except Exception as e:
                    if attempt == 4:
                        raise
                    time.sleep(1.5 * (attempt + 1))

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            list(ex.map(fetch_range, ranges))
    else:
        with requests.get(final_url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for block in resp.iter_content(chunk_size=1024 * 1024):
                    if block:
                        f.write(block)
        total_size = tmp_path.stat().st_size

    tmp_path.rename(dest)
    dt = time.time() - t0
    print(f"[done] {dest.name}: {total_size / 1e6:.1f} MB in {dt:.1f}s ({total_size / 1e6 / max(dt, 1e-6):.1f} MB/s)", flush=True)
    return total_size


# Global worker tokenizer for multiprocessing
_ENC = None
_EOT = None


def _init_worker():
    global _ENC, _EOT
    _ENC = tiktoken.get_encoding("gpt2")
    _EOT = _ENC._special_tokens["<|endoftext|>"]


def _tokenize_batch(texts):
    """Encode a list of documents into a flat uint16 array + byte stats + MD5 hashes."""
    out_tokens = []
    hashes = []
    total_bytes = 0
    for txt in texts:
        b = txt.encode("utf-8", errors="ignore")
        total_bytes += len(b)
        hashes.append(hashlib.md5(b).digest())
        toks = _ENC.encode_ordinary(txt)
        toks.append(_EOT)
        out_tokens.extend(toks)
    arr = np.array(out_tokens, dtype=np.uint16)
    return arr, hashes, total_bytes


def download_benchmarks(bench_dir: Path):
    bench_dir.mkdir(parents=True, exist_ok=True)
    # 1. HellaSwag validation (10,042 examples)
    hs_dest = bench_dir / "hellaswag_val.parquet"
    if not hs_dest.exists():
        url = f"{HF_BASE}/Rowan/hellaswag/resolve/main/data/validation-00000-of-00001.parquet"
        download_file_parallel(url, hs_dest, num_threads=2)

    # 2. ARC-Easy validation + test
    arc_dest = bench_dir / "arc_easy_test.parquet"
    if not arc_dest.exists():
        try:
            url = f"{HF_BASE}/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet"
            download_file_parallel(url, arc_dest, num_threads=2)
        except Exception as e:
            print(f"[warn] ARC-Easy download failed: {e}", flush=True)

    # 3. PIQA or Winogrande or MMLU-aux? Let's grab ARC-Challenge too (tiny <500KB)
    arc_c_dest = bench_dir / "arc_challenge_test.parquet"
    if not arc_c_dest.exists():
        try:
            url = f"{HF_BASE}/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet"
            download_file_parallel(url, arc_c_dest, num_threads=2)
        except Exception as e:
            print(f"[warn] ARC-Challenge download failed: {e}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--bin-dir", type=str, default="", help="Optional fast NVMe dir for train.bin/val.bin")
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--val-docs", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_parquet"
    bench_dir = out_dir / "benchmarks"
    bin_dir = Path(args.bin_dir) if args.bin_dir else (out_dir / "fineweb_edu_gpt2")
    bin_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Downloading benchmarks (HellaSwag + ARC) ===", flush=True)
    download_benchmarks(bench_dir)

    print(f"=== Step 2: Downloading {args.num_shards} FineWeb-Edu 10BT shards in parallel ===", flush=True)
    shards = FINEWEB_SHARDS[: args.num_shards]

    def dl_one(rel_path):
        fname = rel_path.split("/")[-1]
        dest = raw_dir / fname
        url = f"{HF_BASE}/HuggingFaceFW/fineweb-edu/resolve/main/{rel_path}"
        try:
            return download_file_parallel(url, dest, num_threads=8)
        except Exception as e:
            print(f"[warn] direct failed for {fname} ({e}), trying mirror...", flush=True)
            url_m = f"{MIRROR_BASE}/HuggingFaceFW/fineweb-edu/resolve/main/{rel_path}"
            return download_file_parallel(url_m, dest, num_threads=8)

    # Download 2 shards concurrently (each 8 threads = 16 parallel TCP streams)
    t_dl = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(dl_one, shards))
    print(f"All shards downloaded in {time.time() - t_dl:.1f}s", flush=True)

    train_bin = bin_dir / "train.bin"
    val_bin = bin_dir / "val.bin"
    audit_path = bin_dir / "data_audit.json"
    if train_bin.exists() and val_bin.exists() and audit_path.exists():
        print("[skip] Tokenized train.bin & val.bin already exist.", flush=True)
        return

    print(f"=== Step 3: Auditing & tokenizing with {args.workers} CPU workers ===", flush=True)
    t_tok = time.time()
    # Pre-warm tiktoken cache in main process before spawning workers
    _pre_enc = tiktoken.get_encoding("gpt2")
    del _pre_enc

    # Reserve val documents strictly from the END of shard 000_00000.parquet
    val_hashes = set()
    val_tokens_total = 0
    val_bytes_total = 0
    train_tokens_total = 0
    train_bytes_total = 0
    train_docs_kept = 0
    val_docs_kept = 0
    exact_leak_removed = 0
    short_filtered = 0
    score_hist = {str(k): 0 for k in range(1, 6)}
    doc_len_samples = []

    val_tmp = val_bin.with_suffix(".bin.tmp")
    train_tmp = train_bin.with_suffix(".bin.tmp")

    # First pass on shard 0 tail (read only last row groups for val set!)
    shard0_path = raw_dir / shards[0].split("/")[-1]
    pf0 = pq.ParquetFile(shard0_path)
    total_rows_s0 = pf0.metadata.num_rows
    n_rg0 = pf0.num_row_groups
    t0_read = time.time()
    val_raw_texts = []
    # 16k docs is ~16 row groups (1k docs each)
    val_start_rg = max(1, n_rg0 - 18)
    print(f"Shard 0 has {total_rows_s0:,} docs ({n_rg0} row groups); reserving last {n_rg0 - val_start_rg} row groups for val.", flush=True)
    t_rg = pf0.read_row_groups(list(range(val_start_rg, n_rg0)), columns=["text"])
    for t in t_rg["text"].to_pylist():
        if isinstance(t, str) and len(t) >= 50:
            val_raw_texts.append(t)
    val_raw_texts = val_raw_texts[-args.val_docs :]

    # Deduplicate val set internally and build val_hashes
    val_clean_texts = []
    for t in val_raw_texts:
        h = hashlib.md5(t.encode("utf-8", errors="ignore")).digest()
        if h not in val_hashes:
            val_hashes.add(h)
            val_clean_texts.append(t)
    val_docs_kept = len(val_clean_texts)
    print(f"Validation set: {val_docs_kept:,} unique docs (read in {time.time()-t0_read:.1f}s)", flush=True)

    # Use 'spawn' because pyarrow initializes C++ background threads, which deadlock under 'fork'
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_worker) as pool:
        # Tokenize validation set
        batch_sz = 256
        val_batches = [val_clean_texts[i : i + batch_sz] for i in range(0, len(val_clean_texts), batch_sz)]
        with open(val_tmp, "wb") as fv:
            for arr, _, nbytes in pool.imap(_tokenize_batch, val_batches):
                fv.write(arr.tobytes())
                val_tokens_total += len(arr)
                val_bytes_total += nbytes
        print(f"val.bin written: {val_tokens_total:,} tokens ({val_bytes_total / max(val_tokens_total,1):.4f} bytes/tok)", flush=True)

        # Tokenize training shards streaming row-group by row-group directly to NVMe
        with open(train_tmp, "wb") as ft:
            for s_idx, rel_path in enumerate(shards):
                fpath = raw_dir / rel_path.split("/")[-1]
                pf = pq.ParquetFile(fpath)
                n_rg = val_start_rg if s_idx == 0 else pf.num_row_groups
                t_s = time.time()
                shard_toks = 0
                shard_docs = 0

                rg_step = 48  # 48 row groups (~48k docs) per batch -> saturates all 48 CPU workers!
                for rg_start in range(0, n_rg, rg_step):
                    rg_ids = list(range(rg_start, min(n_rg, rg_start + rg_step)))
                    tbl = pf.read_row_groups(rg_ids, columns=["text", "int_score"])
                    rg_texts = tbl["text"].to_pylist()
                    rg_scores = tbl["int_score"].to_pylist()
                    del tbl

                    filtered = []
                    for idx_doc, (txt, sc) in enumerate(zip(rg_texts, rg_scores)):
                        if not isinstance(txt, str) or len(txt) < 50:
                            short_filtered += 1
                            continue
                        h = hashlib.md5(txt.encode("utf-8", errors="ignore")).digest()
                        if h in val_hashes:
                            exact_leak_removed += 1
                            continue
                        filtered.append(txt)
                        sc_key = str(int(sc)) if sc is not None else "3"
                        if sc_key in score_hist:
                            score_hist[sc_key] += 1
                        if idx_doc % 200 == 0 and len(doc_len_samples) < 50000:
                            doc_len_samples.append(len(txt))

                    shard_docs += len(filtered)
                    train_docs_kept += len(filtered)
                    batches = [filtered[i : i + 512] for i in range(0, len(filtered), 512)]
                    for arr, _, nbytes in pool.imap(_tokenize_batch, batches, chunksize=2):
                        ft.write(arr.tobytes())
                        shard_toks += len(arr)
                        train_tokens_total += len(arr)
                        train_bytes_total += nbytes

                    print(
                        f"  Shard {s_idx} rg {rg_ids[-1]+1}/{n_rg}: {shard_toks/1e6:.1f}M tok | total={train_tokens_total/1e9:.3f}B ({time.time()-t_s:.1f}s)",
                        flush=True,
                    )

                print(
                    f"Shard {s_idx} ({fpath.name}) DONE: {shard_docs:,} docs -> {shard_toks:,} tokens in {time.time()-t_s:.1f}s "
                    f"(cumulative: {train_tokens_total/1e9:.3f}B)",
                    flush=True,
                )

    val_tmp.rename(val_bin)
    train_tmp.rename(train_bin)

    audit = {
        "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT)",
        "shards": shards,
        "tokenizer": "tiktoken/gpt2",
        "vocab_size_raw": 50257,
        "vocab_size_padded": 50304,
        "train_docs": train_docs_kept,
        "val_docs": val_docs_kept,
        "short_docs_filtered": short_filtered,
        "val_overlap_removed_from_train": exact_leak_removed,
        "post_clean_overlap_count": 0,
        "train_tokens": train_tokens_total,
        "val_tokens": val_tokens_total,
        "train_bytes": train_bytes_total,
        "val_bytes": val_bytes_total,
        "train_bytes_per_token": round(train_bytes_total / max(train_tokens_total, 1), 6),
        "val_bytes_per_token": round(val_bytes_total / max(val_tokens_total, 1), 6),
        "edu_score_histogram": score_hist,
        "doc_char_len_percentiles": {
            "p10": int(np.percentile(doc_len_samples, 10)) if doc_len_samples else 0,
            "p50": int(np.percentile(doc_len_samples, 50)) if doc_len_samples else 0,
            "p90": int(np.percentile(doc_len_samples, 90)) if doc_len_samples else 0,
            "p99": int(np.percentile(doc_len_samples, 99)) if doc_len_samples else 0,
        },
        "total_tokenize_seconds": round(time.time() - t_tok, 2),
    }
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)
    print("=== DATA AUDIT COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
