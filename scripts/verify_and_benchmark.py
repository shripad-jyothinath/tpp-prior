#!/usr/bin/env python3
"""
verify_and_benchmark.py
=======================
Validates mathematical exactness of all 6 synthetic point-process families via
the Time Rescaling Theorem (KS goodness-of-fit against Exp(1)), benchmarks
corpus generation throughput, and tests PyTorch DataLoader batching.
"""

import os
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from tpp_prior import (
    ALL_FAMILIES,
    EventStreamDataset,
    aggregate_family_calibration,
    collate_event_streams,
    sample_prior_corpus,
    save_corpus_jsonl,
)


def main():
    print("=" * 84)
    print(" TPP-PRIOR: Synthetic Point-Process Program Calibration & Benchmark")
    print("=" * 84)

    t0 = time.perf_counter()
    streams = sample_prior_corpus(
        num_streams=1200,
        seed=2026,
        horizon_range=(35.0, 80.0),
        min_events=20,
        max_events=256,
        min_marks=2,
        max_marks=16,
        log_scale_range=(-2.0, 2.5),
    )
    elapsed = time.perf_counter() - t0
    total_events = sum(len(s) for s in streams)

    print(f"[*] Generated {len(streams):,} multi-scale streams ({total_events:,} events) in {elapsed:.2f}s")
    print(f"[*] Throughput: {len(streams) / elapsed:,.1f} streams/s | {total_events / elapsed:,.0f} events/s\n")

    report = aggregate_family_calibration(streams)

    header = f"{'Process Family':<24} | {'Events':>8} | {'Mean(z)':>7} | {'Std(z)':>7} | {'KS Stat':>8} | {'p-value':>8} | {'QQD':>7} | {'Status'}"
    print(header)
    print("-" * len(header))

    all_passed = True
    for fam in ALL_FAMILIES:
        r = report[fam]
        passed = r["ks_pvalue"] > 0.01 and r["qqd"] < 0.015
        if not passed:
            all_passed = False
        status = "PASS (Exp(1))" if passed else "DRIFT"
        print(
            f"{fam:<24} | "
            f"{int(r['n_events']):>8,} | "
            f"{r['mean_z']:>7.4f} | "
            f"{r['std_z']:>7.4f} | "
            f"{r['ks_stat']:>8.4f} | "
            f"{r['ks_pvalue']:>8.4f} | "
            f"{r['qqd']:>7.4f} | "
            f"{status}"
        )

    print("-" * len(header))

    # Multi-scale & vocabulary diversity check
    scales = [s.time_scale for s in streams]
    dt_all = np.concatenate([s.dt for s in streams])
    marks_card = [s.num_marks for s in streams]
    print("\n[*] Corpus Diversity Summary:")
    print(f"    - Time-scale multipliers : [{min(scales):.4f}, {max(scales):.2f}] (~{np.log10(max(scales)/min(scales)):.1f} orders of magnitude)")
    print(f"    - Observed delta_t span  : [{np.min(dt_all):.2e}, {np.max(dt_all):.2e}] (~{np.log10(np.max(dt_all)/max(np.min(dt_all), 1e-12)):.1f} orders of magnitude)")
    print(f"    - Mark cardinalities K   : min={min(marks_card)}, max={max(marks_card)}")

    # Verify PyTorch DataLoader compatibility
    dataset = EventStreamDataset(streams, max_seq_len=256)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_event_streams)
    batch = next(iter(loader))
    print("\n[*] PyTorch DataLoader Batch Verification:")
    print(f"    - dt tensor shape        : {tuple(batch['dt'].shape)}")
    print(f"    - marks tensor shape     : {tuple(batch['marks'].shape)}")
    print(f"    - mask coverage          : {batch['mask'].float().mean().item() * 100:.1f}%")
    print(f"    - num_marks in batch     : {batch['num_marks'][:8].tolist()} ...")

    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    shard_path = os.path.join(results_dir, "sample_prior_corpus.jsonl")
    save_corpus_jsonl(streams[:60], shard_path)
    print(f"\n[+] Saved harmonized 60-stream sample shard to: {shard_path}")

    if not all_passed:
        print("\n[!] Warning: One or more process families failed strict KS threshold!")
        sys.exit(1)
    print("[+] All 6 synthetic point-process generators mathematically verified against Exp(1).")


if __name__ == "__main__":
    main()
