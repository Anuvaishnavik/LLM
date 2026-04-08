#!/usr/bin/env python3
# =============================================================
# main.py — Entry point for CDSS pipeline
#
# Usage:
#   python main.py --mode novelty --n 50
#   python main.py --mode baseline --n 50
#   python main.py --mode build_db
# =============================================================

import argparse
import os
import time

from utils.preprocessing import load_medqa, get_eval_sample
from utils.evaluation import print_summary, save_results
from pipeline import run_evaluation
from config import (MEDQA_TEST_PATH, RESULTS_CSV, EVAL_SAMPLE_SIZE,
                    RANDOM_SEED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent RAG Clinical Decision Support System"
    )
    parser.add_argument(
        "--mode",
        choices=["novelty", "baseline", "build_db"],
        default="novelty",
        help="Run mode: novelty pipeline, baseline pipeline, or build vector DB"
    )
    parser.add_argument(
        "--n", type=int, default=EVAL_SAMPLE_SIZE,
        help="Number of questions to evaluate"
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_SEED,
        help="Random seed for sampling"
    )
    parser.add_argument(
        "--data", type=str, default=MEDQA_TEST_PATH,
        help="Path to MedQA test JSONL"
    )
    parser.add_argument(
        "--out", type=str, default=RESULTS_CSV,
        help="Output CSV path"
    )
    parser.add_argument(
        "--verbose", action="store_true", default=True,
        help="Show per-question breakdown"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "build_db":
        print("[main] Building vector database...")
        from rag.vector_db import build_knowledge_base
        build_knowledge_base()
        return

    # ── Load and sample dataset ───────────────────────────────
    if not os.path.exists(args.data):
        print(f"[main] ERROR: Dataset not found at {args.data}")
        print("[main] Place MedQA test JSONL at the path specified by --data")
        return

    records = load_medqa(args.data)
    sample  = get_eval_sample(records, n=args.n, seed=args.seed)
    print(f"[main] Loaded {len(records)} records, sampled {len(sample)}")
    print(f"[main] Mode: {args.mode.upper()}  |  Questions: {len(sample)}")
    print("="*55)

    # ── Run pipeline ──────────────────────────────────────────
    t_start = time.time()
    results = run_evaluation(sample, mode=args.mode, verbose=args.verbose)
    elapsed = time.time() - t_start

    # ── Report ────────────────────────────────────────────────
    print_summary(results)
    save_results(results, args.out)
    print(f"\n[main] Completed in {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()
