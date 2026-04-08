# =============================================================
# pipeline.py — Core pipeline: baseline + novelty run functions
# =============================================================

import time
from agents import agent1_clarify, agent2_rag, agent3_scan, agent5_optimize
from agents.agent4 import agent4_fuse
from rag import retrieve_passages
from novelty import adaptive_agent_selection, explain_decision
from config import (CONFIDENCE_THRESHOLD, MAX_FEEDBACK_ITERATIONS,
                    BURST_PAUSE_EVERY, BURST_PAUSE_SLEEP)


# ── Baseline pipeline ─────────────────────────────────────────

def run_baseline(record: dict, verbose: bool = True) -> dict:
    question   = record["question"]
    options    = record["options"]
    answer_idx = record["answer_idx"]
    valid      = list(options.keys())

    if verbose:
        print(f"  Q: {question[:65]}...")

    clarified = agent1_clarify(question, options)
    context   = retrieve_passages(question, clarified)
    rag_result = agent2_rag(question, options, context)
    scan_result = agent3_scan(clarified, rag_result)
    final, conf = agent4_fuse(question, options, rag_result, scan_result)

    iteration = 1
    while conf < CONFIDENCE_THRESHOLD and iteration <= MAX_FEEDBACK_ITERATIONS:
        if verbose:
            print(f"    Low conf ({conf:.2f}) → iter {iteration}")
        opt = agent5_optimize(question, options, final, conf, iteration)
        new_q = opt.get("new_query", question[:150])
        extra_ctx = retrieve_passages(new_q, clarified)
        merged_ctx = list({p for p in context + extra_ctx})[:10]
        rag_result  = agent2_rag(question, options, merged_ctx)
        scan_result = agent3_scan(clarified, rag_result)
        final, conf = agent4_fuse(question, options, rag_result, scan_result)
        iteration  += 1

    if not final or final not in valid:
        final = (rag_result.get("ranked_options") or [valid[0]])[0]

    correct = (final == answer_idx)
    status  = "[+]" if correct else "[-]"
    if verbose:
        print(f"  {status} Predicted={final}  Gold={answer_idx}  Conf={conf:.2f}")

    return {
        "question"  : question[:80],
        "predicted" : final,
        "gold"      : answer_idx,
        "correct"   : correct,
        "confidence": conf,
        "query_type": clarified.get("query_type", "general"),
        "iterations": iteration - 1,
    }


# ── Novelty pipeline ──────────────────────────────────────────

def run_novelty(record: dict, verbose: bool = True) -> dict:
    question   = record["question"]
    options    = record["options"]
    answer_idx = record["answer_idx"]
    valid      = list(options.keys())

    if verbose:
        print(f"  Q: {question[:65]}...")

    clarified   = agent1_clarify(question, options)
    context     = retrieve_passages(question, clarified)
    rag_result  = agent2_rag(question, options, context)
    scan_result = agent3_scan(clarified, rag_result)
    query_type  = clarified.get("query_type", "general")

    fusion = adaptive_agent_selection(
        question, options, rag_result, scan_result, query_type
    )
    final = fusion["final_answer"]
    conf  = fusion["confidence"]

    if verbose:
        explain_decision(fusion, answer_idx, iteration=1)

    iteration = 1
    while conf < CONFIDENCE_THRESHOLD and iteration <= MAX_FEEDBACK_ITERATIONS:
        if verbose:
            print(f"    Low conf ({conf:.2f}) → iter {iteration}")
        opt = agent5_optimize(question, options, final, conf, iteration)
        new_q = opt.get("new_query", question[:150])
        extra_ctx   = retrieve_passages(new_q, clarified)
        merged_ctx  = list({p for p in context + extra_ctx})[:10]
        rag_result  = agent2_rag(question, options, merged_ctx)
        scan_result = agent3_scan(clarified, rag_result)
        fusion = adaptive_agent_selection(
            question, options, rag_result, scan_result, query_type
        )
        final = fusion["final_answer"]
        conf  = fusion["confidence"]
        if not final or final not in valid:
            final = (rag_result.get("ranked_options") or [valid[0]])[0]
        iteration += 1

    correct = (final == answer_idx)
    status  = "[+]" if correct else "[-]"
    if verbose:
        print(f"  {status} Predicted={final}  Gold={answer_idx}  Conf={conf:.2f}")

    return {
        "question"        : question[:80],
        "predicted"       : final,
        "gold"            : answer_idx,
        "correct"         : correct,
        "confidence"      : conf,
        "query_type"      : query_type,
        "selected_agent"  : fusion.get("selected_agent", "rag"),
        "agreement_status": fusion.get("agreement_status", "NEUTRAL"),
        "rag_score"       : fusion.get("rag_score", {}).get("score", 0),
        "web_score"       : fusion.get("web_score", {}).get("score", 0),
        "iterations"      : iteration - 1,
    }


# ── Batch runner ──────────────────────────────────────────────

def run_evaluation(sample: list[dict], mode: str = "novelty",
                   verbose: bool = True) -> list[dict]:
    run_fn  = run_novelty if mode == "novelty" else run_baseline
    results = []
    correct = 0

    for i, record in enumerate(sample):
        if i > 0 and i % BURST_PAUSE_EVERY == 0:
            print(f"\n  [90s burst pause at Q{i+1}...]\n")
            time.sleep(BURST_PAUSE_SLEEP)

        print(f"\n[{i+1:02d}/{len(sample)}]", end=" ")
        try:
            res = run_fn(record, verbose=verbose)
            results.append(res)
            if res["correct"]:
                correct += 1
            acc = correct / len(results) * 100
            print(f"  Running: {correct}/{len(results)} = {acc:.1f}%")
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "question" : record["question"][:80],
                "predicted": "?",
                "gold"     : record["answer_idx"],
                "correct"  : False,
                "confidence": 0.0,
                "query_type": "general",
                "selected_agent": "error",
                "agreement_status": "ERROR",
                "iterations": 0,
            })

    return results
