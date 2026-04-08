# =============================================================
# config.py — API keys, model names, pipeline parameters
# =============================================================

import os

# ── API Keys ─────────────────────────────────────────────────
GROQ_API_KEY   = os.getenv("GROQ_API_KEY",   "your_groq_api_key_here")
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "your_serper_api_key_here")

# ── Models ───────────────────────────────────────────────────
MODELS = {
    "agent1_clarifier" : "llama-3.3-70b-versatile",
    "agent2_rag"       : "moonshotai/kimi-k2-instruct",
    "agent3_scanner"   : "qwen/qwen3-32b",
    "agent4_fusion"    : "meta/llama-4-maverick-17b-128e-instruct",
    "agent5_optimizer" : "meta-llama/llama-4-scout-17b-16e-instruct",
}

# ── Embedding & Retrieval ─────────────────────────────────────
EMBED_MODEL_NAME  = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
RERANKER_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COLLECTION_NAME   = "medical_knowledge"
QDRANT_PATH       = "./data/qdrant_db"

CHUNK_SIZE        = 400
CHUNK_OVERLAP     = 50
MIN_CHUNK_WORDS   = 15
TOP_K_RETRIEVAL   = 10
TOP_K_RERANK      = 8

# ── Pipeline parameters ───────────────────────────────────────
CONFIDENCE_THRESHOLD   = 0.75
MAX_FEEDBACK_ITERATIONS = 3
TEMPERATURE_REASONING  = 0.0
TEMPERATURE_OPTIMIZER  = 0.1
RANDOM_SEED            = 42

# ── Rate limit controls ───────────────────────────────────────
INTER_CALL_SLEEP   = 10     # seconds between every API call
BURST_PAUSE_EVERY  = 5      # questions
BURST_PAUSE_SLEEP  = 90     # seconds

# ── Relevance matrix (novelty) ────────────────────────────────
RELEVANCE = {
    "rag": {
        "diagnosis"    : 1.0,
        "pharmacology" : 0.9,
        "anatomy"      : 0.9,
        "ethics"       : 0.4,
        "statistics"   : 0.7,
        "general"      : 0.8,
    },
    "web": {
        "diagnosis"    : 0.7,
        "pharmacology" : 0.8,
        "anatomy"      : 0.6,
        "ethics"       : 0.9,
        "statistics"   : 0.8,
        "general"      : 0.75,
    },
}

# ── Evaluation ────────────────────────────────────────────────
EVAL_SAMPLE_SIZE = 50
MEDQA_TEST_PATH  = "./data/medqa_test.jsonl"
RESULTS_CSV      = "./results/novelty_results_final.csv"
