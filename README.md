# Retrieval-Augmented Multi-Agent Clinical Decision Support System

> **SASTRA Deemed University — School of Computing**
> Major Project | Multi-Agent LLM-Based CDSS with Adaptive Agent Selection

---

## Project Description

A five-agent LLM pipeline for clinical question answering that integrates:

- **BioBERT** dense retrieval over a 300K-chunk biomedical knowledge base (86 textbooks + MedQA training pairs)
- **Qdrant** vector database with CrossEncoder reranking
- **Five specialized agents** each powered by a dedicated open-source LLM via the Groq API
- **Adaptive feedback loop** that re-queries the knowledge base when confidence is below threshold
- **Novelty: Self-Adaptive Agent Selection** — a cost-minimization framework that dynamically selects the most reliable agent per question using a four-component scoring formula

**Evaluation:** 92% accuracy on a 50-question MedQA US test subset, compared to 90% baseline and 94% base paper (proprietary models).

---

## Project Structure

```
project_root/
├── main.py                  # Entry point
├── pipeline.py              # Baseline + novelty run functions
├── config.py                # API keys, models, parameters
│
├── agents/
│   ├── agent1.py            # Clinical Text Clarifier (NER, query type)
│   ├── agent2.py            # Symptom RAG Analyzer (retrieval + reasoning)
│   ├── agent3.py            # Evidence-Based Scanner (Serper web search)
│   ├── agent4.py            # Clinical Data Fusion (majority vote)
│   └── agent5.py            # Query Optimizer (reformulation)
│
├── rag/
│   ├── retriever.py         # BioBERT embed + Qdrant search + CrossEncoder
│   └── vector_db.py         # Knowledge base builder (run once)
│
├── novelty/
│   ├── agent_selection.py   # Scoring formula + cost minimization
│   └── explain.py           # Per-question decision breakdown printer
│
├── utils/
│   ├── llm_client.py        # Groq API wrapper with retry/rate-limit
│   ├── preprocessing.py     # MedQA loader + stratified sampler
│   └── evaluation.py        # Accuracy, ECE, result saving
│
├── data/                    # Place dataset files here (see data/README.txt)
├── results/                 # Output CSVs saved here
├── requirements.txt
└── .env.example
```

---

## Required API Keys

| Key | Source | Purpose |
|-----|--------|---------|
| `GROQ_API_KEY` | https://console.groq.com | All 5 LLM agents |
| `SERPER_API_KEY` | https://serper.dev | Agent 3 web evidence search |

Both APIs have free tiers sufficient for evaluation runs.

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/your-username/cdss-multiagent.git
cd cdss-multiagent
pip install -r requirements.txt
```

### 2. Set API keys

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY and SERPER_API_KEY
```

Or export directly:

```bash
export GROQ_API_KEY="your_groq_key"
export SERPER_API_KEY="your_serper_key"
```

### 3. Add dataset files

Place the following files in `data/`:

```
data/
├── medqa_test.jsonl      # MedQA US test split (from HuggingFace: bigbio/med_qa)
├── medqa_train.jsonl     # MedQA US train split (for knowledge base)
└── textbooks/            # Medical textbook .txt files
```

MedQA dataset: https://huggingface.co/datasets/bigbio/med_qa

### 4. Build the vector knowledge base (run once)

```bash
python -m rag.vector_db
```

This embeds ~300K chunks using BioBERT and stores them in `data/qdrant_db/`. Takes 15–25 minutes on GPU.

---

## How to Run

### Run novelty pipeline (92% accuracy)

```bash
python main.py --mode novelty --n 50
```

### Run baseline pipeline (90% accuracy)

```bash
python main.py --mode baseline --n 50
```

### Run on a quick 10-question subset

```bash
python main.py --mode novelty --n 10
```

### Custom options

```bash
python main.py --mode novelty --n 50 --seed 42 --out results/my_run.csv
```

---

## Per-Question Output (Novelty Mode)

```
[07/50] Q: A 58-year-old man with hypertension...

  ──────────────────────────────────────────────────────────
  NOVELTY DECISION BREAKDOWN
  ──────────────────────────────────────────────────────────
  Query type detected  : pharmacology

  Component              RAG Agent    Web Agent
  ────────────────── ──────────── ────────────
  Relevance (R)              0.900        0.800
  Confidence (C)             0.850        0.400
  Agreement (A)              1.000        1.000
  Conflict  (F)              0.000        0.000
  ────────────────── ──────────── ────────────
  Score = R+C+A-F            2.7500       2.2000
  Cost  = 1/Score            0.3636       0.4545

  Agent selected       : RAG  (Cost=0.3636 < WEB Cost=0.4545)
  Agreement score      : 0.90
  Adjusted confidence  : 0.803
  Threshold check      : 0.803 >= tau=0.75 → ACCEPTED

  Final answer         : A  |  Gold: A  |  CORRECT
```

---

## Novelty: Self-Adaptive Agent Selection

**Scoring formula:**

```
Score(A) = Relevance(A) + Confidence(A) + Agreement(A) − Conflict(A)
Cost(A)  = 1 / Score(A)
A_selected = argmin_A  Cost(A)
```

**Confidence adjustment:**

```
base_conf = 0.6 × rag_conf + 0.4 × web_conf
C_adj     = min(base_conf × agr_score + bonus + rag_boost, 1.0)
C_adj     = max(C_adj, floor)   # floor = 0.60 if rag_conf > 0.70
```

| Agreement status | Score | Effect |
|---|---|---|
| AGREE | 1.00 | +0.10 bonus if both agents strong |
| NEUTRAL | 0.90 | Soft penalty (web unavailable) |
| DISAGREE | 0.50 | Hard penalty → feedback loop triggered |

---

## Results

| System | Accuracy | Model tier |
|--------|----------|-----------|
| Base paper | 94.0% | Proprietary (paid) |
| Baseline reimplementation | 90.0% | Free-tier open-source |
| **Novelty (ours)** | **92.0%** | Free-tier open-source |

---

## Agent Models (Groq Free Tier)

| Agent | Model |
|-------|-------|
| Agent 1 — Clinical Text Clarifier | Llama-3.3-70B-Versatile |
| Agent 2 — Symptom RAG Analyzer | Kimi-K2-Instruct |
| Agent 3 — Evidence-Based Scanner | Qwen3-32B |
| Agent 4 — Clinical Data Fusion | Llama-4-Maverick-17B |
| Agent 5 — Query Optimizer | Llama-4-Scout-17B |

---

## Infrastructure

- **GPU:** NVIDIA H200 (SASTRA shared server) — for BioBERT embedding
- **Python:** 3.10 in conda environment
- **Vector DB:** Qdrant local (~2.1 GB, ~300K chunks)
- **Embedder:** BioBERT-mnli-snli-scinli-scitail-mednli-stsb (768-D)
- **Reranker:** CrossEncoder/ms-marco-MiniLM-L-6-v2

---

## Citation

If you use this work, please cite the base paper:

```
Shi, J. et al., "An Adaptive Multi-Agent LLM-Based Clinical Decision Support
System Integrating Biomedical RAG and Web Intelligence," IEEE Access, 2025.
```

---

## License

MIT License. For academic use only. Not for clinical deployment.
