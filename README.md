# AI Evaluation Suite

A local-first evaluation suite for an LLM/RAG system. It scores answers for
relevancy, faithfulness, retrieval quality, and hallucination, and turns the
scores into a single pass/fail quality gate.

Built with Python 3.12, [DeepEval](https://github.com/confident-ai/deepeval), and
local [Ollama](https://ollama.com) models (no API keys, no cloud cost).

## Overview

LLM output is not deterministic, so it can't be tested with string equality.
Instead you measure qualities of the output on a 0-1 scale and check them against
thresholds. This project does that for a small RAG pipeline. The RAG is
intentionally minimal; it exists only to give the evaluation layer something
realistic to test.

## Architecture

```
            ┌──────────────────────────────────────────────┐
            │                EVALUATION SUITE               │
            │                                               │
  ┌─────────┴─────────┐                                     │
  │ SYSTEM UNDER TEST  │   minimal RAG (src/)                │
  │ ingest -> chunk -> │   produces (answer + retrieved      │
  │ embed -> retrieve  │   context) for each question        │
  │ -> generate        │                                     │
  └─────────┬─────────┘                                      │
            │ RAGResult                                       │
            ▼                                                 │
  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐      │
  │ TEST DATASET  │-> │ METRICS       │->│ QUALITY GATE  │      │
  │ questions +   │  │ (DeepEval +   │  │ thresholds +  │       │
  │ ground truth  │  │ local judge)  │  │ pass/fail     │       │
  └──────────────┘   └──────────────┘   └──────┬───────┘      │
                                               │              │
                                               ▼              │
                                        ┌──────────────┐      │
                                        │ REPORTS       │      │
                                        │ JSON CSV      │      │
                                        │ MD HTML       │      │
                                        └──────────────┘      │
            └──────────────────────────────────────────────┘
```

- Generator (`llama3.2`) answers questions.
- Judge (`llama3.2`) scores answers using the LLM-as-judge approach.
- Embeddings use `nomic-embed-text`.

## Project structure

```
.
├── src/                  # minimal RAG (the system under test)
│   ├── ingestion.py      #   load documents
│   ├── chunking.py       #   split into overlapping passages
│   ├── embeddings.py     #   embed via Ollama
│   ├── vector_store.py   #   cosine-similarity retrieval (NumPy)
│   ├── generation.py     #   grounded answer generation
│   ├── rag_pipeline.py   #   orchestrator
│   └── config.py         #   settings from .env
├── knowledge_base/       # source documents
├── datasets/             # test_cases.json (questions + ground truth)
├── evaluation/           # the evaluation harness
│   ├── dataset.py        #   load test cases
│   ├── judge.py          #   local LLM-as-judge
│   ├── metrics.py        #   the core RAG metrics
│   ├── hallucination.py  #   refusal / non-fabrication checks
│   ├── quality_gate.py   #   aggregate scores into pass/fail
│   └── reporting.py      #   render reports
├── configs/
│   └── thresholds.toml   # gate thresholds
├── reports/              # generated reports (gitignored)
├── scripts/              # command-line entry points
└── tests/
```

## Setup

Install Python 3.12, [Ollama](https://ollama.com/download), and Git first.

```bash
# 1. clone
git clone <your-repo-url> ai-evaluation-suite
cd ai-evaluation-suite

# 2. pull the models (Ollama must be running)
ollama pull llama3.2
ollama pull nomic-embed-text

# 3. python environment
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env

# 4. verify
python scripts/check_environment.py
python scripts/validate_dataset.py
```

## Usage

```bash
# run everything and write reports to reports/
python scripts/generate_reports.py

# quick run on a subset
python scripts/generate_reports.py --limit 3

# open the HTML report
open reports/report.html           # Linux: xdg-open, Windows: start
```

If you skip activating the venv, prefix commands with `.venv/bin/python`.

| Command | Description |
| --- | --- |
| `scripts/check_environment.py` | Check Python, packages, and Ollama models |
| `scripts/validate_dataset.py` | Validate the dataset against the knowledge base |
| `scripts/smoke_test_rag.py` | Run the RAG on a few questions |
| `scripts/run_eval.py [--limit N]` | Score answerable cases on the core metrics |
| `scripts/run_hallucination.py` | Run the negative/trap cases |
| `scripts/quality_gate.py [--limit N]` | Apply the gate (exit 0 pass / 1 fail) |
| `scripts/generate_reports.py [--limit N]` | Run everything and write all reports |

## Metrics

| Metric | Reads | Catches |
| --- | --- | --- |
| Answer Relevancy | question, answer | off-topic or evasive answers |
| Faithfulness | answer, retrieved context | unsupported claims (hallucination) |
| Contextual Precision | question, retrieved context, expected | noisy retrieval |
| Contextual Recall | retrieved context, expected | missing information |
| Non-Fabrication | question, answer | inventing an answer instead of refusing |

Low recall points at the retriever; low faithfulness with good recall points at
the generator.

## Quality gate

Thresholds live in `configs/thresholds.toml` so they can be changed without
touching code. Faithfulness gets the strictest bar since it guards against
hallucination; the others are more lenient because a small local judge is noisier.

```toml
[metric_thresholds]
Faithfulness        = 0.7
AnswerRelevancy     = 0.5
ContextualPrecision = 0.6
ContextualRecall    = 0.5

[gate]
min_case_pass_rate           = 0.6
require_all_negatives_refuse = true
```

The gate returns exit code 0 or 1, which a CI pipeline can use to block a change.

## Example output

```
QUALITY GATE
Metric means (answerable cases):
  AnswerRelevancy      0.77
  Faithfulness         0.83
  ContextualPrecision  1.00
  ContextualRecall     0.67
Case pass rate     : 67%
Negative refusal   : 100%
GATE: PASS
```

Reports are written to `reports/` as `report.html`, `report.md`, `report.json`,
and `report.csv`.

## Notes

- The judge model sets the accuracy ceiling. Scores from a small local judge are
  noisy, so thresholds are set per metric and the gate aggregates instead of
  requiring every metric to pass.
- Negative/refusal cases are decided by a rule-based check, not the LLM judge.
- The RAG never receives the expected answer, and the gate is a pure function, so
  it can be unit-tested without any model calls.

## Possible improvements

- Add CI to run the gate on every push and publish the reports.
- Replace the in-memory store with a vector database to scale the knowledge base.
- Track metric scores over time.
- Use a stronger judge for more reliable scores.
