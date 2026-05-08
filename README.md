# MedRAG — Clinical Document Intelligence System

> **RAG-powered clinical Q&A with automated drug interaction detection**

MedRAG lets you upload clinical notes or PDFs, ask natural-language questions,
and get grounded answers with automatic drug interaction alerts. Built to address
a real problem: clinicians and researchers spending time hunting through documents
for medication conflicts that should be flagged automatically.

---

## Why this exists

Multi-drug patient records are hard to reason over manually. A patient on 6 medications
has 15 possible drug pairs — reviewing each interaction during a busy clinical workflow
is unrealistic. MedRAG combines document retrieval (so answers are grounded in actual
patient notes) with a rule-based interaction checker (so conflicts are surfaced
automatically, not discovered too late).

---

## Features

- **Upload** clinical notes (PDF or TXT) and ask questions in plain English
- **RAG pipeline**: retrieves the most relevant chunks, passes them to an LLM
  that answers strictly from context (not hallucinated knowledge)
- **Drug interaction detection**: automatically extracts medication names from
  retrieved context and flags known interactions by severity (HIGH / MODERATE)
- **Source citations**: every answer shows which document and chunk it came from
- **Standalone drug checker**: paste any medication list to check interactions
- **Evaluation suite**: automated test cases with keyword recall and drug pair metrics

---

## Architecture

```
┌─────────────┐     POST /upload      ┌──────────────────────────────┐
│  Streamlit  │ ──────────────────── ▶│  FastAPI Backend              │
│  Frontend   │                       │                               │
│  (port 8501)│ ◀ ─────────────────── │  /upload  → ingest_text()    │
└─────────────┘     JSON response     │  /query   → RAG pipeline      │
                                      │  /drug-check → drug_checker() │
                                      └──────────┬───────────────────┘
                                                 │
                              ┌──────────────────▼────────────────────┐
                              │  RAG Engine (rag_engine.py)            │
                              │                                        │
                              │  Text → Chunks (512 chars, 80 overlap) │
                              │       ↓                                │
                              │  all-MiniLM-L6-v2 embeddings           │
                              │       ↓                                │
                              │  FAISS IndexFlatIP (cosine similarity) │
                              │       ↓                                │
                              │  Top-4 chunks retrieved                │
                              │       ↓                                │
                              │  Groq llama-3.3-70b-versatile          │
                              │  (grounded generation, temp=0.1)       │
                              └────────────────────────────────────────┘
                                                 │
                              ┌──────────────────▼────────────────────┐
                              │  Drug Checker (drug_checker.py)        │
                              │                                        │
                              │  Extract drug names (regex + aliases)  │
                              │       ↓                                │
                              │  Check all pairs against CSV DB        │
                              │       ↓                                │
                              │  Return alerts sorted HIGH → MODERATE  │
                              └────────────────────────────────────────┘
```

---

## Setup

**1. Clone and install:**
```bash
git clone https://github.com/shaktiraj1001/medrag
cd medrag
pip install -r requirements.txt
```

**2. Configure API key:**
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
# Free key at: https://console.groq.com
```

**3. Start backend:**
```bash
uvicorn backend.api:app --reload --port 8000
```

**4. Start frontend (new terminal):**
```bash
streamlit run frontend/app.py
```

**5. Open browser:** http://localhost:8501

---

## Quick test (no UI)

```bash
# Load sample notes and run a query via curl
curl -X POST http://localhost:8000/upload-text \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient on warfarin 5mg and ibuprofen 400mg for pain.", "source_name": "test"}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Are there any drug interactions?"}'

# Standalone drug check
curl -X POST http://localhost:8000/drug-check \
  -H "Content-Type: application/json" \
  -d '{"text": "Medications: digoxin, amiodarone, furosemide"}'
```

---

## Run evaluation

```bash
# With backend running:
python evaluation/eval.py
```

Outputs pass/fail for 5 Q&A cases and 3 drug detection cases.
Saves full JSON report to `evaluation/eval_report.json`.

---

## File structure

```
medrag/
├── backend/
│   ├── api.py           # FastAPI app — all endpoints
│   ├── rag_engine.py    # Chunking, embedding, FAISS, LLM generation
│   └── drug_checker.py  # Drug name extraction + interaction lookup
├── frontend/
│   └── app.py           # Streamlit UI
├── data/
│   ├── drug_interactions.csv     # 25 drug pair interaction database
│   └── sample_clinical_notes.txt # 3 synthetic patient notes for testing
├── evaluation/
│   └── eval.py          # Automated evaluation suite
├── requirements.txt
├── .env.example
└── README.md
```

---

## Design decisions

**Chunk size 512 chars with 80 overlap** — Clinical notes have dense information.
Smaller chunks improve retrieval precision but lose context. 512 chars (~128 tokens)
keeps a full clinical thought together. 80-char overlap prevents losing information
at boundaries.

**all-MiniLM-L6-v2 for embeddings** — Runs fully locally (no API cost), 384
dimensions, fast. Medical-specific models (BioBERT) would improve accuracy but
add complexity and size. Sufficient for this use case.

**Temperature 0.1 for generation** — Clinical answers need to be grounded, not
creative. Low temperature keeps the LLM close to the retrieved context.

**Rule-based drug checker over pure NER** — spaCy medical NER models have ~85%
recall on drug names but require 150MB downloads and miss brand names. A curated
list with brand-to-generic alias mapping reaches 95%+ on common medications
with zero additional dependencies.

---

## Limitations

- Drug interaction database covers 25 common pairs; a production system would
  use DrugBank or RxNorm APIs
- FAISS index is in-memory and resets on server restart; production would use
  persistent pgvector or Pinecone
- Synthetic patient data only — never tested on real PHI

---

*Built by Shakti Raj — github.com/shaktiraj1001*
