"""
backend/api.py
--------------
FastAPI application exposing MedRAG capabilities via REST API.

Endpoints:
  POST /upload        — ingest a text or PDF file
  POST /upload-text   — ingest raw text directly
  POST /query         — ask a question against ingested documents
  GET  /stats         — index statistics
  POST /reset         — clear all ingested documents
  POST /drug-check    — standalone drug interaction check on any text
  GET  /health        — health check

Run with:
  uvicorn backend.api:app --reload --port 8000
"""

import sys
import os
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile

from backend.rag_engine import (
    ingest_text, ingest_file, query, get_index_stats, reset_index
)
from backend.drug_checker import check_interactions_in_text

app = FastAPI(
    title="MedRAG API",
    description="Clinical Document Intelligence — RAG + Drug Interaction Detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ──────────────────────────────────────────────────

class TextIngestRequest(BaseModel):
    text: str
    source_name: str = "pasted_text"


class QueryRequest(BaseModel):
    question: str


class DrugCheckRequest(BaseModel):
    text: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "MedRAG"}


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a PDF or TXT clinical document for ingestion."""
    allowed = {".pdf", ".txt"}
    suffix  = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"File type {suffix} not supported. Use .pdf or .txt")

    # Write to temp file for processing
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        n_chunks = ingest_file(tmp_path)
        # Rename in store to original filename
        return {
            "status":   "success",
            "filename": file.filename,
            "chunks":   n_chunks,
            "message":  f"Ingested {n_chunks} chunks from {file.filename}",
        }
    finally:
        os.unlink(tmp_path)


@app.post("/upload-text")
def upload_text(req: TextIngestRequest):
    """Ingest raw text directly (useful for testing)."""
    if not req.text.strip():
        raise HTTPException(400, "Text cannot be empty.")
    n_chunks = ingest_text(req.text, req.source_name)
    return {
        "status":  "success",
        "source":  req.source_name,
        "chunks":  n_chunks,
        "message": f"Ingested {n_chunks} chunks.",
    }


@app.post("/query")
def ask_question(req: QueryRequest):
    """
    Ask a clinical question against all ingested documents.
    Returns LLM answer + source citations + drug interaction alerts.
    """
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    result = query(req.question)
    return {
        "question":    req.question,
        "answer":      result["answer"],
        "sources":     result["sources"],
        "drug_alerts": result["drug_alerts"],
        "chunks_used": len(result["retrieved_chunks"]),
    }


@app.get("/stats")
def index_stats():
    """Return statistics about the current document index."""
    return get_index_stats()


@app.post("/reset")
def reset():
    """Clear all ingested documents and reset the index."""
    reset_index()
    return {"status": "success", "message": "Index cleared."}


@app.post("/drug-check")
def drug_check(req: DrugCheckRequest):
    """
    Standalone endpoint: detect drug interactions in any block of text.
    Does not require documents to be uploaded first.
    """
    if not req.text.strip():
        raise HTTPException(400, "Text cannot be empty.")
    alerts = check_interactions_in_text(req.text)
    return {
        "alerts":      alerts,
        "alert_count": len(alerts),
        "high_count":  sum(1 for a in alerts if a["severity"] == "HIGH"),
    }
