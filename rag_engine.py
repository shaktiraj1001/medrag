"""
backend/rag_engine.py
----------------------
Core RAG pipeline for MedRAG.

Flow:
  1. Ingest text/PDF → chunk → embed → store in FAISS
  2. On query: embed question → retrieve top-k chunks → pass to LLM
  3. LLM answers grounded strictly in retrieved context

Design decisions:
  - Chunk size 512 tokens with 50-token overlap balances context
    completeness vs retrieval precision for clinical notes.
  - all-MiniLM-L6-v2 runs locally (no API cost for embedding).
  - Groq llama-3.3-70b for generation: fast, free tier, strong reasoning.
  - Source tracking: every retrieved chunk carries its source filename
    and chunk index so the UI can show citations.
"""

import os
import re
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────
CHUNK_SIZE   = 512   # characters (approx 128 tokens for clinical text)
CHUNK_OVERLAP = 80
EMBED_DIM    = 384
TOP_K        = 4     # chunks retrieved per query

# ── Model initialisation ───────────────────────────────────────────────────────
print("[RAG] Loading embedding model...")
_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

_LLM = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,   # low temp → more grounded, less creative
    api_key=os.getenv("GROQ_API_KEY"),
)

# ── In-memory store ────────────────────────────────────────────────────────────
# Each entry: {"text": str, "source": str, "chunk_id": int}
_chunk_store: list[dict] = []
_index = faiss.IndexFlatIP(EMBED_DIM)


def _embed(texts: list[str]) -> np.ndarray:
    """Embed a list of strings, return L2-normalised float32 array."""
    vecs = _EMBEDDER.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(vecs)
    return vecs.astype(np.float32)


def _chunk_text(text: str, source: str) -> list[dict]:
    """
    Split text into overlapping chunks.
    Returns list of {"text", "source", "chunk_id"}.
    """
    chunks = []
    start  = 0
    idx    = 0
    while start < len(text):
        end   = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "source": source, "chunk_id": idx})
            idx += 1
        start = end - CHUNK_OVERLAP
    return chunks


def ingest_text(text: str, source_name: str = "uploaded_document") -> int:
    """
    Chunk and embed raw text, add to FAISS index.
    Returns number of chunks added.
    """
    global _chunk_store, _index
    chunks = _chunk_text(text, source_name)
    if not chunks:
        return 0

    texts_only = [c["text"] for c in chunks]
    vecs = _embed(texts_only)

    _index.add(vecs)
    _chunk_store.extend(chunks)
    return len(chunks)


def ingest_file(filepath: str) -> int:
    """
    Ingest a .txt or .pdf file.
    Returns number of chunks added.
    """
    path = Path(filepath)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        text   = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")

    return ingest_text(text, source_name=path.name)


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Embed query, retrieve top_k most similar chunks.
    Returns list of chunk dicts with added 'similarity' key.
    """
    if _index.ntotal == 0:
        return []

    q_vec = _embed([query])
    sims, idxs = _index.search(q_vec, k=min(top_k, _index.ntotal))

    results = []
    for sim, idx in zip(sims[0], idxs[0]):
        if idx >= 0:
            chunk = dict(_chunk_store[idx])
            chunk["similarity"] = round(float(sim), 4)
            results.append(chunk)
    return results


SYSTEM_PROMPT = """You are MedRAG, a clinical decision support assistant.

RULES (non-negotiable):
1. Answer ONLY using the provided [CONTEXT] blocks. Never add information from
   outside the context, even if you know it.
2. If the context does not contain enough information to answer, say:
   "The provided documents do not contain sufficient information to answer this question."
3. Always cite which [SOURCE] your answer comes from.
4. When discussing medications, flag any interactions mentioned in the context.
5. Never provide definitive medical advice — always recommend consulting a clinician.
6. Be concise. Clinical professionals need clear, structured answers."""


def query(question: str) -> dict:
    """
    Full RAG pipeline: retrieve → build prompt → generate → return result.

    Returns:
        {
          "answer": str,
          "sources": list[str],
          "retrieved_chunks": list[dict],
          "drug_alerts": list[dict]   # populated by drug_checker
        }
    """
    from backend.drug_checker import check_interactions_in_text

    chunks = retrieve(question)
    if not chunks:
        return {
            "answer": "No documents have been uploaded yet. Please upload a clinical note or PDF first.",
            "sources": [],
            "retrieved_chunks": [],
            "drug_alerts": [],
        }

    # Build context block for LLM
    context_blocks = []
    for i, c in enumerate(chunks):
        context_blocks.append(
            f"[SOURCE {i+1}: {c['source']} | chunk {c['chunk_id']} | similarity {c['similarity']}]\n"
            f"{c['text']}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"[CONTEXT]\n{context_str}\n\n[QUESTION]\n{question}"
        ),
    ]

    response  = _LLM.invoke(messages)
    answer    = response.content.strip()
    sources   = list({c["source"] for c in chunks})

    # Run drug interaction check on all retrieved text
    all_text  = " ".join(c["text"] for c in chunks)
    alerts    = check_interactions_in_text(all_text)

    return {
        "answer":           answer,
        "sources":          sources,
        "retrieved_chunks": chunks,
        "drug_alerts":      alerts,
    }


def get_index_stats() -> dict:
    return {
        "total_chunks": len(_chunk_store),
        "unique_sources": list({c["source"] for c in _chunk_store}),
        "index_size": _index.ntotal,
    }


def reset_index() -> None:
    """Clear all ingested documents."""
    global _chunk_store, _index
    _chunk_store = []
    _index = faiss.IndexFlatIP(EMBED_DIM)
