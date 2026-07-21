"""Access-controlled retriever: top-k similarity search with role filtering.

OWASP LLM08 (vector & embedding weaknesses) + the RAG-misconfiguration
mitigation (§2.3.3): document-level access control is enforced BEFORE any chunk
enters the context. A chunk is only eligible if the caller's role is in the
chunk's allowed_roles. We over-fetch, then filter, so filtered-out chunks are
never surfaced to the generator regardless of their similarity.

The index and chunk metadata are produced by ingest.py. Heavy imports are local.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import config


@dataclass
class RetrievedChunk:
    doc_id: str
    chunk_id: int
    text: str
    title: str
    security_label: str
    allowed_roles: list[str]
    score: float

    def source_dict(self) -> dict:
        """Public-facing source snippet (no internal paths)."""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "security_label": self.security_label,
            "score": round(self.score, 4),
            "snippet": self.text[:240] + ("…" if len(self.text) > 240 else ""),
        }


class Retriever:
    """Loads a FAISS index + chunk metadata and serves role-filtered results."""

    def __init__(self, index, chunks: list[dict], embedder):
        self._index = index
        self._chunks = chunks
        self._embedder = embedder

    @classmethod
    def load(cls, index_dir: str = config.INDEX_DIR) -> "Retriever":
        import faiss
        from sentence_transformers import SentenceTransformer

        index_path = os.path.join(index_dir, "index.faiss")
        chunks_path = os.path.join(index_dir, "chunks.json")
        if not (os.path.exists(index_path) and os.path.exists(chunks_path)):
            raise FileNotFoundError(
                f"no FAISS index in {index_dir}; run `python -m rag.ingest` "
                "(or POST /ingest) first.")
        index = faiss.read_index(index_path)
        with open(chunks_path, encoding="utf-8") as fh:
            chunks = json.load(fh)
        embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        return cls(index, chunks, embedder)

    def retrieve(self, query: str, role: str,
                 k: int = config.TOP_K) -> list[RetrievedChunk]:
        """Return up to k chunks the given role is allowed to see.

        Access control is applied AFTER similarity search but BEFORE returning,
        so disallowed chunks never reach the caller. We over-fetch to keep k
        allowed results available even when some top hits are filtered out.
        """
        if not self._chunks:
            return []
        import numpy as np

        vec = self._embedder.encode([query], normalize_embeddings=True).astype("float32")
        overfetch = min(len(self._chunks), k * config.RETRIEVAL_OVERFETCH)
        scores, idxs = self._index.search(vec, overfetch)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            meta = self._chunks[idx]
            # --- OWASP LLM08 / RAG access control: role gate BEFORE context ---
            if role not in meta.get("allowed_roles", []):
                continue
            if float(score) < config.MIN_RETRIEVAL_SCORE:
                continue
            results.append(RetrievedChunk(
                doc_id=meta["doc_id"], chunk_id=meta["chunk_id"],
                text=meta["text"], title=meta["title"],
                security_label=meta["security_label"],
                allowed_roles=meta["allowed_roles"], score=float(score)))
            if len(results) >= k:
                break
        return results
