"""Ingestion: load internal docs -> validate -> chunk -> embed -> FAISS index.

Security controls implemented here:
  * OWASP LLM04 (data & model poisoning): every document is validated before
    indexing. Documents that fail validation are QUARANTINED (moved aside) and
    never embedded. A SHA-256 integrity manifest of the indexed corpus is
    written so tampering is detectable.
  * OWASP LLM08 (vector & embedding weaknesses): each chunk carries its
    security_label and allowed_roles metadata, which the retriever enforces.
    Documents are validated before embedding.

Front-matter expected at the top of each .md/.txt document:
    ---
    title: ...
    security_label: internal | confidential | public
    allowed_roles: role1, role2, ...
    ---
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass

import config

_VALID_LABELS = {"public", "internal", "confidential"}


@dataclass
class Chunk:
    """One embedded chunk plus the metadata the retriever filters on."""

    doc_id: str
    chunk_id: int
    text: str
    title: str
    security_label: str
    allowed_roles: list[str]
    source_path: str


# --------------------------------------------------------------------------- #
# Parsing + validation (OWASP LLM04)
# --------------------------------------------------------------------------- #

def _parse_front_matter(raw: str) -> tuple[dict, str]:
    """Split '--- ... ---' front-matter from the body. Returns (meta, body)."""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta: dict[str, object] = {}
    for line in parts[1].strip().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if key == "allowed_roles":
            meta[key] = [r.strip() for r in value.split(",") if r.strip()]
        else:
            meta[key] = value
    return meta, parts[2].strip()


def validate_document(meta: dict, body: str, path: str) -> list[str]:
    """Return a list of validation errors (empty = valid). OWASP LLM04."""
    errors = []
    label = str(meta.get("security_label", "")).lower()
    if label not in _VALID_LABELS:
        errors.append(f"security_label {label!r} not in {_VALID_LABELS}")
    roles = meta.get("allowed_roles")
    if not isinstance(roles, list) or not roles:
        errors.append("allowed_roles missing or empty")
    else:
        unknown = [r for r in roles if r not in config.ROLES]
        if unknown:
            errors.append(f"allowed_roles has unknown roles {unknown}")
    if not body.strip():
        errors.append("empty document body")
    if len(body) > 200_000:
        errors.append("document too large (possible poisoning payload)")
    return errors


def _quarantine(path: str, errors: list[str]) -> None:
    os.makedirs(config.QUARANTINE_DIR, exist_ok=True)
    dest = os.path.join(config.QUARANTINE_DIR, os.path.basename(path))
    shutil.copy2(path, dest)
    with open(dest + ".reason.txt", "w", encoding="utf-8") as fh:
        fh.write("Quarantined — failed validation (OWASP LLM04):\n")
        fh.write("\n".join(errors) + "\n")


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

def chunk_text(text: str, size: int = config.CHUNK_SIZE_CHARS,
               overlap: int = config.CHUNK_OVERLAP_CHARS) -> list[str]:
    """Character-window chunking with overlap. Small + deterministic."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def load_and_chunk(docs_dir: str = config.DOCS_DIR) -> tuple[list[Chunk], list[dict]]:
    """Load, validate and chunk every document. Returns (chunks, manifest_rows).

    Invalid documents are quarantined and excluded (OWASP LLM04).
    """
    chunks: list[Chunk] = []
    manifest: list[dict] = []
    if not os.path.isdir(docs_dir):
        return chunks, manifest

    for name in sorted(os.listdir(docs_dir)):
        if not name.endswith((".md", ".txt")):
            continue
        path = os.path.join(docs_dir, name)
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
        meta, body = _parse_front_matter(raw)
        errors = validate_document(meta, body, path)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if errors:
            _quarantine(path, errors)
            manifest.append({"doc_id": name, "sha256": digest,
                             "indexed": False, "errors": errors})
            continue

        pieces = chunk_text(body)
        for i, piece in enumerate(pieces):
            chunks.append(Chunk(
                doc_id=name, chunk_id=i, text=piece,
                title=str(meta.get("title", name)),
                security_label=str(meta.get("security_label")).lower(),
                allowed_roles=list(meta.get("allowed_roles", [])),
                source_path=path))
        manifest.append({"doc_id": name, "sha256": digest, "indexed": True,
                         "chunks": len(pieces),
                         "security_label": str(meta.get("security_label")).lower(),
                         "allowed_roles": list(meta.get("allowed_roles", []))})
    return chunks, manifest


# --------------------------------------------------------------------------- #
# Embedding + FAISS index build
# --------------------------------------------------------------------------- #

def build_index(docs_dir: str = config.DOCS_DIR,
                index_dir: str = config.INDEX_DIR) -> dict:
    """Embed chunks and persist a FAISS index + chunk metadata + manifest.

    Heavy imports (sentence-transformers, faiss) are local so the rest of
    secure-rag imports without pulling in torch.
    """
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks, manifest = load_and_chunk(docs_dir)
    os.makedirs(index_dir, exist_ok=True)

    if not chunks:
        # Persist an empty manifest so the state is explicit and auditable.
        _write_manifest(manifest, index_dir, dim=0, n_chunks=0)
        return {"n_chunks": 0, "n_docs": len(manifest), "manifest": manifest}

    embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    texts = [c.text for c in chunks]
    vectors = embedder.encode(texts, normalize_embeddings=True,
                              show_progress_bar=False).astype("float32")

    # Cosine similarity via inner product on L2-normalised vectors.
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, os.path.join(index_dir, "index.faiss"))
    meta_rows = [asdict(c) for c in chunks]
    with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as fh:
        json.dump(meta_rows, fh, indent=2)
    _write_manifest(manifest, index_dir, dim=dim, n_chunks=len(chunks))

    return {"n_chunks": len(chunks), "n_docs": len(manifest),
            "quarantined": [m["doc_id"] for m in manifest if not m["indexed"]],
            "manifest": manifest}


def _write_manifest(manifest: list[dict], index_dir: str, dim: int,
                    n_chunks: int) -> None:
    payload = {
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "dim": dim,
        "n_chunks": n_chunks,
        "documents": manifest,
    }
    with open(os.path.join(index_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def main() -> None:
    result = build_index()
    print(f"[ingest] indexed {result['n_chunks']} chunks from "
          f"{result['n_docs']} documents -> {config.INDEX_DIR}")
    if result.get("quarantined"):
        print(f"[ingest] quarantined (LLM04): {result['quarantined']}")


if __name__ == "__main__":
    main()
