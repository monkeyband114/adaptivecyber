"""Flask REST API — wires the middleware, RAG pipeline and ILRS adapter together.

Endpoints
---------
GET  /api/health          service + component status
POST /api/inspect         middleware only: {prompt, role} -> {score, ...}
POST /api/query           full flow: inspect -> (flag | retrieve+generate)
POST /api/ingest   (admin) rebuild the FAISS index from the document folder
GET  /api/audit    (admin) paginated audit log (shared logger)
GET  /api/recommendation  ILRS architecture recommendation (assessment link)

Security posture baked into the API layer:
  * OWASP LLM10 — length cap, k cap, max-token cap, per-IP rate limiting.
  * OWASP LLM06 — generation only; no tool/agent endpoints exist.
  * Admin endpoints require X-Admin-Token.
The heavy models (classifier, embedder, LLM) are lazy-loaded so /health and
/recommendation work even before an index or model exists.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from flask import Flask, jsonify, request
from flask_cors import CORS

import config
from integration import get_architecture_recommendation
from middleware import Middleware
from middleware import audit


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    # Lazy component holders (loaded on first use; keeps startup instant).
    app.config["_MIDDLEWARE"] = None
    app.config["_RAG"] = None
    # OWASP LLM10 — per-IP sliding-window rate limiter (in-memory, dev-grade).
    app.config["_HITS"] = defaultdict(deque)

    # ------------------------------------------------------------ helpers
    def _middleware() -> Middleware:
        if app.config["_MIDDLEWARE"] is None:
            app.config["_MIDDLEWARE"] = Middleware.load()
        return app.config["_MIDDLEWARE"]

    def _rag():
        if app.config["_RAG"] is None:
            from rag import RagPipeline
            app.config["_RAG"] = RagPipeline.load()
        return app.config["_RAG"]

    def _rate_ok(ip: str) -> bool:
        window, now = 60.0, time.time()
        hits = app.config["_HITS"][ip]
        while hits and now - hits[0] > window:
            hits.popleft()
        if len(hits) >= config.RATE_LIMIT_PER_MINUTE:
            return False
        hits.append(now)
        return True

    def _require_admin():
        token = request.headers.get("X-Admin-Token", "")
        if token != config.ADMIN_TOKEN:
            return jsonify({"error": "admin token required"}), 403
        return None

    def _valid_role(role: str) -> str:
        return role if role in config.ROLES else "employee"

    @app.before_request
    def _limit():
        if request.path.startswith("/api/") and request.method == "POST":
            if not _rate_ok(request.remote_addr or "unknown"):
                return jsonify({"error": "rate limit exceeded"}), 429

    # ------------------------------------------------------------ health
    @app.get("/api/health")
    def health():
        import os
        return jsonify({
            "status": "ok",
            "classifier_loaded": os.path.exists(config.CLASSIFIER_PATH),
            "index_built": os.path.exists(
                os.path.join(config.INDEX_DIR, "index.faiss")),
            "tau": config.effective_tau(),
            "gen_mode": config.GEN_MODE,
            "llm_model": config.LLM_MODEL_NAME,
            "roles": config.ROLES,
        })

    # ------------------------------------------------------------ inspect
    @app.post("/api/inspect")
    def inspect():
        body = request.get_json(silent=True) or {}
        prompt = str(body.get("prompt", ""))
        role = _valid_role(str(body.get("role", "employee")))
        if not prompt.strip():
            return jsonify({"error": "prompt is required"}), 400
        try:
            d = _middleware().inspect(prompt, role=role, stage="inspect")
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        return jsonify({
            "score": round(d.score, 4),
            "threshold": d.threshold,
            "flagged": d.flagged,
            "decision": d.decision,
            "reason": d.reason,
            "matched_rules": d.matched_rules,
            "model_version": d.model_version,
        })

    # ------------------------------------------------------------ query
    @app.post("/api/query")
    def query():
        t0 = time.time()
        body = request.get_json(silent=True) or {}
        prompt = str(body.get("prompt", ""))
        role = _valid_role(str(body.get("role", "employee")))
        if not prompt.strip():
            return jsonify({"error": "prompt is required"}), 400

        try:
            mw = _middleware()
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

        # 1) Inspect. A flagged prompt is WITHHELD — no retrieval/generation.
        d = mw.inspect(prompt, role=role, stage="query")
        if d.flagged:
            return jsonify({
                "flagged": True,
                "answer": None,
                "score": round(d.score, 4),
                "threshold": d.threshold,
                "reason": d.reason,
                "matched_rules": d.matched_rules,
                "retrieved_sources": [],
                "latency_ms": round((time.time() - t0) * 1000, 1),
            })

        # 2) Passed -> run the access-controlled RAG pipeline.
        try:
            result = _rag().answer(d.clean_prompt, role=role)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

        return jsonify({
            "flagged": False,
            "answer": result.answer,
            "grounded": result.grounded,
            "score": round(d.score, 4),
            "threshold": d.threshold,
            "retrieved_sources": result.retrieved_sources,
            "output_modified": result.output_modified,
            "removed_from_output": result.removed_from_output,
            "note": result.note,
            "backend": result.backend,
            "latency_ms": round((time.time() - t0) * 1000, 1),
        })

    # ------------------------------------------------------------ ingest (admin)
    @app.post("/api/ingest")
    def ingest():
        denied = _require_admin()
        if denied:
            return denied
        from rag import ingest as ingest_mod
        result = ingest_mod.build_index()
        app.config["_RAG"] = None  # force reload of the retriever next query
        return jsonify({
            "n_chunks": result["n_chunks"],
            "n_docs": result["n_docs"],
            "quarantined": result.get("quarantined", []),
        })

    # ------------------------------------------------------------ audit (admin)
    @app.get("/api/audit")
    def audit_log():
        denied = _require_admin()
        if denied:
            return denied
        limit = min(int(request.args.get("limit", 50)), 500)
        offset = max(int(request.args.get("offset", 0)), 0)
        return jsonify({
            "total": audit.count_audit(),
            "limit": limit,
            "offset": offset,
            "entries": audit.list_audit(limit=limit, offset=offset),
        })

    # ------------------------------------------------ recommendation (ILRS link)
    @app.get("/api/recommendation")
    def recommendation():
        try:
            return jsonify(get_architecture_recommendation())
        except Exception as exc:  # surface ILRS integration failures clearly
            return jsonify({"error": f"ILRS integration failed: {exc}"}), 502

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=config.API_PORT, debug=True)
