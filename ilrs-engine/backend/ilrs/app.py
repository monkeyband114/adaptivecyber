"""Flask REST API for the ILRS engine.

Endpoints
---------
GET  /api/health               service + model status, and the feature schema
POST /api/score                score a config (+ optional weights); no persist
GET  /api/weights              read the default weight profile (normalised)
PUT  /api/weights              update the default weight profile
POST /api/assessments          score AND persist an assessment
GET  /api/assessments          list persisted assessments (newest first)
GET  /api/assessments/<id>     fetch one persisted assessment

The trained model is loaded once at startup into a ScoringService. The default
weight profile lives in the DB and is used whenever a request omits weights.
"""

from __future__ import annotations

import json
import os

from flask import Flask, jsonify, request
from flask_cors import CORS

from .db import (
    Assessment,
    WeightProfile,
    get_sessionmaker,
    init_db,
    make_engine,
    select,
    utcnow_iso,
)
from .scoring import DEFAULT_MODEL_PATH, ScoringService
from .schema import (
    DIMENSION_NAMES,
    DIMENSIONS,
    FIELD_CATALOGUE,
    normalise_weights,
)


def _schema_payload() -> dict:
    """Machine-readable schema for the frontend to build its form."""
    return {
        "dimensions": [
            {"key": d, "name": DIMENSION_NAMES[d]} for d in DIMENSIONS
        ],
        "fields": [
            {"name": f.name, "kind": f.kind, "values": f.values,
             "description": f.description}
            for f in FIELD_CATALOGUE
        ],
    }


def create_app(model_path: str = DEFAULT_MODEL_PATH) -> Flask:
    app = Flask(__name__)
    CORS(app)  # allow the Vite dev server to call the API

    engine = make_engine()
    init_db(engine)
    SessionLocal = get_sessionmaker(engine)

    # Load the trained model once. If it is missing we still start, but /score
    # returns a clear 503 so the UI can prompt the user to train first.
    try:
        app.config["SCORER"] = ScoringService.from_path(model_path)
        app.config["MODEL_OK"] = True
    except FileNotFoundError as exc:
        app.config["SCORER"] = None
        app.config["MODEL_OK"] = False
        app.config["MODEL_ERROR"] = str(exc)

    def _require_scorer():
        if not app.config["MODEL_OK"]:
            return None, (jsonify({"error": app.config.get(
                "MODEL_ERROR", "model not loaded")}), 503)
        return app.config["SCORER"], None

    def _default_weights() -> dict:
        with SessionLocal() as s:
            wp = s.get(WeightProfile, 1)
            return normalise_weights(wp.to_weights())

    # ---------------------------------------------------------------- health
    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "model_loaded": app.config["MODEL_OK"],
            "schema": _schema_payload(),
        })

    # ----------------------------------------------------------------- score
    @app.post("/api/score")
    def score():
        scorer, err = _require_scorer()
        if err:
            return err
        body = request.get_json(silent=True) or {}
        config = body.get("config", body)  # accept {config, weights} or bare cfg
        weights = body.get("weights")  # None -> use stored default profile
        try:
            eff_weights = weights if weights is not None else _default_weights()
            result = scorer.score(config, weights=eff_weights)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    # --------------------------------------------------------------- weights
    @app.get("/api/weights")
    def get_weights():
        return jsonify({"weights": _default_weights()})

    @app.put("/api/weights")
    def put_weights():
        body = request.get_json(silent=True) or {}
        raw = body.get("weights", body)
        try:
            norm = normalise_weights(raw)  # validates + normalises to sum 1
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        with SessionLocal() as s:
            wp = s.get(WeightProfile, 1)
            if wp is None:
                wp = WeightProfile(id=1)
                s.add(wp)
            wp.update_from(norm)
            s.commit()
        return jsonify({"weights": norm})

    # ----------------------------------------------------------- assessments
    @app.post("/api/assessments")
    def create_assessment():
        scorer, err = _require_scorer()
        if err:
            return err
        body = request.get_json(silent=True) or {}
        config = body.get("config", {})
        weights = body.get("weights")
        label = str(body.get("label", ""))[:200]
        try:
            eff_weights = weights if weights is not None else _default_weights()
            result = scorer.score(config, weights=eff_weights)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        row = Assessment(
            created_at=utcnow_iso(),
            label=label,
            architecture=result["config"]["architecture"],
            ilrs=result["ilrs"],
            config_json=json.dumps(result["config"]),
            subscores_json=json.dumps(result["subscores"]),
            weights_json=json.dumps(result["weights"]),
            breakdown_json=json.dumps(result["breakdown"]),
        )
        with SessionLocal() as s:
            s.add(row)
            s.commit()
            saved = row.to_dict()
        return jsonify(saved), 201

    @app.get("/api/assessments")
    def list_assessments():
        limit = min(int(request.args.get("limit", 100)), 500)
        with SessionLocal() as s:
            rows = s.execute(
                select(Assessment).order_by(Assessment.id.desc()).limit(limit)
            ).scalars().all()
            return jsonify({"assessments": [r.to_dict() for r in rows]})

    @app.get("/api/assessments/<int:aid>")
    def get_assessment(aid: int):
        with SessionLocal() as s:
            row = s.get(Assessment, aid)
            if row is None:
                return jsonify({"error": "not found"}), 404
            return jsonify(row.to_dict())

    return app


# WSGI entrypoint: `flask --app ilrs.app run` or `python -m ilrs.app`.
app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)
