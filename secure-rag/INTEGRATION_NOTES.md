# INTEGRATION_NOTES — how `secure-rag` reuses `ilrs-engine`

_STEP 0 findings. Written before any secure-rag code; kept as the authoritative
record of the integration decision._

---

## 1. What `ilrs-engine` is

| Aspect         | Finding                                                                                                                                                                                                                         |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Language       | Python **3.11** (its own venv exists at `ilrs-engine/backend/.venv`, Python 3.11.7)                                                                                                                                             |
| Framework      | **Flask 3.0.3** REST API (`ilrs/app.py`, app factory `create_app()`) — _and_ a clean importable package                                                                                                                         |
| Package        | `ilrs` (`ilrs-engine/backend/ilrs/`): `schema`, `labeller`, `datagen`, `model`, `aggregation`, `scoring`, `db`, `app`                                                                                                           |
| Entry points   | Library: `ilrs.scoring.ScoringService`. Service: `flask --app ilrs.app run` → `http://127.0.0.1:5000/api/*`. CLI-ish: `python -m ilrs.datagen`, `python -m ilrs.train`, `python evaluate.py`                                    |
| Frontend       | React 18 + Vite 5 + recharts, thin `src/api.js` fetch client, Vite proxy for `/api` (no hard-coded host)                                                                                                                        |
| Persistence    | SQLAlchemy 2.0; SQLite at `ilrs-engine/data/ilrs.db`; PostgreSQL drop-in via `ILRS_DATABASE_URL`                                                                                                                                |
| Model artefact | `ilrs-engine/models/ilrs_model.joblib` — sklearn `ColumnTransformer` + `MultiOutputRegressor(HistGradientBoostingRegressor)` bundled in one pipeline, trained with **scikit-learn 1.5.1 / numpy 2.0.1 / joblib 1.4.2**, seed 42 |
| Tests          | pytest (63 tests), incl. an AST guard that `scoring.py` never imports the labeller                                                                                                                                              |

**Important scope fact** (from its README): ilrs-engine scores _deployment
architectures_ (13 config features → five sub-scores DCR/IPR/PLR/RCR/TDR →
weighted 0–100 ILRS). It is explicitly **not** a prompt classifier. The
prompt-level classifier in `secure-rag/middleware/` is a new, separate model.

## 2. Its public interface

### As a library (what we use)

```python
from ilrs.scoring import ScoringService, DEFAULT_MODEL_PATH
svc = ScoringService.from_path(DEFAULT_MODEL_PATH)   # loads the joblib artefact
result = svc.score(config_dict, weights=None, floor=None)
```

**Input** — a deployment-config dict validated by `ilrs.schema.normalise_config`.
13 features; missing keys fall back to `DEFAULT_CONFIG`; unknown keys ignored:

- nominal: `architecture` ∈ {`public_llm`,`private_llm`,`rag`,`federated`},
  `provider_retention` ∈ {none,short,long,unknown},
  `regulatory_exposure` ∈ {none,gdpr,gdpr_sector}
- ordinal: `data_sensitivity` (public→regulated), `third_party_degree`
  (none→federated_partners), `rag_doc_access_control` (n/a,fine,coarse,none)
- boolean: `pseudonymisation`, `encryption_in_transit`, `encryption_at_rest`,
  `finetune_proprietary`, `prompt_contains_ip`, `data_residency_controlled`,
  `human_review`

**Output** — dict: `config` (normalised), `subscores` {DCR,IPR,PLR,RCR,TDR},
`subscore_names`, `weights` (normalised, sum=1), `ilrs` (0–100, residual floor
default 5.0), `floor`, `breakdown` (per-dimension contribution rows).

### As a service (available, not used by default)

`GET /api/health` (status + schema), `POST /api/score`, `GET/PUT /api/weights`,
`POST/GET /api/assessments`. Runs on port 5000.

## 3. Reusable assets inventory

| Asset                                                                                                       | Where                                   | Reused by secure-rag?                                                   |
| ----------------------------------------------------------------------------------------------------------- | --------------------------------------- | ----------------------------------------------------------------------- |
| Trained ILRS model                                                                                          | `models/ilrs_model.joblib`              | ✅ loaded read-only via `ScoringService` for `/recommendation`          |
| Config validation + feature schema                                                                          | `ilrs/schema.py`                        | ✅ via `normalise_config` inside the adapter                            |
| Risk-score data model (5 dims + weights + floor + breakdown)                                                | `ilrs/schema.py`, `ilrs/aggregation.py` | ✅ surfaced verbatim in `/recommendation` output — **no parallel copy** |
| DB helpers (`make_engine(url)`, `get_sessionmaker`, `utcnow_iso`, DeclarativeBase + JSON-blob-column style) | `ilrs/db.py`                            | ✅ imported and pointed at secure-rag's **own** SQLite file (see §5)    |
| Env-var DB URL convention (`ILRS_DATABASE_URL`)                                                             | `ilrs/db.py`                            | ✅ mirrored as `SECURERAG_DATABASE_URL`                                 |
| Synthetic-data conventions (seed 42, generator script → CSV, data dictionary, no real data)                 | `ilrs/datagen.py`, `data/`              | ✅ same conventions in `secure-rag/data/build_dataset.py`               |
| Pinned-requirements + pytest + evaluate.py conventions                                                      | `backend/`                              | ✅ same style                                                           |
| Frontend conventions (Vite + React 18 + recharts, thin `api.js`, `/api` proxy, plain CSS)                   | `frontend/`                             | ✅ same stack and structure in `secure-rag/frontend`                    |
| GDPR/NIST compliance-checklist output                                                                       | ILRS README / assessment output         | ✅ referenced from `SECURITY.md`, not duplicated                        |

**Not reusable for the prompt task:** the ILRS regressor itself. It maps
_deployment configs_ → architecture risk. Forcing it to classify prompts would
be a category error; the middleware trains its own scikit-learn text classifier.

## 4. Integration decision — **Option B: import as a library** ✅

The adapter (`secure-rag/integration/`) inserts
`<repo>/ilrs-engine/backend` onto `sys.path` and imports the `ilrs` package
directly. This is the **only** place in secure-rag that touches ilrs-engine.

**Why B and not A (HTTP service):**

- `ilrs` is already a clean importable package with a one-call service class —
  the cheapest possible reuse surface.
- A single process makes the MSc artefact reproducible with **one** run
  command; option A would require a second server to be up for `/recommendation`
  to work, and adds a network failure mode to every demo.
- No latency/serialisation overhead, and the trained artefact is loaded once.

**Why B and not C (extract a shared package):** extraction would mean moving
files out of ilrs-engine (invasive, breaks its "untouched" guarantee) for zero
functional gain — everything C would extract (`db` helpers, `schema`) is already
importable in place.

**Why path-import and not `pip install -e`:** ilrs-engine has no
`pyproject.toml`/`setup.py`, and adding one would modify it. A `sys.path`
insertion confined to `secure-rag/integration/_bridge.py` is the least invasive
mechanism that still gives real imports (not copies).

**Compatibility guarantee:** secure-rag pins **the same versions ilrs-engine
pins** for every shared library (`scikit-learn==1.5.1`, `numpy==2.0.1`,
`pandas==2.2.2`, `joblib==1.4.2`, `Flask==3.0.3`, `SQLAlchemy==2.0.32`) in its
own venv, so `ilrs_model.joblib` deserialises identically and `ilrs.db` helpers
behave identically. secure-rag's extra deps (torch/transformers/faiss…) are
additive and live only in secure-rag's venv — **ilrs-engine's venv is never
touched**.

**Fallback documented (not implemented):** because the adapter is the single
choke-point, switching to option A later is a change to one file — replace the
in-process call in `ilrs_client.py` with a `requests.post` to
`http://127.0.0.1:5000/api/score`. The public function
`get_architecture_recommendation(org_config)` would not change shape.

## 5. Database & audit-logging decision

ilrs-engine has **no standalone audit logger**; its reusable persistence assets
are the `db.py` engine/session helpers and its model conventions. Decision:

- secure-rag **imports** `make_engine`, `get_sessionmaker`, `utcnow_iso` and the
  SQLAlchemy conventions from `ilrs.db` (via the adapter) — no parallel helper
  code is written.
- The prompt-audit table (`prompt_audit`) is a **new entity** (prompt-level
  decisions simply don't exist in ilrs-engine) defined once in
  `secure-rag/middleware/audit.py`, following the same style (ISO-UTC strings,
  JSON blob columns for flexible fields).
- It lives in secure-rag's **own** SQLite file (`secure-rag/data/securerag.db`,
  overridable via `SECURERAG_DATABASE_URL`) so the ILRS DB is never written to.
  `make_engine(url)` takes the URL as a parameter, which is exactly what makes
  this reuse clean.

## 6. Reuse checklist (final)

**Reused from ilrs-engine (through `secure-rag/integration/` only):**

1. `ScoringService` + trained artefact → architecture recommendation for
   `GET /recommendation`
2. `normalise_config` + the 13-feature schema → org-config validation
3. Risk-score schema (5 sub-scores, weights, floor, breakdown) → passed through
   verbatim
4. `db.py` helpers (`make_engine`, `get_sessionmaker`, `utcnow_iso`) → back the
   new audit table
5. Conventions: seed 42, pinned requirements, synthetic-data-only policy, data
   dictionary, React/Vite/recharts frontend shape, `/api` proxy, pytest layout
6. Compliance-checklist framing (GDPR/NIST) → referenced from `SECURITY.md`

**Built new in secure-rag (does not exist in ilrs-engine):**

1. Prompt-level leakage-risk classifier (TF-IDF → calibrated LogisticRegression;
   gradient-boosting comparator) — trained on prompts, not deployment configs
2. Input sanitiser + rule patterns; decision function (τ); audit-log entity
3. RAG pipeline: ingestion/chunking, FAISS index + integrity manifest,
   role-filtered retriever, local Transformers generator, output handler
4. Flask API (`/inspect`, `/query`, `/ingest`, `/audit`, `/recommendation`,
   `/health`) on port **5001** (ilrs uses 5000 — both can run side-by-side)
5. Prompt corpus + synthetic RAG documents; evaluation harness (classification
   metrics, FPR/overdefense, AUC-ROC, latency/throughput, τ sweep)
6. React prompt-inspection UI + audit/recommendation views

**Duplication audit:** no ILRS scoring, aggregation, schema or DB-helper logic
is copied into secure-rag. `grep -r "def aggregate\|DCR.*IPR.*PLR" secure-rag/`
finds only pass-through references.
