# ILRS — Information Leakage Risk Score

A working prototype that quantifies the **information-leakage risk of deploying a
Large Language Model under a given configuration**, producing one comparable
**0–100 score** for a deployment.

The score is **not hand-assigned**. A supervised machine-learning model predicts
five risk sub-scores from deployment-configuration features; the overall score is
then a weighted aggregate:

$$\text{ILRS} = \sum_{i=1}^{5} w_i R_i \qquad \text{where} \quad \sum_i w_i = 1$$

| | Dimension | Captures |
|---|---|---|
| R₁ | **DCR** — Data Confidentiality Risk | Unauthorised disclosure of confidential organisational data |
| R₂ | **IPR** — Intellectual Property Exposure Risk | Proprietary info in prompts, fine-tuning data or retrieved docs being exposed/extracted |
| R₃ | **PLR** — Privacy Leakage Risk | Exposure of personal data, incl. inference-time and passive leakage |
| R₄ | **RCR** — Regulatory Compliance Risk | Exposure to non-compliance with data-protection / AI regulation |
| R₅ | **TDR** — Third-Party Dependency Risk | External providers, shared infrastructure, federation partners |

**Scope:** this repository contains the ILRS scoring system *only*. The private
LLM, the RAG pipeline, and prompt-inspection security middleware are explicitly
**out of scope** — the four architectures below are *inputs to be scored*, not
systems built here.

### Design constraints honoured

- **Four scorable architectures:** `public_llm`, `private_llm`, `rag`, `federated`.
- **Configurable weights**, always auto-normalised to sum to 1.
- **Residual-risk floor** (default **5/100**): no combination of mitigations can
  drive any sub-score — or the overall ILRS — to zero.
- **Reproducible:** fixed seeds (42), pinned dependencies, one command per step.

---

## Repository layout

```
ilrs-engine/
├── backend/
│   ├── ilrs/
│   │   ├── schema.py        feature schema, enums, defaults, validation, weights
│   │   ├── labeller.py      TRANSPARENT config -> 5 sub-scores  (data gen only)
│   │   ├── datagen.py       synthetic dataset generator -> CSV
│   │   ├── model.py         preprocessing pipeline + swappable estimator
│   │   ├── train.py         trains and persists the model artefact
│   │   ├── aggregation.py   weight normalisation, residual floor, ILRS = Σ wᵢRᵢ
│   │   ├── scoring.py       inference: loads model, predicts, aggregates
│   │   ├── db.py            SQLAlchemy models (SQLite dev / Postgres-ready)
│   │   └── app.py           Flask REST API
│   ├── tests/               unit tests (labeller, aggregation, scoring service)
│   ├── evaluate.py          5-fold CV: MAE / RMSE / R² per sub-score + overall
│   └── requirements.txt     pinned
├── frontend/                React (Vite): config form, results, weights, history
├── data/                    generated CSV, data dictionary, evaluation results
├── models/                  persisted model artefact
└── scripts/                 setup / build_all / run_api / run_ui
```

### Key architectural boundary

`labeller.py` (the hand-written rules) is imported **only** by `datagen.py` and
the tests — **never** by `scoring.py` or the API. At inference time the trained
model reproduces the mapping from features alone; it does not call the labeller.
This boundary is enforced by an automated test that parses the AST of
`scoring.py` and asserts no such import exists.

---

## Setup

**Requirements:** Python 3.11+, Node 18+.

```powershell
./scripts/setup.ps1          # venv + backend deps + frontend deps
```

<details>
<summary>Manual setup / macOS / Linux</summary>

```bash
python3.11 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
cd frontend && npm install
```
A `Makefile` is also provided (`make setup`, `make data`, `make train`,
`make eval`, `make test`, `make api`, `make ui`). Its `PY` variable points at the
Windows venv path — switch it to `backend/.venv/bin/python` on macOS/Linux.
</details>

## Build the pipeline (data → model → tests → evaluation)

```powershell
./scripts/build_all.ps1      # runs all four steps below in order
```

Or step by step, from `backend/`:

| Step | Command |
|---|---|
| Generate dataset (5,000 rows) | `python -m ilrs.datagen --rows 5000` |
| Train + persist model | `python -m ilrs.train` |
| Run unit tests | `python -m pytest` |
| Evaluate (5-fold CV) | `python evaluate.py` |

## Run the application

Two terminals:

```powershell
./scripts/run_api.ps1        # Flask API -> http://127.0.0.1:5000
./scripts/run_ui.ps1         # React UI  -> http://localhost:5173
```

The Vite dev server proxies `/api` to Flask, so the UI uses same-origin relative
URLs and no host is hard-coded.

---

## Step 1 — Synthetic dataset

No real dataset labels LLM deployments for leakage risk, so one is generated.
**`data/data_dictionary.md` is the full documentation** — every field, every
labelling coefficient, and the sampling distributions.

**13 input features:** `architecture`, `data_sensitivity`, `provider_retention`,
`regulatory_exposure`, `third_party_degree`, `rag_doc_access_control`,
`pseudonymisation`, `encryption_in_transit`, `encryption_at_rest`,
`finetune_proprietary`, `prompt_contains_ip`, `data_residency_controlled`,
`human_review`.

The labelling function (`labeller.py`) is additive and auditable:

```
sub_score = base(architecture)
          + Σ exposure modifiers    (sensitivity, retention, regulation,
                                     third-party degree, RAG access control)
          + Σ IP raisers            (fine-tuning, IP in prompts)
          − Σ mitigations           (pseudonymisation, encryption,
                                     residency control, human review)
          + N(0, σ=4)               controlled noise
   then clamped to [floor, 100]
```

Grounded in the five dimensions — e.g. a public LLM with no pseudonymisation on
regulated data scores high DCR/PLR/RCR; a private LLM on internal data scores
low; federated learning carries elevated TDR from federation partners. Noise
(σ=4) makes the mapping non-trivial to learn and sets a theoretical accuracy
ceiling of RMSE ≈ 4.0. The residual floor is applied to the labels too.

Output: `data/ilrs_synthetic.csv` — 5,000 rows, 1,250 per architecture, seed 42.

## Step 2 — ML model

Multi-output regressor predicting all five sub-scores from encoded features.

- **Default estimator:** `HistGradientBoostingRegressor` wrapped in
  `MultiOutputRegressor`. Swap with `--estimator random_forest`, or register a
  new factory in `ESTIMATORS` (`model.py`) — the interface (`IlrsModel`:
  `fit`/`predict`/`save`/`load`) is what the rest of the system depends on.
- **Preprocessing** (`ColumnTransformer`): one-hot for nominals, ordinal encoding
  with explicit risk-ordered categories, booleans passed through. It is bundled
  **inside** the persisted pipeline, so loading restores encoders + estimator
  together. Artefact: `models/ilrs_model.joblib`, loaded once at API startup.

## Step 3 — Scoring service

`ScoringService.score(config, weights, floor)` returns the five predicted
sub-scores, the aggregated ILRS, the normalised weights actually used, and a
per-dimension **breakdown** (sub-score, weight, weighted contribution, and share
of the final score) so a user can see *why* the score is what it is.

The floor is applied to model output before aggregation — this also defends
against a regressor extrapolating below 0 or above 100.

## Step 4 — REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, model status, and the feature schema |
| `POST` | `/api/score` | Score a config (+ optional weights); no persistence |
| `GET` | `/api/weights` | Read the default weight profile |
| `PUT` | `/api/weights` | Update the default weight profile |
| `POST` | `/api/assessments` | Score **and** persist an assessment |
| `GET` | `/api/assessments` | List saved assessments (newest first) |
| `GET` | `/api/assessments/:id` | Fetch one saved assessment |

```bash
curl -X POST http://127.0.0.1:5000/api/score \
  -H 'Content-Type: application/json' \
  -d '{"config":{"architecture":"public_llm","data_sensitivity":"regulated",
                 "provider_retention":"unknown","regulatory_exposure":"gdpr_sector"},
       "weights":{"DCR":0.3,"IPR":0.1,"PLR":0.3,"RCR":0.2,"TDR":0.1}}'
```

**Persistence:** SQLAlchemy 2.0 on SQLite (`data/ilrs.db`). PostgreSQL is a
drop-in — set `ILRS_DATABASE_URL`, no code change:

```bash
export ILRS_DATABASE_URL="postgresql+psycopg://user:pass@localhost/ilrs"
```

## Step 5 — Frontend

React + Vite. A configuration form driven by the schema from `/api/health` (so
the UI cannot drift from the backend), a results view with the overall ILRS as a
hero figure plus a bar chart of the five sub-scores and the breakdown table, a
weights panel whose sliders re-normalise live and re-score on change, and a
history view of saved assessments.

## Step 6 — Evaluation

`backend/evaluate.py` runs **5-fold cross-validation** and reports **MAE, RMSE
and R²** per sub-score and overall, printing a table and writing
`data/evaluation_results.csv` and `.md`. Formulas (in the code comments):

- MAE = (1/n)Σ|yᵢ−ŷᵢ|
- RMSE = √((1/n)Σ(yᵢ−ŷᵢ)²)
- R² = 1 − Σ(yᵢ−ŷᵢ)²/Σ(yᵢ−ȳ)²

**Results** (seed 42, 5,000 rows, `hist_gbr`):

| target | MAE | RMSE | R² |
|---|---|---|---|
| DCR | 3.481 | 4.375 | 0.954 |
| IPR | 3.354 | 4.208 | 0.944 |
| PLR | 3.342 | 4.214 | 0.956 |
| RCR | 3.401 | 4.276 | 0.944 |
| TDR | 3.355 | 4.214 | 0.972 |
| **OVERALL** | **3.387** | **4.259** | **0.954** |

RMSE ≈ 4.26 against a theoretical floor of ≈ 4.0 (the injected label noise, σ=4)
means the model has recovered nearly all the learnable signal; the residual is
the irreducible noise, not underfitting. `OVERALL` MAE/RMSE pool all five
dimensions; `OVERALL` R² is the mean of the per-dimension R².

## Tests

```powershell
cd backend; .venv/Scripts/python.exe -m pytest      # 63 tests
```

Covering:

- **Labelling function** — directional domain rules (public+regulated out-risks
  private+internal; federated carries elevated TDR; sensitivity/regulation/
  third-party degree are monotonic; mitigations reduce risk; RAG access control
  is RAG-only), floor and ceiling, determinism, and noise bounds.
- **Aggregation** — weight normalisation (sums to 1, ratios preserved, missing
  dimensions default to 0, negatives rejected, all-zero falls back to defaults),
  the residual floor, ILRS arithmetic, and that breakdown contributions sum to
  the ILRS.
- **Scoring service** — payload contract, config validation, floor enforcement
  against pathological model output (negative / >100), weight overrides, and the
  labeller-separation guard. End-to-end checks against the real trained artefact
  run when it is present, and are skipped otherwise.

## Reproducibility

Seed **42** throughout (`RANDOM_SEED` in `schema.py`) — sampling, label noise,
train/test splits, CV folds, and the estimators. Dependencies are pinned in
`backend/requirements.txt` and `frontend/package.json`. Regenerating from scratch
reproduces the same dataset, model and metrics.
