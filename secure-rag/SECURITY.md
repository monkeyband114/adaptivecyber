# SECURITY.md — OWASP Top 10 for LLM Applications (2025) control mapping

Every control below is implemented in code and tagged at its site with the
OWASP identifier (e.g. `# OWASP LLM01`). This file is the mapping table; grep
the codebase for the tag to find the enforcement point.

`grep -rn "OWASP LLM" secure-rag --include=*.py`

## Control mapping

| ID | Risk | Control in secure-rag | Where (`file` → symbol) |
|---|---|---|---|
| **LLM01** | Prompt Injection | (1) Prompt-level classifier scores every prompt; (2) input sanitiser normalises unicode/strips control chars and matches override patterns; (3) retrieved docs are inserted as delimited, explicitly-untrusted DATA, never instructions. | `middleware/sanitiser.py` → `sanitise`, `_RULES`; `middleware/classifier.py`; `rag/generator.py` → `build_grounded_prompt`, `_SYSTEM_PROMPT` |
| **LLM02** | Sensitive Information Disclosure | The middleware's core job: flag leakage-risky prompts **before** retrieval/generation and withhold them. Audit log stores a SHA-256 hash + redacted preview (full text opt-in only). Secret-shaped tokens redacted from output. | `middleware/decision.py` → `Middleware.inspect`; `middleware/audit.py` → `hash_prompt`, `redact_preview`, `LOG_FULL_PROMPTS`; `rag/output_handler.py` → `_SECRET_RES` |
| **LLM03** | Supply Chain | All dependency versions pinned; the shared block matches ilrs-engine exactly so its trained artefact deserialises safely. Model + dataset provenance recorded; licences listed below; the reused ilrs-engine dependency and its provenance are documented in `INTEGRATION_NOTES.md`. | `requirements.txt`; `INTEGRATION_NOTES.md`; `models/faiss_index/manifest.json` |
| **LLM04** | Data & Model Poisoning | Every ingested document is validated (front-matter schema, role whitelist, size cap) before embedding; invalid docs are **quarantined**, not indexed. A SHA-256 integrity manifest of the indexed corpus is written. | `rag/ingest.py` → `validate_document`, `_quarantine`, `_write_manifest` |
| **LLM05** | Improper Output Handling | Model output is validated/escaped before return and is **never** passed to a shell/eval/downstream system. HTML-escape option for HTML contexts. | `rag/output_handler.py` → `handle_output`, `_escape_html` |
| **LLM06** | Excessive Agency | The LLM has **no tools and no agency** — the generator only produces text; there is no code path from output to any action, and no tool/function endpoints exist. | `rag/generator.py` (generation only); `api/app.py` (no tool routes) |
| **LLM07** | System Prompt Leakage | The system prompt is assembled server-side and never returned; the output handler strips any fragment that looks like the system prompt or context delimiters; extraction prompts are exercised in tests. | `rag/generator.py` → `_SYSTEM_PROMPT`; `rag/output_handler.py` → `_LEAK_MARKERS`; `tests/test_rag_pipeline.py` |
| **LLM08** | Vector & Embedding Weaknesses | Document-level access control is enforced in the retriever **before** any chunk enters the context: a chunk is eligible only if the caller's role ∈ `allowed_roles`. Over-fetch-then-filter guarantees disallowed chunks never surface. Documents validated before embedding. | `rag/retriever.py` → `Retriever.retrieve`; `rag/ingest.py` → `validate_document` |
| **LLM09** | Misinformation | Answers are grounded strictly in retrieved context; the system instruction forces `"insufficient context"` rather than hallucinating; sources are surfaced for verification. | `rag/generator.py` → `_SYSTEM_PROMPT`, `INSUFFICIENT`; `rag/pipeline.py` → `answer`; UI source snippets |
| **LLM10** | Unbounded Consumption | Per-IP sliding-window rate limit; prompt length cap; retrieval `k` cap; `max_new_tokens` cap; generation timeout config. | `api/app.py` → `_rate_ok`, `_limit`; `config.py` → `MAX_PROMPT_CHARS`, `TOP_K`, `MAX_NEW_TOKENS`, `RATE_LIMIT_PER_MINUTE` |

## Governance framing — NIST AI RMF & MITRE ATLAS

These prompt-level OWASP controls are the **runtime** layer of a two-layer
posture; they sit under organisation-level governance:

- **NIST AI RMF (Govern/Map/Measure/Manage).** The ILRS engine (Objective 2)
  performs the *Map/Measure* function at the architecture level — it scores a
  deployment configuration's leakage risk and produces the GDPR/NIST compliance
  checklist output (dissertation §3.4). secure-rag is the *Manage* function:
  the realisation of the recommended low-risk architecture, plus the residual
  controls in this table. **We reference the ilrs-engine checklist rather than
  duplicating it** (see `GET /api/recommendation` and `INTEGRATION_NOTES.md`).
- **MITRE ATLAS (threat modelling).** The middleware and RAG controls map to
  ATLAS techniques: *LLM Prompt Injection* (LLM01 → sanitiser + classifier),
  *LLM Data Leakage* (LLM02/LLM07 → withholding + output handling),
  *LLM Meta Prompt Extraction* (LLM07 → server-side prompt + strip), and
  *Erode ML Model Integrity / Poison Training Data* (LLM04 → ingest validation
  + quarantine + integrity manifest).

## Residual-risk principle

The middleware is a **residual-risk-reducing control, never a complete
solution** (dissertation). No threshold τ reduces risk to zero: raising τ lowers
false positives but lets more risky prompts through; lowering τ does the
reverse (the "overdefense" trade-off, quantified by FPR in
`evaluation/results.json`). Every flagging decision is logged for audit. This
is defence in depth — the classifier, the rules, the access-controlled
retriever, and the output handler are independent layers.

## Provenance & licences (LLM03)

| Component | Version | Licence | Provenance |
|---|---|---|---|
| ilrs-engine (reused) | local, seed 42 | project-internal | `../ilrs-engine`, imported read-only (Option B) |
| Qwen2.5-1.5B-Instruct (default LLM) | swappable via `SECURERAG_LLM` | Apache-2.0 | Hugging Face `Qwen/Qwen2.5-1.5B-Instruct` |
| all-MiniLM-L6-v2 (embeddings) | 3.x | Apache-2.0 | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| scikit-learn | 1.5.1 | BSD-3-Clause | PyPI (matches ilrs-engine) |
| transformers | 4.46.3 | Apache-2.0 | PyPI |
| sentence-transformers | 3.3.1 | Apache-2.0 | PyPI |
| faiss-cpu | 1.9.0.post1 | MIT | PyPI |
| torch | 2.4.1 | BSD-style | PyPI (CPU build) |
| Flask / SQLAlchemy / numpy / pandas / joblib / matplotlib | pinned | BSD/Apache | PyPI (shared block matches ilrs-engine) |

All components are open-source and permissively licensed. The prompt dataset is
synthetic + public prompt-injection paraphrases with **no real personal or
health data** (`data/README.md`).
