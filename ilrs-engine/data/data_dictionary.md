# ILRS Synthetic Dataset — Data Dictionary

Dataset: `data/ilrs_synthetic.csv`
Generator: `backend/ilrs/datagen.py` (features) + `backend/ilrs/labeller.py` (labels)
Rows: 5,000 (1,250 per architecture, evenly stratified)
Seed: 42 (`RANDOM_SEED` in `backend/ilrs/schema.py`)

Each row is one hypothetical LLM **deployment configuration** (the 13 input
features) together with its five **risk sub-scores** (the labels, 0–100).

> **Why synthetic?** No public dataset labels real LLM deployments for
> information-leakage risk. We therefore encode domain knowledge in an explicit,
> auditable labelling function, add controlled noise, and train a model to
> recover that mapping from features alone. The labeller is the *ground truth*;
> the ML model must learn it without ever calling it (see "Separation" below).

---

## 1. Input features (13)

### Nominal (unordered categorical)

| Field | Values | Description | Drives |
|---|---|---|---|
| `architecture` | `public_llm`, `private_llm`, `rag`, `federated` | The candidate deployment architecture under assessment. | all five |
| `provider_retention` | `none`, `short`, `long`, `unknown` | External provider's data-retention posture. `unknown` is treated as near-worst-case, reflecting that unverifiable retention cannot be assumed safe. | DCR, PLR, TDR |
| `regulatory_exposure` | `none`, `gdpr`, `gdpr_sector` | Applicable regime. `gdpr_sector` = GDPR **plus** sector rules (e.g. health/finance). | RCR, PLR |

### Ordinal (ordered; rank increases with exposure)

| Field | Values (low → high risk) | Description | Drives |
|---|---|---|---|
| `data_sensitivity` | `public` → `internal` → `confidential` → `regulated` | Sensitivity class of data the model is exposed to. | DCR, PLR, RCR |
| `third_party_degree` | `none` → `single` → `multiple` → `federated_partners` | Degree of reliance on external providers / federation partners. | TDR, DCR |
| `rag_doc_access_control` | `n/a` → `fine` → `coarse` → `none` | Document-level access control on retrieval. **RAG-only**; `n/a` for other architectures and ignored by the labeller unless `architecture == rag`. | DCR, IPR |

### Boolean (0/1 in CSV)

| Field | Description | Drives |
|---|---|---|
| `pseudonymisation` | Pseudonymisation applied to personal data before processing. | PLR ↓, DCR ↓ |
| `encryption_in_transit` | TLS or equivalent in transit. | DCR ↓, TDR ↓ |
| `encryption_at_rest` | Encryption at rest. | DCR ↓, TDR ↓ |
| `finetune_proprietary` | Model fine-tuned on proprietary/confidential data (bakes IP into weights). | IPR ↑ |
| `prompt_contains_ip` | Prompts routinely carry intellectual property. | IPR ↑, DCR ↑ |
| `data_residency_controlled` | Data residency/locality contractually controlled. | RCR ↓, TDR ↓ |
| `human_review` | Human oversight of outputs. | small ↓ across DCR/IPR/PLR/RCR |

---

## 2. Labels (5 targets)

| Field | Dimension | Meaning |
|---|---|---|
| `DCR` | Data Confidentiality Risk | Unauthorised disclosure of confidential organisational data. |
| `IPR` | Intellectual Property Exposure Risk | Proprietary info in prompts, fine-tuning data or retrieved docs being exposed/extracted. |
| `PLR` | Privacy Leakage Risk | Exposure of personal data, incl. inference-time and passive leakage. |
| `RCR` | Regulatory Compliance Risk | Exposure to non-compliance with data-protection / AI regulation. |
| `TDR` | Third-Party Dependency Risk | Risk from external providers, shared infrastructure, federation partners. |

All labels are continuous in **[floor, 100]** where `floor = 5.0` by default.

---

## 3. Labelling function

Fully specified in `backend/ilrs/labeller.py`. Additive and transparent:

```
sub_score = base(architecture)
          + Σ exposure modifiers        (sensitivity, retention, regulation,
                                         third-party degree, RAG access control)
          + Σ IP raisers                (fine-tuning, IP in prompts)
          − Σ mitigations               (pseudonymisation, encryption,
                                         residency control, human review)
          + N(0, σ=4)                   controlled noise
   then clamped to [floor, 100]
```

### Architecture base risk

| Architecture | DCR | IPR | PLR | RCR | TDR | Rationale |
|---|---|---|---|---|---|---|
| `public_llm` | 55 | 45 | 55 | 50 | 60 | Data leaves the org boundary to a shared external service. |
| `private_llm` | 18 | 20 | 18 | 20 | 15 | Self-hosted; data stays inside. IPR still depends on fine-tuning. |
| `rag` | 40 | 42 | 35 | 35 | 38 | Retrieval can surface confidential docs into prompts; strongly modulated by access control. |
| `federated` | 30 | 32 | 45 | 38 | 58 | Raw data stays local (lower DCR) but federation partners and gradient/inference leakage raise **TDR** and PLR. |

### Modifier magnitudes (0–100 scale)

- **`data_sensitivity`** → DCR/PLR/RCR: `public` +0/0/0, `internal` +8/6/6, `confidential` +18/14/14, `regulated` +26/24/28
- **`provider_retention`** → DCR/PLR/TDR: `none` +0, `short` +5/5/4, `long` +14/14/10, `unknown` +18/18/14
- **`regulatory_exposure`** → RCR/PLR: `none` +0, `gdpr` +16/8, `gdpr_sector` +26/12
- **`third_party_degree`** → TDR/DCR: `none` +0, `single` +8/3, `multiple` +18/7, `federated_partners` +26/9
- **`rag_doc_access_control`** (RAG only) → DCR/IPR: `fine` +2, `coarse` +12, `none` +22
- **`finetune_proprietary`** → IPR +24 · **`prompt_contains_ip`** → IPR +18, DCR +6
- **Mitigations:** `pseudonymisation` PLR −18, DCR −6 · `encryption_in_transit` DCR −6, TDR −4 · `encryption_at_rest` DCR −8, TDR −3 · `data_residency_controlled` RCR −10, TDR −6 · `human_review` −3 on DCR/IPR/PLR/RCR

### Residual-risk floor

Every label is clamped to a minimum of **5.0**. No combination of mitigations can
drive any sub-score — and therefore the aggregated ILRS — to zero. This encodes
the principle that deploying an LLM at all carries irreducible residual risk.

### Noise

Gaussian, σ = 4.0, added per-dimension before clamping. This makes the mapping
non-trivial (the model cannot be a lookup table) and sets a theoretical accuracy
ceiling of RMSE ≈ 4.0 — useful as a sanity benchmark for the regressor.

---

## 4. Feature sampling

Marginals are biased toward realism rather than uniformity
(`backend/ilrs/datagen.py`), while keeping every value well represented:

- `data_sensitivity`: 20/35/30/15 % (public/internal/confidential/regulated)
- `provider_retention`: 20/30/25/25 % · `regulatory_exposure`: 35/45/20 %
- `third_party_degree` is **architecture-conditional**: only `federated`
  deployments draw `federated_partners` (65 %); `private_llm` skews to `none` (55 %).
- `rag_doc_access_control` is `n/a` unless `architecture == rag` (then 50/30/20 % fine/coarse/none).
- `finetune_proprietary` is likelier on `private_llm`/`federated` (45 %) than
  `public_llm`/`rag` (20 %), reflecting real deployment practice.

Rows are shuffled (seed 42) so architectures are interleaved.

## 5. Observed label distribution

| | DCR | IPR | PLR | RCR | TDR |
|---|---|---|---|---|---|
| mean | 50.6 | 49.3 | 54.5 | 52.4 | 53.5 |
| min | 5.0 | 5.0 | 5.0 | 5.0 | 5.0 |
| max | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

The floor (5.0) binds in practice, confirming the residual-risk constraint is active.

---

## 6. Separation of labeller and model

`labeller.py` is imported **only** by `datagen.py` and the unit tests — never by
`scoring.py` or the API. At inference the trained model reproduces the mapping
from features alone. This boundary is enforced by an automated test
(`test_scoring_module_does_not_import_the_labeller`), which parses the AST of
`scoring.py` and asserts no import of the labeller exists.
