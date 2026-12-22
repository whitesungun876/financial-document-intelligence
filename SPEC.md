# SPEC.md — Financial Document Intelligence Platform (MVP: KYB Cross-Document Verification)

## 1. Objective
Build a lightweight, end-to-end AI document verification platform that automates **KYB (Know Your Business) corporate onboarding** by:
1. Ingesting a multi-document case package (3 heterogeneous PDFs).
2. Parsing each page through a **tiered quality router** (fast digital -> layout OCR -> vision model fallback) while preserving **page + bounding-box provenance**.
3. Extracting structured facts with **hard-signal composite confidence** (no blind reliance on raw LLM confidence).
4. Running **deterministic cross-document & compliance rules** (zero LLM math).
5. Presenting a **forensic split-screen UI** where clicking any discrepancy highlights the exact conflicting spans on the source PDFs, supports structured Human-in-the-Loop (HITL) overrides, and drafts a client follow-up email.
6. Enforcing reliability via an **automated synthetic adversarial evaluation suite** and a **human-override-to-eval feedback loop** in CI.

---

## 2. Unified Core Data Schema (`backend/core/schemas.py`)
All domain packs MUST map into these core structures:

```python
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

class EvidenceSpan(BaseModel):
    document_id: str
    doc_type: str
    page: int                          # 1-indexed
    bbox: list[float]                  # Normalized [x0, y0, x1, y1] in [0.0, 1.0]
    quote: str                         # Exact text inside the bbox
    provenance_mode: Literal["exact_bbox", "ocr_snapped_bbox", "page_only"] = "exact_bbox"

class ExtractedField(BaseModel):
    field_name: str
    value: Any = None                  # Explicit null if missing
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_signals: dict[str, Any] = {}  # Hard signals: grounding_match, ocr_conf, format_valid
    evidence: Optional[EvidenceSpan] = None

class RuleResult(BaseModel):
    rule_id: str
    rule_name: str
    status: Literal["PASS", "FAIL", "REVIEW_NEEDED"]
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    message: str
    evidences: list[EvidenceSpan] = [] # Can hold 2+ spans for cross-doc conflicts
    human_override: Optional[dict] = None  # {status, category, reason, reviewer, corrected_fields, promote_to_eval, timestamp}
```

### Overall Case Decision Logic
- Any `RuleResult` with `status == "FAIL"` (not overridden) -> `REJECTED`
- No `FAIL`, but any `RuleResult` with `status == "REVIEW_NEEDED"` -> `MANUAL_REVIEW`
- All rules `PASS` -> `APPROVED`
- Missing, unreadable, or future-dated inputs MUST yield `REVIEW_NEEDED` (never `PASS`), except where a rule explicitly requires `FAIL` (e.g., UBO >= 25% missing DOB/nationality).
- A `FAIL` with any `page_only` evidence (text that only a vision model read) becomes `REVIEW_NEEDED`: only a human may reject a case over unverified text.

---

## 3. Domain Pack 1: KYB Corporate Onboarding (`backend/domains/kyb/`)

### 3.1 Required Document Types & Fields
1. **`company_registry`** (Company Registry Extract)
   - `company_name` (str), `registration_number` (str), `registered_address` (str), `incorporation_date` (ISO date), `issue_date` (ISO date), `directors` (list[str]).
2. **`ubo_declaration`** (UBO / Shareholder Declaration)
   - `company_name` (str), `declaration_date` (ISO date), `shareholders` (list of `{full_name, ownership_pct, dob, nationality}`).
3. **`bank_statement`** (Corporate Bank Statement)
   - `account_holder_name` (str), `iban` (str), `billing_address` (str), `statement_date` (ISO date), `currency` (str).

### 3.2 Deterministic Compliance Rules (`ruleset.json` + `validators.py`)
All thresholds are configurable in `ruleset.json`. See `docs/DECISIONS.md` for regulatory vs. empirical rationale.

| Rule ID | Type | Logic | Failure Status |
| :--- | :--- | :--- | :--- |
| `KYB_001_MISSING_DOCS` | Completeness | All 3 doc types must be present in the case. | `FAIL` (CRITICAL) |
| `KYB_002_COMPANY_NAME` | Cross-Doc | Normalize base names (lowercase, strip punctuation & legal suffixes `ApS`, `Ltd`, `Inc`, `A/S`). **Legal form check:** if two docs specify *conflicting* legal forms (e.g., `ApS` vs `A/S`), flag `REVIEW_NEEDED` (distinct legal entities). If one doc omits the suffix (`Nordic Tech ApS` vs `NORDIC TECH`) and base names match exactly -> `PASS`. Otherwise: Fuzzy ratio >= 0.88 -> `REVIEW_NEEDED`; < 0.88 -> `FAIL`. | `FAIL` / `REVIEW_NEEDED` (HIGH) |
| `KYB_003_ADDRESS_MATCH` | Cross-Doc | Compare `registered_address` (Registry) vs `billing_address` (Bank). Normalize whitespace/punctuation. Mismatch -> `REVIEW_NEEDED` with both `EvidenceSpan`s attached. | `REVIEW_NEEDED` (HIGH) |
| `KYB_004_UBO_SUM` | Math | Sum of `shareholders[*].ownership_pct` MUST equal `100.0` (tolerance `±0.01`). | `FAIL` (CRITICAL) |
| `KYB_005_UBO_THRESHOLD` | Logic | Every shareholder with `ownership_pct >= 25.0` MUST have non-null `dob` and `nationality`. | `FAIL` (HIGH) |
| `KYB_006_BANK_FRESHNESS` | Date Math | `reference_date - statement_date <= 90 days`. Future dates -> `REVIEW_NEEDED`. | `FAIL` (HIGH) |
| `KYB_007_REGISTRY_FRESHNESS` | Date Math | `reference_date - issue_date <= 180 days`. Future dates -> `REVIEW_NEEDED`. | `FAIL` (MEDIUM) |
| `KYB_008_IBAN_VALIDITY` | Checksum | Standard ISO 13616 IBAN format and Mod-97 checksum validation. | `FAIL` (HIGH) |
| `KYB_009_LOW_CONFIDENCE` | Guardrail | Any critical extracted field (fields consumed by other rules) with composite `confidence < 0.80` OR failed grounding verification flags `REVIEW_NEEDED`. | `REVIEW_NEEDED` (MEDIUM) |

---

## 4. Document Parsing, Quality Router & Composite Confidence (`backend/core/`)

### 4.1 Page-Level Quality Router (`core/parser.py`)
Every PDF page is evaluated independently before extraction so clean digital pages stay fast and cheap while messy scans escalate automatically:

| Tier | Route Name | Trigger Heuristic (Per Page) | Engine |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `digital_fast` | Extractable text `>= 50` chars, image area `< 60%` of page, garbled/replacement char ratio `< 2%` | `PyMuPDF` (`fitz`) |
| **Tier 2** | `layout_ocr` | Low text density (scanned PDF), complex multi-row tables detected, or garbled encoding | `Docling` (optional plugin; falls back to Tier 3 if unavailable) |
| **Tier 3** | `vlm_vision` | Tier 2 fails, mean OCR confidence `< 0.70`, heavy skew/noise/stamps, or post-extraction grounding fails | Pluggable VLM adapter (`core/llm/vision.py`: `Qwen2.5-VL` / `Mistral OCR` / `Gemini` / `Claude` / `OpenAI`, plus deterministic `mock_vision` mode for offline tests) |

### 4.2 Parser Metadata & Provenance Safeguards
- Extend `Document` (or per-page parse output) to record `parser_tier_used: dict[int, Literal["digital_fast", "layout_ocr", "vlm_vision"]]` and `routing_reasons: dict[int, list[str]]` for cost/latency observability.
- **Anti-Hallucination Rule:** If a Tier 3 VLM extracts a value whose quote cannot be matched to a verified bounding box, set `provenance_mode = "page_only"`, leave `bbox` as full-page `[0.0, 0.0, 1.0, 1.0]`, and cap field composite confidence at `0.75` (automatically triggering `KYB_009_LOW_CONFIDENCE` -> `REVIEW_NEEDED`).

### 4.3 Composite Confidence (`core/extractor.py`)
Do NOT rely solely on raw LLM self-reported confidence. Compute composite confidence using hard signals:
1. **Grounding Match:** Does the extracted value appear inside the cited `bbox` text? (If `False`, force confidence to `0.0` and trigger `REVIEW_NEEDED`).
2. **Format Validity:** Does the value parse cleanly into its expected type (ISO date, numeric %, IBAN pattern)?
3. **LLM / Parser Score:** Combined with the hard signals above.

---

## 5. API Specification (`backend/api/main.py`)
- `POST /api/cases` — Create a new KYB case (`case_id`, `domain="kyb"`).
- `POST /api/cases/{case_id}/documents` — Upload 1 or more PDFs (with `doc_type` or auto-classify).
- `POST /api/cases/{case_id}/run` — Execute Parse (with Quality Router) -> Extract -> Rule Engine pipeline; persist results.
- `GET /api/cases/{case_id}` — Return full case state: documents (with `parser_tier_used`), extracted fields, rule results, overall decision (`APPROVED` / `REJECTED` / `MANUAL_REVIEW`), and audit log.
- `POST /api/cases/{case_id}/rules/{rule_id}/override` — Record structured HITL override and recalculate case decision.
- `POST /api/cases/{case_id}/draft-email` — Generate a concise, polite client email listing only the `FAIL` / missing items.
- `GET /api/cases/{case_id}/documents/{doc_id}/file` — Serve raw PDF for frontend viewer.
- `POST /api/evals/export-overrides` — Export eligible, PII-sanitized overrides into `evals/feedback_cases/`.

---

## 6. Forensic Frontend Requirements (`frontend/`)
- **Layout:** Clean, minimalist split-screen dashboard.
  - **Left Pane (55%):** Interactive PDF viewer with document switcher tabs (`Registry`, `UBO`, `Bank`), a small per-page badge showing which parser tier ran (`Fast` / `OCR` / `Vision`), and an **SVG/Canvas bounding-box overlay** highlighting active evidence spans (or a page-level banner when `provenance_mode == "page_only"`).
  - **Right Pane (45%):**
    - Top summary bar: Overall Case Decision badge + Pass/Fail/Review counts.
    - Rule Results List: Clicking any rule automatically switches to the relevant PDF(s), scrolls to the exact `page`, and pulses the `bbox` highlight. For cross-doc conflicts, provide quick-toggle buttons (`View Registry` / `View Bank`).
    - Inline **Human Override** modal with `status`, `category` dropdown, mandatory `reason`, optional `corrected_fields`, and `"Promote to Eval Dataset"` checkbox + Audit Trail drawer with a `"Sync Overrides to Eval Suite"` button.
    - **Generate Follow-up Email** button with copy-to-clipboard.

---

## 7. Adversarial Synthetic Dataset & Evaluation Suite (`evals/`)

### 7.1 Generator (`evals/generate_synthetic_kyb.py`)
Uses `reportlab` to generate **17 synthetic KYB cases** (15 digital + 2 degraded scan cases) + corresponding `golden.json` ground truth:
- **5 Clean/Valid cases** (`APPROVED`).
- **10 Digital Adversarial/Edge cases:** expired bank statement (95 days old), stale registry extract, UBO sum = 98.5%, missing DOB for 30% UBO, address house-number mismatch (`Havnevej 16` vs `Havnevej 18`), invalid IBAN checksum, missing document, missing company suffix (`Nordic Tech ApS` vs `NORDIC TECH` -> `APPROVED`), conflicting legal form (`Nordic Tech ApS` vs `Nordic Tech A/S` -> `MANUAL_REVIEW`), and misspelled/different company name.
- **2 Degraded-Scan cases:**
  1. **Scanned & Rotated Bank Statement:** Rasterized at 150 DPI with slight rotation (`2.5°`), subtle Gaussian noise, and an overlapping `"CONFIDENTIAL"` stamp—verifying that `parser.py` detects low digital text and routes the page to Tier 2/3.
  2. **Low-Contrast / Blurry UBO Table:** Rasterized noisy scan testing graceful degradation (`page_only` fallback -> `REVIEW_NEEDED`, never silent `PASS`).

### 7.2 Eval Runner (`evals/run_evals.py`)
Computes and outputs `eval_report.md` & `eval_report.json`:
- **Extraction F1** (field-level match vs Golden JSON).
- **Compliance Trap Recall** (must be `>= 0.95` — zero tolerance for missed `FAIL`s).
- **Citation Grounding Accuracy** (verifies returned `bbox` text actually contains the extracted value).
- **Risk-Coverage / Calibration Summary** (reports error interception rate vs. manual review rate across confidence thresholds).
- **Feedback Regression Pass Rate** (must be `100%` on promoted regression cases in `evals/feedback_cases/`).
- **PII Log Leakage Check** (scans run logs to verify 0 unmasked IBANs/DOBs).
- Exits with non-zero code if thresholds fail (used as CI gate in `.github/workflows/ci.yml`).

---

## 8. Human Override -> Eval Feedback Loop (`evals/sync_overrides.py`)

### 8.1 Structured Override Payload
`POST /api/cases/{case_id}/rules/{rule_id}/override` accepts:
```json
{
  "status": "PASS | FAIL | REVIEW_NEEDED",
  "category": "EXTRACTION_ERROR | FALSE_POSITIVE_RULE | POLICY_EXCEPTION | DOCUMENT_QUALITY",
  "reason": "Mandatory human explanation",
  "reviewer": "compliance_officer_id",
  "corrected_fields": {
    "billing_address": "Havnevej 16, 2100 Copenhagen"
  },
  "promote_to_eval": true
}
```
- `POLICY_EXCEPTION` overrides remain in the case audit log only and are **never** promoted to global eval ground truth (exceptions are case-specific, not system bugs).
- `EXTRACTION_ERROR`, `FALSE_POSITIVE_RULE`, and `DOCUMENT_QUALITY` overrides with `promote_to_eval: true` are queued as Eval Candidates.

### 8.2 Safe Export & Regression Lock-In
`python evals/sync_overrides.py` (and `POST /api/evals/export-overrides`):
1. Reads eligible overrides from the case database.
2. Runs a **PII Sanitization Check** (redacting or verifying synthetic-only markers on IBANs, DOBs, and personal names) before writing versioned regression fixtures into `evals/feedback_cases/{case_id}_{rule_id}.json`.
3. Each fixture stores: input extracted/parsed payload, `category`, `expected_rule_status`, `corrected_fields`, and `source_override_timestamp`.
4. `evals/run_evals.py` evaluates both `evals/dataset/` and `evals/feedback_cases/` on every CI run.

---

## 9. Phased Milestones
- **Milestone 1 (Core & Rules — DONE):** `core/schemas.py`, `domains/kyb/` (schemas, `ruleset.json`, `validators.py`), `evals/generate_synthetic_kyb.py`, and 100% passing unit tests for all 9 rules (plus conflicting legal form refinement).
- **Milestone 2 (Pipeline, Quality Router & API):** `core/parser.py` (per-page quality router + `PyMuPDF` + optional `Docling`), `core/llm/vision.py` (pluggable VLM adapter + offline mock mode), `provenance_mode` on `EvidenceSpan`, `core/extractor.py` (structured LLM + composite confidence + offline mock mode), `core/rule_engine.py`, `core/case_manager.py`, and FastAPI endpoints with structured overrides.
- **Milestone 3 (Evals, Feedback Loop & CI):** Add 2 degraded-scan cases to `generate_synthetic_kyb.py`, build `evals/sync_overrides.py`, update `evals/run_evals.py` (`eval_report.md` with Risk-Coverage table + Feedback Regression Pass Rate), and GitHub Actions CI workflow.
- **Milestone 4 (Forensic UI & Polish):** React + TypeScript split-screen UI with PDF bounding-box highlighting, parser-tier badges, structured HITL override modal, `"Sync Overrides to Eval Suite"` button, email draft, and Docker Compose one-command startup.