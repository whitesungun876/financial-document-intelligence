# Architecture Decision Records (ADR)

This document records the engineering rationale, regulatory baselines, and trade-offs behind the **Financial Document Intelligence Platform**.

---

## ADR-001: Neuro-Symbolic Separation (LLM Extraction vs. Deterministic Rules)
- **Context:** Financial compliance (KYB, AML, insurance underwriting) cannot tolerate arithmetic drift, hallucinated dates, or non-deterministic verdicts ("mostly right" is a regulatory failure).
- **Decision:** Strictly decouple probabilistic extraction from deterministic verification. LLMs are restricted to unstructured-to-structured JSON extraction (with bounding-box citations) and drafting human-readable follow-up emails. All math, date freshness, checksums, and cross-document comparisons execute in pure, unit-tested Python.
- **Consequences:** 100% reproducible rule verdicts, trivial mutation testing (22/22 injected bugs caught in M1), and clear auditability for compliance officers.

---

## ADR-002: Tiered LLM Routing & Data Residency
- **Context:** Relying on a single frontier model increases latency and cost; European fintechs and insurers also face strict GDPR / data residency constraints.
- **Decision:** Abstract LLM calls behind `core/llm/client.py` supporting OpenAI, Anthropic, and AWS Bedrock. Route native digital PDF extraction to fast, schema-enforced models (e.g., mini/Haiku/Sonnet tier), reserving heavier VLMs only for scanned/degraded documents.
- **Consequences:** Easy migration to EU-hosted Bedrock/Azure endpoints without touching domain logic.

---

## ADR-003: Threshold Taxonomy (Standards vs. Policies vs. Heuristics)
To avoid arbitrary "magic numbers," every threshold in `domains/kyb/ruleset.json` is explicitly classified:

| Rule / Threshold | Category | Rationale & Source |
| :--- | :--- | :--- |
| **IBAN Mod-97 Checksum** | Hard International Standard | ISO 13616 / ISO 7064 deterministic checksum. |
| **UBO Sum = 100% (±0.01)** | Mathematical Constraint | Equity must sum to 100%; `±0.01` allows standard rounding (e.g., `33.33% × 3`). |
| **UBO >= 25% Requires ID/DOB** | Regulatory Baseline | Aligned with FATF Recommendations and EU AMLD standard beneficial ownership threshold (configurable for high-risk jurisdictions requiring 10%). |
| **Bank ≤ 90d / Registry ≤ 180d** | Configurable Policy Default | Common CDD/KYB freshness windows in European fintech; externalized in `ruleset.json` so risk teams can adjust per client tier. |
| **Name Fuzzy Ratio >= 0.88** | Empirical Heuristic | Initial baseline for minor typos; intended to be tuned on hard-negative entity pairs. |
| **Compliance Recall >= 0.95** | Asymmetric Cost Gate | False Negatives (missed compliance violations) carry far higher regulatory cost than False Positives (routing to human review). |

---

## ADR-004: Composite Verification Confidence (Replacing Raw LLM Confidence)
- **Context:** Raw LLM self-reported confidence scores are notoriously poorly calibrated and prone to overconfidence on hallucinated values.
- **Decision:** Compute field confidence using verifiable hard signals: (1) **Grounding Match** (confirming the extracted string actually exists inside the cited `bbox` text), (2) **Format Validity** (ISO date, numeric range, IBAN pattern), and (3) **Parser/LLM score**. If Grounding Match fails, confidence drops to `0.0` and forces `REVIEW_NEEDED`.
- **Calibration:** The initial `0.80` review threshold is evaluated via a Risk-Coverage table in `evals/run_evals.py` to quantify the trade-off between error interception and human review workload.

---

## ADR-005: Conflicting Legal Forms vs. Missing Suffixes (`KYB_002`)
- **Context:** Stripping all legal suffixes (`ApS`, `A/S`, `Ltd`) blindly would allow `Nordic Tech ApS` and `Nordic Tech A/S` to pass as identical, even though they can be distinct legal entities in Denmark.
- **Decision:** Distinguish *omitted* suffixes (`Nordic Tech ApS` vs `NORDIC TECH` -> `PASS`) from *conflicting* explicit legal forms (`Nordic Tech ApS` vs `Nordic Tech A/S` -> `REVIEW_NEEDED`, severity `HIGH`).

---

## ADR-006: Lightweight MVP Stack vs. Production Roadmap
- **MVP Choice:** `FastAPI + Pydantic + PyMuPDF + SQLite + React` enables 1-minute local setup, zero cloud lock-in, and fast iteration.
- **Production Evolution Path:**
  - **Parsing:** Hybrid routing from `PyMuPDF` to **Docling** / **AWS Textract** for scanned PDFs and complex multi-page tables.
  - **UBO Graph:** Integrate **NetworkX** DAG traversal for multi-layered indirect corporate ownership.
  - **PII Protection:** Add **Microsoft Presidio** NER scanning in addition to regex masking for unstructured logs.
  - **Orchestration & Integration:** Expose verification as an **MCP Server (FastMCP)** and webhook endpoint; use **Temporal / LangGraph** for multi-day human approval pauses.
  - **Observability:** Connect **Langfuse / Arize Phoenix** to trace token cost, latency, and convert HITL overrides into regression test cases.