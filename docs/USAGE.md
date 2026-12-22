# Usage guide

For a first start, see the [README](../README.md). All commands run from the project folder.

- [Connect an AI model](#connect-an-ai-model)
- [Settings](#settings)
- [Docker](#docker)
- [Review interface](#review-interface)
- [API](#api)
- [Turn overrides into tests](#turn-overrides-into-tests)
- [Evaluation](#evaluation)

## Connect an AI model

By default, extraction runs offline and only understands the layouts of the synthetic PDFs. It finds nothing in other documents or in scans, so those cases are never approved.

To use a real model, set a provider before you start the app. **Document contents are then sent to that provider, and it costs money.**

```bash
export LLM_PROVIDER=anthropic
export VISION_PROVIDER=anthropic      # optional, reads scanned pages
```

Each provider's own SDK reads your credentials, for example from `ANTHROPIC_API_KEY`. The default vision model, `claude-opus-5-6`, requires 30-day data retention. Check that this is acceptable before you use real client documents, or choose another model.

For scans, you can also install layout OCR with `pip install docling`. It is not part of the Docker image.

## Settings

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `mock` | `mock`, `anthropic`, `bedrock` or `openai` |
| `LLM_MODEL` | `claude-sonnet-5-6` for `anthropic` | Model ID; required for `bedrock` and `openai` |
| `VISION_PROVIDER` | `mock` | Reads scanned pages: `mock` (reads nothing), `anthropic`, `bedrock` or `openai` |
| `VISION_MODEL` | `claude-opus-5-6` for `anthropic` | Model ID; required for `bedrock` and `openai` |
| `VISION_BASE_URL`, `VISION_API_KEY` | – | With `openai`: another OpenAI-compatible service, such as a self-hosted Qwen2.5-VL |
| `DATABASE_URL` | `sqlite:///kyb.db` | Any SQLAlchemy database URL |

## Docker

`docker compose up --build` builds the interface and starts everything on http://localhost:8000. The port is only open to your own computer. Set the variables above in your shell or in a `.env` file.

- Cases are kept in a Docker volume. `docker compose down` keeps them, and `docker compose down --volumes` deletes them.
- Exported overrides are written to `evals/feedback_cases/`. On Linux, user 1000 needs write access to that folder.

## Review interface

- **Click a rule** to open its document, scroll to the page and mark the evidence. If two documents disagree, the *View* buttons switch between them.
- **A yellow notice instead of a mark** means that only a vision model read the text, so its position is unknown.
- **Override result** records a new verdict with a category, a reason and, if needed, corrected values. The rules are not run again with corrected values.
- **Run again** starts from the documents and removes earlier overrides. The audit trail keeps them.
- **Audit trail** lists every step. From there you can also export promoted overrides of all cases.
- **Generate follow-up email** drafts a request for everything that failed. Nothing is sent.

To let the API serve the interface without Docker, run `npm ci && npm run build` in `frontend/` and restart the API. Fonts and PDF tools are served locally, so the browser contacts no other site.

## API

With the app running, interactive documentation is at http://localhost:8000/docs.

| Request | Purpose |
| :--- | :--- |
| `POST /api/cases` | Create a case |
| `GET /api/cases` | List the latest 200 cases |
| `GET /api/cases/{case_id}` | Documents, values, results, decision and audit log |
| `POST /api/cases/{case_id}/documents` | Upload one or more PDFs |
| `GET /api/cases/{case_id}/documents/{doc_id}/file` | Get an uploaded PDF |
| `POST /api/cases/{case_id}/run` | Read the documents and apply the rules |
| `POST /api/cases/{case_id}/rules/{rule_id}/override` | Override a result |
| `POST /api/cases/{case_id}/draft-email` | Draft the follow-up email |
| `POST /api/evals/export-overrides` | Export promoted overrides |

Run a case as of a certain date:

```bash
curl -X POST localhost:8000/api/cases/<case_id>/run \
  -H 'content-type: application/json' -d '{"reference_date": "2026-06-30"}'
```

Override a result:

```bash
curl -X POST localhost:8000/api/cases/<case_id>/rules/KYB_003_ADDRESS_MATCH/override \
  -H 'content-type: application/json' -d '{
    "status": "PASS",
    "category": "EXTRACTION_ERROR",
    "reason": "House number was misread",
    "reviewer": "reviewer-1",
    "corrected_fields": {"billing_address": "Havnevej 16, 2100 Copenhagen"},
    "promote_to_eval": true
  }'
```

`company_name` appears in two documents, so it needs a prefix, such as `company_registry.company_name`.

## Turn overrides into tests

Overrides with `"promote_to_eval": true` can be exported from the audit trail, through the API or with:

```bash
uv run python evals/sync_overrides.py
```

- **Personal data:** IBANs, birth dates and people's names are replaced by stand-ins. Quotes, reasons and reviewer names are left out. If personal data would remain, the override is skipped.
- **Read the files before you commit them.** Company names, registration numbers and addresses stay in.
- **`FALSE_POSITIVE_RULE`** without corrected values keeps the evaluation failing until the rule itself is fixed.
- **`POLICY_EXCEPTION`** is never exported.

## Evaluation

```bash
uv run python evals/run_evals.py          # offline, as in CI
uv run python evals/run_evals.py --live   # with the providers you set; costs money
```

This runs every sample case and every exported override, and writes `evals/eval_report.md` and `evals/eval_report.json`. It exits with code 1 if a limit is missed:

| Measure | Limit |
| :--- | :--- |
| Compliance trap recall: problems that were caught | at least 95%, and no missed `FAIL` |
| Extraction F1: values read correctly | at least 95% |
| Citation grounding: the cited position really shows the value | at least 95% |
| Exported overrides that pass | 100% |
| Personal data found in the logs | 0 |

Offline, the reader knows the sample layouts, and scans are read from prepared transcripts. The scores therefore test the pipeline and the rules, not how well a model reads.
