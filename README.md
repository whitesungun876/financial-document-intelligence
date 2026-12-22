# Financial Document Intelligence Platform

Checks the documents a company sends in when it opens a business account, and shows a reviewer exactly where a problem is on the page.

You upload three PDFs: a company registry extract, a declaration of beneficial owners (UBO) and a bank statement. The platform reads them, compares them against nine fixed rules and decides: **approved**, **rejected** or **manual review**.

![Two documents give different house numbers. The reviewer sees both addresses and the exact line in the PDF.](docs/images/review-conflict.jpg)

> **Status:** a working prototype, tested on synthetic documents only. It has not been evaluated with a real AI model yet, and it has no login, so keep it on your own computer.

## The idea

**AI reads, code decides.** A language model only turns documents into structured data and never makes a decision. Sums, dates, IBAN checksums and verdicts come from plain Python rules, so the same extracted data always gives the same result.

- **Every value has a source.** Each one is linked to its document, page and position. A value that isn't in the text it cites gets a confidence of 0.
- **Doubt goes to a person.** Unreadable pages, low confidence and text that only a vision model could read lead to manual review, not to an automatic approval.
- **Corrections become tests.** A reviewer's override can be exported, with personal data replaced, and is then checked on every change.

## How it works

```mermaid
flowchart LR
    A[3 PDFs] --> B[Read each page]
    B --> C[Extract values]
    C --> D[Apply 9 rules]
    D --> E[Reviewer]
    E -. corrections .-> F[Automated tests]
```

1. **Read each page.** Clean digital pages use the PDF's own text. Scans and complex tables go to layout OCR (optional) or a vision model.
2. **Extract values.** A language model fills in a fixed schema and cites the source of each value.
3. **Apply the rules.** The thresholds are in [`ruleset.json`](backend/domains/kyb/ruleset.json).
4. **Review.** A person sees the evidence, overrides results where needed and can draft a follow-up email.

| Rule | If it isn't met |
| :--- | :--- |
| All three documents are present | Fail |
| The company name matches in all documents | Fail; review if only the legal form differs, such as `ApS` and `A/S` |
| The registered address matches the bank's billing address | Review |
| Ownership adds up to 100% | Fail |
| Every owner with 25% or more has a date of birth and nationality | Fail |
| The bank statement is at most 90 days old | Fail |
| The registry extract is at most 180 days old | Fail |
| The IBAN format and checksum are valid | Fail |
| All important values were read with enough confidence | Review |

Any failure rejects the case, and anything to review sends it to a person. A failure that rests only on text from a vision model also goes to review.

## Try it

You need [Docker](https://docs.docker.com/get-started/get-docker/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). No API key is needed: by default everything runs offline with a built-in reader that only understands the synthetic documents.

**1. Create the sample documents**

```bash
uv run python evals/generate_synthetic_kyb.py
```

**2. Start the app**

```bash
docker compose up --build
```

**3. Check a case**

1. Open http://localhost:8000 and choose **New case**.
2. Drop in the three PDFs from `evals/dataset/case_09_address_house_number`.
3. Set **Check as of** to `2026-06-30`. The samples are dated around then and would otherwise be too old.
4. Choose **Run check**, then click a rule to see its evidence.

The other folders in `evals/dataset/` each show a different situation, such as a wrong IBAN, a missing document or ownership of only 98.5%.

### Scans

When only a vision model could read a page, the exact position is unknown. The reviewer then gets a notice to compare the values with the page instead of a highlight that might be wrong.

![A stamped, tilted scan: a yellow notice lists the values to compare with the page.](docs/images/review-scan.jpg)

This picture uses a prepared transcript. In offline mode, scans you upload yourself show up as unreadable and go to review.

## Development

```bash
uv sync                                    # install
uv run pytest backend/tests                # backend tests
uv run ruff check backend evals            # lint
uv run python evals/run_evals.py           # run all sample cases and check the quality limits
uv run uvicorn backend.api.main:app --reload
```

The interface needs Node.js 22.12 or newer. With the API running:

```bash
cd frontend
npm ci
npm run dev                                # http://localhost:5173
npm test
```

GitHub Actions runs the tests, the quality limits and a container build on every pull request.

| Folder | Contents |
| :--- | :--- |
| `backend/core/` | Reading, extraction, rule engine and cases, independent of the type of document |
| `backend/domains/kyb/` | Everything specific to company onboarding: schemas, prompts and rules |
| `backend/api/` | FastAPI routes |
| `frontend/` | React and TypeScript review interface |
| `evals/` | Sample generator, evaluation and exported corrections |

## More documentation

- [Usage guide](docs/USAGE.md): connecting an AI model, settings, API, overrides and evaluation
- [Specification](SPEC.md): requirements, schemas and milestones
- [Design decisions](docs/DECISIONS.md): why it is built this way
- [Engineering rules](AGENTS.md): conventions for people and AI agents working on the code

## Limitations

- **No real model has been evaluated.** The offline scores test the pipeline and the rules, not how well a model reads.
- **No login or user roles.** The reviewer's name is typed in and not verified.
- **Corrected values don't re-run the rules.** They are stored with the override and used as test data.
- **IBANs** are checked for format and checksum, not for each country's exact length.

A possible next step is a second type of case, insurance claims, using the same core.
