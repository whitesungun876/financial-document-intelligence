"""Run the whole pipeline on the synthetic cases and gate on the result.

Writes eval_report.md and eval_report.json. Exits with 1 if a gate fails.

Usage:
    python evals/run_evals.py             Offline: mock extraction and mock vision (used in CI)
    python evals/run_evals.py --dry-run   The same, spelled out
    python evals/run_evals.py --live      The providers from LLM_PROVIDER, VISION_PROVIDER etc.

The offline mode measures the pipeline and the rules, not how well a model reads. For that, use
--live, which sends the synthetic documents to the configured providers and costs money.
"""

import argparse
import json
import logging
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import pymupdf
from pydantic import ValidationError

from backend.core.case_manager import CaseManager, CaseState, Upload
from backend.core.docling_ocr import create_ocr
from backend.core.extractor import is_grounded
from backend.core.feedback import DEFAULT_FEEDBACK_DIR, FeedbackFixture, check_fixture
from backend.core.llm.client import LLMError, StructuredLLM, create_llm
from backend.core.llm.vision import MockVision, VisionModel, VisionPage, create_vision, image_key
from backend.core.parser import OcrEngine, compact_text, render_page
from backend.core.pii import PersonalValue, find_personal_data
from backend.core.schemas import ExtractedField
from backend.domains.registry import PACKS

EVALS_DIR = Path(__file__).resolve().parent

# SPEC.md sets the limits for traps, feedback and personal data. The other two are our own.
MIN_TRAP_RECALL = 0.95
MIN_EXTRACTION_F1 = 0.95
MIN_GROUNDING_ACCURACY = 0.95

THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)
STRICTNESS = {"PASS": 0, "REVIEW_NEEDED": 1, "FAIL": 2}
NOT_RUN = "NOT_RUN"


class FieldOutcome(NamedTuple):
    case_id: str
    doc_type: str
    name: str
    expected: Any
    actual: Any
    confidence: float
    is_scan: bool

    @property
    def correct(self) -> bool:
        if self.expected is None or self.actual is None:
            return self.expected is self.actual
        if isinstance(self.expected, float):
            return self.expected == self.actual
        return " ".join(str(self.expected).split()) == " ".join(str(self.actual).split())


class CaseRun(NamedTuple):
    folder: Path
    golden: dict[str, Any]
    state: CaseState | None  # None if the run failed
    error: str | None


# --- Running the pipeline ------------------------------------------------------------


def load_cases(dataset_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    paths = sorted(dataset_dir.glob("*/golden.json"))
    if not paths:
        raise SystemExit(f"No cases in {dataset_dir}. Run evals/generate_synthetic_kyb.py first.")
    return [(path.parent, json.loads(path.read_text(encoding="utf-8"))) for path in paths]


def prepared_vision(cases: Sequence[tuple[Path, dict[str, Any]]]) -> MockVision:
    """A mock vision model that returns the transcripts from the golden files."""
    transcripts = {}
    for folder, golden in cases:
        for document in golden["documents"]:
            for number, page in enumerate(document.get("mock_transcript", []), start=1):
                image = render_page((folder / document["filename"]).read_bytes(), number)
                transcripts[image_key(image)] = VisionPage.model_validate(page)
    return MockVision(transcripts)


def run_cases(
    cases: Sequence[tuple[Path, dict[str, Any]]],
    llm: StructuredLLM | None,
    vision: VisionModel,
    ocr: OcrEngine | None,
) -> list[CaseRun]:
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        manager = CaseManager(f"sqlite:///{folder}/evals.db", PACKS, llm, ocr, vision)
        for path, golden in cases:
            case_id = manager.create_case(golden["domain"]).case_id
            for document in golden["documents"]:
                data = (path / document["filename"]).read_bytes()
                upload = Upload(document["filename"], data, document["doc_type"])
                manager.add_documents(case_id, [upload])
            try:
                state = manager.run(case_id, date.fromisoformat(golden["reference_date"]))
                runs.append(CaseRun(path, golden, state, None))
            except LLMError as error:
                runs.append(CaseRun(path, golden, None, str(error)))
    return runs


class _Recorder(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[tuple[str, str]] = []  # Logger name and formatted record

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append((record.name, self.format(record)))


@contextmanager
def recorded_logs() -> Iterator[list[tuple[str, str]]]:
    """Everything that any library logs, down to DEBUG level."""
    root, recorder = logging.getLogger(), _Recorder()
    # Some libraries, such as SQLAlchemy, give their own loggers a higher level.
    loggers = [root, *(logging.getLogger(name) for name in list(root.manager.loggerDict))]
    levels = [(logger, logger.level) for logger in loggers if logger.level > logging.DEBUG]
    root.addHandler(recorder)
    for logger, _ in levels:
        logger.setLevel(logging.DEBUG)
    try:
        yield recorder.lines
    finally:
        for logger, level in levels:
            logger.setLevel(level)
        root.removeHandler(recorder)


# --- Metrics -------------------------------------------------------------------------


def field_outcomes(runs: Sequence[CaseRun]) -> list[FieldOutcome]:
    """Compare every field that is in the golden file or in the output."""
    outcomes = []
    for run in runs:
        actual_by_type = {d.doc_type: d.fields for d in run.state.documents} if run.state else {}
        for document in run.golden["documents"]:
            doc_type = document["doc_type"]
            expected = {field["field_name"]: field["value"] for field in document["fields"]}
            actual = {field.field_name: field for field in actual_by_type.get(doc_type, [])}
            for name in [*expected, *(name for name in actual if name not in expected)]:
                field = actual.get(name) or ExtractedField(field_name=name, confidence=0)
                outcomes.append(
                    FieldOutcome(
                        run.golden["case_id"],
                        doc_type,
                        name,
                        expected.get(name),
                        field.value,
                        field.confidence,
                        "mock_transcript" in document,
                    )
                )
    return outcomes


def f1_scores(outcomes: Sequence[FieldOutcome]) -> dict[str, Any]:
    """A wrong value costs both precision and recall."""
    right = sum(o.correct and o.expected is not None for o in outcomes)
    returned = sum(o.actual is not None for o in outcomes)
    wanted = sum(o.expected is not None for o in outcomes)
    return {
        "values": wanted,
        "precision": _share(right, returned),
        "recall": _share(right, wanted),
        "f1": _share(2 * right, returned + wanted),
    }


def extraction_report(outcomes: Sequence[FieldOutcome]) -> dict[str, Any]:
    groups = {
        "overall": outcomes,
        "digital": [o for o in outcomes if not o.is_scan],
        "scans": [o for o in outcomes if o.is_scan],
    }
    for doc_type in sorted({o.doc_type for o in outcomes}):
        groups[doc_type] = [o for o in outcomes if o.doc_type == doc_type]
    wrong = [f"{o.case_id} {o.doc_type}.{o.name}" for o in outcomes if not o.correct]
    return {name: f1_scores(group) for name, group in groups.items() if group} | {
        "wrong_fields": wrong
    }


def rule_report(runs: Sequence[CaseRun]) -> tuple[dict[str, Any], list[str]]:
    """Traps are the rules that must not pass. Caught means at least as strict as expected."""
    total, missed, missed_failures, false_alarms = 0, [], 0, []
    for run in runs:
        results = run.state.rule_results if run.state else []
        actual = {result.rule_id: result.status for result in results}
        for rule_id, expected in run.golden["expected_rules"].items():
            status = actual.get(rule_id, NOT_RUN)
            line = f"{run.golden['case_id']} {rule_id}: expected {expected}, got {status}"
            if expected == "PASS":
                if status != "PASS":
                    false_alarms.append(line)
                continue
            total += 1
            if STRICTNESS.get(status, -1) < STRICTNESS[expected]:
                missed.append(line)
                missed_failures += expected == "FAIL"
    traps = {
        "total": total,
        "recall": _share(total - len(missed), total),
        "missed": missed,
        "missed_failures": missed_failures,
    }
    return traps, false_alarms


def grounding_report(runs: Sequence[CaseRun]) -> dict[str, Any]:
    checks: Counter[bool | None] = Counter()
    wrong = []
    for run in runs:
        names = {document["doc_type"]: document["filename"] for document in run.golden["documents"]}
        for document in run.state.documents if run.state else []:
            with pymupdf.open(run.folder / names[document.doc_type]) as pdf:
                for field in document.fields:
                    if field.value is None:
                        continue
                    holds = citation_holds(pdf, field)
                    checks[holds] += 1
                    if holds is False:
                        case_id = run.golden["case_id"]
                        wrong.append(f"{case_id} {document.doc_type}.{field.field_name}")
    checked = checks[True] + checks[False]
    return {
        "checked": checked,
        "accuracy": _share(checks[True], checked),
        "wrong_citations": wrong,
        "not_locatable": checks[None],
    }


def citation_holds(pdf: pymupdf.Document, field: ExtractedField) -> bool | None:
    """Whether the PDF really shows the quote, and the value, inside the cited box.

    This reads the PDF again instead of trusting the parser. None means that there is no box or
    no text to check, as on a scan.
    """
    evidence = field.evidence
    if evidence is None:
        return False
    if evidence.provenance_mode == "page_only":
        return None
    page = pdf[evidence.page - 1]
    if not page.get_text().strip():
        return None
    width, height = page.rect.width, page.rect.height
    x0, y0, x1, y1 = evidence.bbox
    box = pymupdf.Rect(x0 * width, y0 * height, x1 * width, y1 * height)
    printed = page.get_textbox(box)
    if compact_text(printed) != compact_text(evidence.quote):
        return False
    if isinstance(field.value, int | float):
        return field.value in [float(number) for number in re.findall(r"\d+(?:\.\d+)?", printed)]
    return is_grounded(str(field.value), printed)


def risk_coverage(outcomes: Sequence[FieldOutcome], current: float) -> list[dict[str, Any]]:
    """For each review limit: how much people must check, and how many errors they would see."""
    errors = sum(not o.correct for o in outcomes)
    rows = []
    for threshold in sorted({*THRESHOLDS, current}):
        reviewed = [o for o in outcomes if o.confidence < threshold]
        intercepted = sum(not o.correct for o in reviewed)
        rows.append(
            {
                "threshold": threshold,
                "current": threshold == current,
                "reviewed": len(reviewed),
                "review_rate": _share(len(reviewed), len(outcomes)),
                "errors": errors,
                "intercepted": intercepted,
                "interception_rate": _share(intercepted, errors),
                "error_rate_if_accepted": _share(
                    errors - intercepted, len(outcomes) - len(reviewed)
                ),
            }
        )
    return rows


def feedback_report(feedback_dir: Path) -> dict[str, Any]:
    paths = sorted(feedback_dir.glob("*.json"))
    failed = []
    for path in paths:
        try:
            fixture = FeedbackFixture.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            problem = "not a valid fixture"
        else:
            problem = check_fixture(fixture, PACKS)
        if problem:
            failed.append(f"{path.name}: {problem}")
    passed = len(paths) - len(failed)
    return {"total": len(paths), "pass_rate": _share(passed, len(paths)), "failed": failed}


def pii_report(runs: Sequence[CaseRun], lines: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Look for the personal data of the cases in the application log and the audit log."""
    known = set()
    for run in runs:
        pack = PACKS[run.golden["domain"]]
        documents = [(d["doc_type"], d["fields"]) for d in run.golden["documents"]]
        if run.state:  # A misread value is personal data as well
            read = run.state.model_dump(mode="json")["documents"]
            documents += [(d["doc_type"], d["fields"]) for d in read]
        for doc_type, fields in documents:
            for field in fields:
                kind = pack.personal_kind(doc_type, field["field_name"])
                if kind and field["value"] is not None:
                    known.add(PersonalValue(kind, str(field["value"])))

    audit = [
        ("audit log", event.model_dump_json())
        for run in runs
        if run.state
        for event in run.state.audit_log
    ]
    by_source: dict[str, list[str]] = {}
    for source, line in [*lines, *audit]:
        by_source.setdefault(source, []).append(line)
    sources = {
        source: len(hits)
        for source, texts in by_source.items()
        if (hits := find_personal_data("\n".join(texts), known))
    }
    return {
        "log_lines": len(lines) + len(audit),
        "hits": sum(sources.values()),
        "sources": sources,
    }


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


# --- Report --------------------------------------------------------------------------


def evaluate(
    dataset_dir: Path,
    feedback_dir: Path,
    llm: StructuredLLM | None = None,
    vision: VisionModel | None = None,
    ocr: OcrEngine | None = None,
) -> dict[str, Any]:
    """Without a vision model, scans are read from the transcripts in the golden files."""
    cases = load_cases(dataset_dir)
    vision = vision or prepared_vision(cases)
    with recorded_logs() as lines:
        runs = run_cases(cases, llm, vision, ocr)

    outcomes = field_outcomes(runs)
    traps, false_alarms = rule_report(runs)
    report = {
        "extractor": llm.name if llm else "mock",
        "vision": vision.name,
        "layout_ocr": ocr is not None,
        "extraction": extraction_report(outcomes),
        "traps": traps,
        "false_alarms": false_alarms,
        "grounding": grounding_report(runs),
        "risk_coverage": risk_coverage(outcomes, _review_limit()),
        "feedback": feedback_report(feedback_dir),
        "pii": pii_report(runs, lines),
        "cases": [
            {
                "case_id": run.golden["case_id"],
                "expected_decision": run.golden["expected_decision"],
                "decision": run.state.decision if run.state else NOT_RUN,
                "error": run.error,
            }
            for run in runs
        ],
    }
    return {"gates": _gates(report)} | report


def _review_limit() -> float:
    """The confidence below which a rule asks for review today."""
    return next(
        rule.params["min_confidence"]
        for pack in PACKS.values()
        for rule in pack.rule_engine.rules
        if "min_confidence" in rule.params
    )


def _gates(report: dict[str, Any]) -> list[dict[str, Any]]:
    f1 = report["extraction"]["overall"]["f1"]
    traps, feedback, pii = report["traps"], report["feedback"], report["pii"]
    grounding = report["grounding"]["accuracy"]
    finished = sum(case["error"] is None for case in report["cases"])
    total = len(report["cases"])

    def gate(name: str, value: str, limit: str, passed: bool) -> dict[str, Any]:
        return {"name": name, "value": value, "limit": limit, "passed": passed}

    return [
        gate("Completed Runs", f"{finished} of {total}", "all", finished == total),
        gate(
            "Extraction F1",
            _percent(f1),
            f"at least {MIN_EXTRACTION_F1:.0%}",
            f1 is not None and f1 >= MIN_EXTRACTION_F1,
        ),
        gate(
            "Compliance Trap Recall",
            _percent(traps["recall"]),
            f"at least {MIN_TRAP_RECALL:.0%} and no missed FAIL",
            # A dataset without traps proves nothing, but single clean cases may be run alone.
            traps["recall"] is None
            or (traps["recall"] >= MIN_TRAP_RECALL and traps["missed_failures"] == 0),
        ),
        gate(
            "Citation Grounding Accuracy",
            _percent(grounding),
            f"at least {MIN_GROUNDING_ACCURACY:.0%}",
            grounding is None or grounding >= MIN_GROUNDING_ACCURACY,
        ),
        gate(
            "Feedback Regression Pass Rate",
            _percent(feedback["pass_rate"]) if feedback["total"] else "no cases yet",
            "100%",
            not feedback["failed"],
        ),
        gate(
            "PII Log Leakage",
            f"{pii['hits']} hits in {pii['log_lines']} lines",
            "0 hits",
            pii["hits"] == 0 and pii["log_lines"] > 0,
        ),
    ]


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def to_markdown(report: dict[str, Any]) -> str:
    passed = all(gate["passed"] for gate in report["gates"])
    parts = [
        "# Eval Report",
        f"**{'PASSED' if passed else 'FAILED'}** in {report['mode']} mode on "
        f"{len(report['cases'])} cases. Extraction: `{report['extractor']}`. "
        f"Vision: `{report['vision']}`. "
        f"Layout OCR: {'on' if report['layout_ocr'] else 'off'}.",
    ]
    if report["extractor"] == "mock":
        parts.append(
            "Offline mode checks the pipeline and the rules. Its extraction scores say nothing "
            "about how well a real model reads."
        )
    parts += [
        "## Gates",
        _table(
            ["Gate", "Result", "Limit", "Status"],
            [
                [gate["name"], gate["value"], gate["limit"], "pass" if gate["passed"] else "FAIL"]
                for gate in report["gates"]
            ],
        ),
        "## Extraction",
        _table(
            ["Documents", "Values", "Precision", "Recall", "F1"],
            [
                [
                    name,
                    scores["values"],
                    *(_percent(scores[k]) for k in ("precision", "recall", "f1")),
                ]
                for name, scores in report["extraction"].items()
                if name != "wrong_fields"
            ],
        ),
        _list("Wrong or missing values", report["extraction"]["wrong_fields"]),
        "## Compliance Rules",
        f"{report['traps']['total']} traps: rules that must not pass.",
        _list("Missed traps", report["traps"]["missed"]),
        _list("False alarms (should pass, but did not)", report["false_alarms"]),
        "## Citations",
        f"{report['grounding']['checked']} boxes were compared with the text in the PDF. "
        f"{report['grounding']['not_locatable']} values come from scans, where no box can be "
        "checked.",
        _list("Wrong citations", report["grounding"]["wrong_citations"]),
        "## Risk and Coverage",
        "What would happen if every value below a confidence limit went to a person. "
        "The limit in use is marked with *.",
        _table(
            ["Limit", "Sent to review", "Errors caught", "Errors left in accepted values"],
            [
                [
                    f"{row['threshold']:.2f}{' *' if row['current'] else ''}",
                    f"{row['reviewed']} ({_percent(row['review_rate'])})",
                    f"{row['intercepted']} of {row['errors']}",
                    _percent(row["error_rate_if_accepted"]),
                ]
                for row in report["risk_coverage"]
            ],
        ),
        "## Feedback Cases",
        f"{report['feedback']['total']} promoted overrides were replayed.",
        _list("Failed", report["feedback"]["failed"]),
        "## Personal Data in Logs",
        f"{report['pii']['log_lines']} log lines were searched at DEBUG level.",
        _list("Found in", [f"{name}: {n}" for name, n in report["pii"]["sources"].items()]),
        "## Cases",
        _table(
            ["Case", "Expected", "Decision"],
            [
                [case["case_id"], case["expected_decision"], case["error"] or case["decision"]]
                for case in report["cases"]
            ],
        ),
    ]
    return "\n\n".join(part for part in parts if part) + "\n"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def _list(title: str, items: list[str]) -> str:
    return f"{title}:\n\n" + "\n".join(f"- {item}" for item in items) if items else ""


# --- Command line --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the pipeline on the synthetic cases.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="offline with mocks (the default)")
    mode.add_argument("--live", action="store_true", help="call the configured providers")
    parser.add_argument("--dataset-dir", type=Path, default=EVALS_DIR / "dataset")
    parser.add_argument("--feedback-dir", type=Path, default=DEFAULT_FEEDBACK_DIR)
    parser.add_argument("--output-dir", type=Path, default=EVALS_DIR)
    args = parser.parse_args(argv)

    engines = _live_engines() if args.live else {}
    report = {"mode": "live" if args.live else "offline"} | evaluate(
        args.dataset_dir, args.feedback_dir, **engines
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    (args.output_dir / "eval_report.json").write_text(text, encoding="utf-8")
    (args.output_dir / "eval_report.md").write_text(to_markdown(report), encoding="utf-8")

    for gate in report["gates"]:
        status = "pass" if gate["passed"] else "FAIL"
        print(f"{status}  {gate['name']}: {gate['value']} (limit: {gate['limit']})")
    passed = all(gate["passed"] for gate in report["gates"])
    print(f"{'PASSED' if passed else 'FAILED'}. Report: {args.output_dir / 'eval_report.md'}")
    return 0 if passed else 1


def _live_engines() -> dict[str, Any]:
    env = os.environ.get
    if env("LLM_PROVIDER", "mock") == "mock":
        raise SystemExit("--live needs LLM_PROVIDER: anthropic, bedrock or openai.")
    vision = None
    if env("VISION_PROVIDER", "mock") != "mock":
        vision = create_vision(
            env("VISION_PROVIDER"),
            env("VISION_MODEL"),
            env("VISION_BASE_URL"),
            env("VISION_API_KEY"),
        )
    return {
        "llm": create_llm(env("LLM_PROVIDER"), env("LLM_MODEL")),
        "vision": vision,
        "ocr": create_ocr(),
    }


if __name__ == "__main__":
    raise SystemExit(main())
