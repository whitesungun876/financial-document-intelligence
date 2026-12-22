import json
import logging
import shutil

import pymupdf
import pytest

from backend.core.extractor import Extractor
from backend.core.llm.client import LLMError
from backend.core.schemas import EvidenceSpan, ExtractedField
from evals import run_evals
from evals.run_evals import FieldOutcome, citation_holds, main, recorded_logs, risk_coverage

CLEAN = "case_01_clean_single_owner"
WRONG_IBAN = "case_10_invalid_iban"
BLURRY = "case_17_blurry_ubo_table"


@pytest.fixture
def evaluate(dataset, tmp_path):
    """Run the evals on copies of some cases. ``edit`` may change each golden file first."""

    def run(*case_ids, edit=None, arguments=(), feedback=None):
        folder = tmp_path / "dataset"
        for case_id in case_ids:
            shutil.copytree(dataset / case_id, folder / case_id)
            if edit:
                path = folder / case_id / "golden.json"
                golden = json.loads(path.read_text(encoding="utf-8"))
                edit(golden)
                path.write_text(json.dumps(golden), encoding="utf-8")
        feedback_dir = tmp_path / "feedback"
        feedback_dir.mkdir()
        for name, content in (feedback or {}).items():
            (feedback_dir / name).write_text(content, encoding="utf-8")
        paths = ["--dataset-dir", folder, "--feedback-dir", feedback_dir, "--output-dir", tmp_path]
        code = main([*map(str, paths), *arguments])
        report = json.loads((tmp_path / "eval_report.json").read_text(encoding="utf-8"))
        return code, report, (tmp_path / "eval_report.md").read_text(encoding="utf-8")

    return run


def failed_gates(report):
    return [gate["name"] for gate in report["gates"] if not gate["passed"]]


def field_of(golden, doc_type, name):
    document = next(d for d in golden["documents"] if d["doc_type"] == doc_type)
    return next(field for field in document["fields"] if field["field_name"] == name)


# --- Whole runs ----------------------------------------------------------------------


def test_full_offline_run_passes_every_gate(dataset, tmp_path, capsys):
    feedback = tmp_path / "none"
    code = main(
        ["--dry-run", "--dataset-dir", str(dataset), "--feedback-dir", str(feedback)]
        + ["--output-dir", str(tmp_path)]
    )
    report = json.loads((tmp_path / "eval_report.json").read_text(encoding="utf-8"))
    assert (code, failed_gates(report)) == (0, [])
    assert "PASSED" in capsys.readouterr().out
    assert report["mode"] == "offline"
    assert len(report["cases"]) == 17
    assert all(case["decision"] == case["expected_decision"] for case in report["cases"])

    assert report["traps"]["total"] == 15
    assert report["traps"]["recall"] == 1.0
    # The mock vision model misreads one share, so one value is wrong and one rule asks for review.
    assert report["extraction"]["wrong_fields"] == [
        f"{BLURRY} ubo_declaration.shareholders[1].ownership_pct"
    ]
    assert 0.99 < report["extraction"]["overall"]["f1"] < 1.0
    assert report["false_alarms"] == [f"{BLURRY} KYB_004_UBO_SUM: expected PASS, got REVIEW_NEEDED"]
    assert report["grounding"]["accuracy"] == 1.0
    assert report["grounding"]["checked"] > 200
    assert report["grounding"]["not_locatable"] == 15
    current = next(row for row in report["risk_coverage"] if row["current"])
    assert (current["threshold"], current["errors"], current["intercepted"]) == (0.8, 1, 1)
    assert report["pii"]["hits"] == 0
    assert report["pii"]["log_lines"] > 500


def test_missed_trap_fails_the_gate_and_is_named(evaluate):
    def expect_a_failure(golden):
        golden["expected_rules"]["KYB_004_UBO_SUM"] = "FAIL"

    code, report, markdown = evaluate(CLEAN, WRONG_IBAN, edit=expect_a_failure)
    assert code == 1
    assert failed_gates(report) == ["Compliance Trap Recall"]
    assert report["traps"]["recall"] == pytest.approx(1 / 3)
    assert f"{CLEAN} KYB_004_UBO_SUM: expected FAIL, got PASS" in markdown
    assert "FAILED" in markdown


def test_review_is_not_enough_where_a_failure_is_expected(evaluate):
    def expect_a_failure(golden):
        golden["expected_rules"]["KYB_003_ADDRESS_MATCH"] = "FAIL"

    code, report, _ = evaluate("case_09_address_house_number", edit=expect_a_failure)
    assert (code, report["traps"]["recall"]) == (1, 0.0)


def test_one_missed_failure_fails_the_gate_however_high_the_recall(evaluate):
    _, report, _ = evaluate(CLEAN)
    traps = {"total": 100, "recall": 0.99, "missed": ["x"], "missed_failures": 0}
    assert failed_gates({"gates": run_evals._gates(report | {"traps": traps})}) == []
    traps["missed_failures"] = 1
    gates = run_evals._gates(report | {"traps": traps})
    assert failed_gates({"gates": gates}) == ["Compliance Trap Recall"]


def test_wrong_and_missing_values_lower_the_f1(evaluate):
    def change_truth(golden):
        field_of(golden, "bank_statement", "currency")["value"] = "EUR"
        field_of(golden, "bank_statement", "iban")["value"] = None

    code, report, _ = evaluate(CLEAN, edit=change_truth)
    bank = report["extraction"]["bank_statement"]
    # 3 of 5 values are right; one is wrong; one should not exist: precision 3/5, recall 3/4.
    assert (bank["precision"], bank["recall"]) == (0.6, 0.75)
    assert bank["f1"] == pytest.approx(2 / 3)
    assert (code, failed_gates(report)) == (1, ["Extraction F1"])


def test_personal_data_in_the_logs_fails_without_repeating_it(evaluate, monkeypatch):
    original = Extractor.extract

    def leaky_extract(self, *args):
        document = original(self, *args)
        for field in document.fields:
            if field.field_name in ("iban", "shareholders[0].dob"):
                logging.getLogger("leaky").debug("read %s", field.value)
        return document

    monkeypatch.setattr(Extractor, "extract", leaky_extract)
    code, report, markdown = evaluate(CLEAN)
    assert (code, failed_gates(report)) == (1, ["PII Log Leakage"])
    assert report["pii"]["hits"] == 2
    assert report["pii"]["sources"] == {"leaky": 2}
    assert "1980-02-14" not in markdown + json.dumps(report)


def test_logs_of_a_library_that_sets_its_own_level_are_recorded():
    library = logging.getLogger("sqlalchemy")
    assert library.level > logging.DEBUG
    with recorded_logs() as lines:
        logging.getLogger("sqlalchemy.engine.Engine").info("a statement")
        library.debug("a detail")
    assert lines == [("sqlalchemy.engine.Engine", "a statement"), ("sqlalchemy", "a detail")]


def test_log_capture_leaves_the_logging_setup_as_it_was(evaluate):
    root, library = logging.getLogger(), logging.getLogger("sqlalchemy")
    before = (root.level, list(root.handlers), library.level)
    evaluate(CLEAN)
    assert (root.level, root.handlers, library.level) == before


def test_empty_dataset_is_an_error_and_not_a_pass(tmp_path):
    with pytest.raises(SystemExit, match="generate_synthetic_kyb"):
        main(["--dataset-dir", str(tmp_path), "--output-dir", str(tmp_path)])


# --- Feedback ------------------------------------------------------------------------


@pytest.fixture
def fixture_json(load_golden):
    def make(**changes):
        golden = load_golden("case_11_missing_bank_statement")
        values = {
            "case_id": "c1",
            "rule_id": "KYB_001_MISSING_DOCS",
            "domain": "kyb",
            "category": "FALSE_POSITIVE_RULE",
            "expected_rule_status": "FAIL",
            "reference_date": "2026-06-30",
            "documents": [
                {"document_id": d["document_id"], "doc_type": d["doc_type"]}
                for d in golden["documents"]
            ],
            "corrected_fields": {},
            "source_override_timestamp": "2026-07-01T08:00:00+00:00",
            **changes,
        }
        return json.dumps(values)

    return make


def test_feedback_cases_are_replayed(evaluate, fixture_json):
    code, report, _ = evaluate(CLEAN, feedback={"a.json": fixture_json()})
    assert (code, report["feedback"]["total"], report["feedback"]["pass_rate"]) == (0, 1, 1.0)


@pytest.mark.parametrize("broken", ["status", "category", "not json"])
def test_one_broken_feedback_case_fails_the_gate(evaluate, fixture_json, broken):
    bad = {
        "status": fixture_json(expected_rule_status="PASS"),
        "category": fixture_json(category="POLICY_EXCEPTION"),
        "not json": "{",
    }[broken]
    code, report, markdown = evaluate(CLEAN, feedback={"a.json": fixture_json(), "b.json": bad})
    assert (code, failed_gates(report)) == (1, ["Feedback Regression Pass Rate"])
    assert report["feedback"]["pass_rate"] == 0.5
    assert "b.json" in markdown


# --- Live mode -----------------------------------------------------------------------


def test_live_mode_needs_a_provider(evaluate, monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(SystemExit, match="LLM_PROVIDER"):
        evaluate(CLEAN, arguments=["--live"])


def test_provider_failure_counts_against_the_model(evaluate, monkeypatch):
    class BrokenLLM:
        name = "broken"

        def generate(self, **_):
            raise LLMError("The LLM request failed (status 503).")

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(run_evals, "create_llm", lambda provider, model: BrokenLLM())
    code, report, markdown = evaluate(WRONG_IBAN, arguments=["--live"])
    assert code == 1
    assert (report["mode"], report["extractor"]) == ("live", "broken")
    assert report["traps"]["recall"] == 0.0
    assert report["extraction"]["overall"]["f1"] == 0.0
    assert "Completed Runs" in failed_gates(report)
    assert "status 503" in markdown


def test_offline_mode_ignores_configured_providers(evaluate, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("VISION_PROVIDER", "anthropic")
    monkeypatch.setattr(run_evals, "create_llm", lambda *_: pytest.fail("called a provider"))
    monkeypatch.setattr(run_evals, "create_vision", lambda *_: pytest.fail("called a provider"))
    code, report, _ = evaluate(CLEAN)
    assert (code, report["extractor"], report["vision"]) == (0, "mock", "mock_vision")


# --- Single metrics ------------------------------------------------------------------


def outcome(confidence, correct):
    return FieldOutcome("c", "d", "f", "a", "a" if correct else "b", confidence, False)


def test_risk_coverage_counts_review_load_and_caught_errors():
    outcomes = [outcome(0.95, True), outcome(0.8, True), outcome(0.79, False), outcome(0.9, False)]
    rows = {row["threshold"]: row for row in risk_coverage(outcomes, current=0.8)}
    assert rows[0.8] == {
        "threshold": 0.8,
        "current": True,
        "reviewed": 1,
        "review_rate": 0.25,
        "errors": 2,
        "intercepted": 1,
        "interception_rate": 0.5,
        "error_rate_if_accepted": pytest.approx(1 / 3),
    }
    assert rows[0.95]["intercepted"] == 2
    assert rows[0.95]["reviewed"] == 3


def test_risk_coverage_without_errors_has_no_interception_rate():
    assert {row["interception_rate"] for row in risk_coverage([outcome(0.9, True)], 0.8)} == {None}


@pytest.fixture
def cited():
    def make(value, bbox=(0.1, 0.1, 0.5, 0.2), quote="Share 60.0%", mode="exact_bbox"):
        evidence = EvidenceSpan(
            document_id="d", doc_type="t", page=1, bbox=bbox, quote=quote, provenance_mode=mode
        )
        return ExtractedField(field_name="f", value=value, confidence=1, evidence=evidence)

    return make


@pytest.fixture
def share_pdf():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=100, height=100)
        page.insert_text((12, 16), "Share 60.0%", fontsize=5)
        page.insert_text((12, 60), "Other 40.0%", fontsize=5)
        yield pdf


def test_citation_is_checked_against_the_pdf_itself(cited, share_pdf):
    assert citation_holds(share_pdf, cited(60.0)) is True
    assert citation_holds(share_pdf, cited("Share")) is True
    assert citation_holds(share_pdf, cited(40.0)) is False
    assert citation_holds(share_pdf, cited(0.0)) is False
    # Wrong place, a quote that is not there, and a box around everything
    assert citation_holds(share_pdf, cited(60.0, bbox=(0.1, 0.5, 0.5, 0.7))) is False
    assert citation_holds(share_pdf, cited(60.0, quote="Share 60.0% of A")) is False
    assert citation_holds(share_pdf, cited(60.0, bbox=(0, 0, 1, 1))) is False


def test_value_without_citation_counts_as_wrong_and_scans_cannot_be_checked(cited, share_pdf):
    assert citation_holds(share_pdf, ExtractedField(field_name="f", value=1, confidence=1)) is False
    full_page = cited(60.0, bbox=(0, 0, 1, 1), mode="page_only")
    assert citation_holds(share_pdf, full_page) is None
    with pymupdf.open() as scan:
        scan.new_page()
        assert citation_holds(scan, cited(60.0, mode="ocr_snapped_bbox")) is None
