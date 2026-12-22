import subprocess
import sys
from datetime import date
from itertools import product

import pytest

from backend.core.rule_engine import RuleEngine, decide, effective_status
from backend.core.schemas import Case, EvidenceSpan, RuleDefinition, RuleResult

TODAY = date(2026, 6, 30)


def definition(rule_id, evaluator="fixed", **params):
    return RuleDefinition(
        rule_id=rule_id,
        rule_name=rule_id,
        type="toy",
        severity="LOW",
        evaluator=evaluator,
        params=params,
    )


def result(status, override=None):
    return RuleResult(
        rule_id="R",
        rule_name="R",
        status=status,
        severity="LOW",
        message="",
        human_override={"status": override} if override else None,
    )


def fixed(case, rule, reference_date):
    """Toy evaluator: returns the status from its params and echoes its inputs."""
    return RuleResult(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        status=rule.params["status"],
        severity=rule.severity,
        message=f"{case.case_id} {reference_date}",
    )


def test_engine_runs_every_rule_in_order_with_its_params_case_and_date():
    engine = RuleEngine(
        [definition("R1", status="PASS"), definition("R2", status="FAIL")], {"fixed": fixed}
    )
    results = engine.run(Case(case_id="c1", domain="toy"), TODAY)
    assert [(r.rule_id, r.status, r.message) for r in results] == [
        ("R1", "PASS", "c1 2026-06-30"),
        ("R2", "FAIL", "c1 2026-06-30"),
    ]


def run_with_evidence(status, *modes):
    """Run one rule that returns this status, with one piece of evidence per provenance mode."""

    def evaluator(case, rule, reference_date):
        evidences = [
            EvidenceSpan(
                document_id="d",
                doc_type="toy",
                page=1,
                bbox=[0, 0, 1, 1],
                quote="x",
                provenance_mode=mode,
            )
            for mode in modes
        ]
        return result(status).model_copy(update={"evidences": evidences, "message": "Too old."})

    engine = RuleEngine([definition("R")], {"fixed": evaluator})
    return engine.run(Case(case_id="c1", domain="toy"), TODAY)[0]


@pytest.mark.parametrize("modes", [["page_only"], ["exact_bbox", "page_only"]])
def test_failure_on_unverified_vision_text_goes_to_review_and_says_why(modes):
    checked = run_with_evidence("FAIL", *modes)
    assert checked.status == "REVIEW_NEEDED"
    assert checked.message.startswith("Too old.") and "vision model" in checked.message
    assert len(checked.evidences) == len(modes)
    assert decide([checked]) == "MANUAL_REVIEW"


@pytest.mark.parametrize(
    ("status", "modes"),
    [
        ("FAIL", []),
        ("FAIL", ["exact_bbox"]),
        ("FAIL", ["ocr_snapped_bbox"]),
        ("PASS", ["page_only"]),
        ("REVIEW_NEEDED", ["page_only"]),
    ],
)
def test_other_results_are_left_as_they_are(status, modes):
    checked = run_with_evidence(status, *modes)
    assert (checked.status, checked.message) == (status, "Too old.")


def test_engine_rejects_a_rule_whose_evaluator_does_not_exist():
    with pytest.raises(ValueError, match="missing_function"):
        RuleEngine([definition("R1", evaluator="missing_function")], {"fixed": fixed})


def test_engine_rejects_duplicate_rule_ids():
    with pytest.raises(ValueError, match="R1"):
        RuleEngine([definition("R1"), definition("R1")], {"fixed": fixed})


def test_engine_rejects_an_empty_ruleset_because_it_would_approve_everything():
    with pytest.raises(ValueError):
        RuleEngine([], {})


@pytest.mark.parametrize("statuses", list(product(["PASS", "FAIL", "REVIEW_NEEDED"], repeat=2)))
def test_decision_follows_the_worst_status(statuses):
    expected = "APPROVED"
    if "REVIEW_NEEDED" in statuses:
        expected = "MANUAL_REVIEW"
    if "FAIL" in statuses:
        expected = "REJECTED"
    assert decide([result(status) for status in statuses]) == expected


def test_decision_without_results_is_refused():
    with pytest.raises(ValueError):
        decide([])


@pytest.mark.parametrize(
    ("status", "override", "expected"),
    [
        ("FAIL", "PASS", "APPROVED"),
        ("REVIEW_NEEDED", "PASS", "APPROVED"),
        ("REVIEW_NEEDED", "FAIL", "REJECTED"),
        ("PASS", "FAIL", "REJECTED"),
    ],
)
def test_human_override_replaces_the_machine_status(status, override, expected):
    overridden = result(status, override)
    assert effective_status(overridden) == override
    assert decide([overridden]) == expected


def test_core_does_not_import_any_domain_pack():
    code = (
        "import sys, backend.core.parser, backend.core.extractor, backend.core.rule_engine, "
        "backend.core.case_manager; "
        "print([m for m in sys.modules if m.startswith('backend.domains')])"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert output.stdout.strip() == "[]", output.stderr
