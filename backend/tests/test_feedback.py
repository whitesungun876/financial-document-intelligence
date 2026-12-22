import json
from datetime import date

import pytest

from backend.core.case_manager import EvalCandidate
from backend.core.feedback import FeedbackFixture, check_fixture, export_overrides
from backend.core.schemas import Case, Document
from backend.domains.kyb.pack import KYB_PACK

PACKS = {"kyb": KYB_PACK}
TODAY = date(2026, 6, 30)
WRONG_ADDRESS = "case_09_address_house_number"
ADDRESS_RULE = "KYB_003_ADDRESS_MATCH"
FIX = {"billing_address": "Havnevej 16, 2100 København Ø"}


@pytest.fixture
def candidate(load_golden):
    """An override of one rule, on the golden facts of a case."""

    def make(case_id=WRONG_ADDRESS, rule_id=ADDRESS_RULE, edit=None, **override):
        golden = load_golden(case_id)
        documents = [Document.model_validate(document) for document in golden["documents"]]
        if edit:
            edit({document.doc_type: document for document in documents})
        case = {"case_id": case_id, "domain": "kyb", "documents": documents}
        results = KYB_PACK.rule_engine.run(Case(**case), TODAY)
        result = next(result for result in results if result.rule_id == rule_id)
        result.human_override = {
            "status": "PASS",
            "category": "EXTRACTION_ERROR",
            "reason": "Anna Testesen confirmed it by phone",
            "reviewer": "reviewer-1",
            "corrected_fields": FIX,
            "promote_to_eval": True,
            "timestamp": "2026-07-01T08:00:00.000+00:00",
            **override,
        }
        return EvalCandidate(**case, run=1, reference_date=TODAY, result=result)

    return make


def load(directory, name):
    return FeedbackFixture.model_validate_json((directory / name).read_text(encoding="utf-8"))


def test_export_writes_a_replayable_fixture(tmp_path, candidate):
    report = export_overrides([candidate()], PACKS, tmp_path / "new")
    name = f"{WRONG_ADDRESS}_{ADDRESS_RULE}.json"
    assert report.model_dump() == {"exported": [name], "skipped": []}
    fixture = load(tmp_path / "new", name)
    assert fixture.fixture_version == 1
    assert fixture.category == "EXTRACTION_ERROR"
    assert fixture.expected_rule_status == "PASS"
    assert fixture.corrected_fields == FIX
    assert fixture.source_override_timestamp == "2026-07-01T08:00:00.000+00:00"
    assert len(fixture.documents) == 3
    assert check_fixture(fixture, PACKS) is None


def test_fixture_holds_no_personal_data_reason_reviewer_or_quote(tmp_path, candidate, load_golden):
    export_overrides([candidate()], PACKS, tmp_path)
    (path,) = tmp_path.iterdir()
    text = path.read_text(encoding="utf-8")
    personal = ("iban", "dob", "full_name", "directors")
    originals = [
        field["value"]
        for document in load_golden(WRONG_ADDRESS)["documents"]
        for field in document["fields"]
        if any(word in field["field_name"] for word in personal)
    ]
    assert len(originals) == 7 and None not in originals
    for value in [*originals, "confirmed it by phone", "reviewer-1"]:
        assert value not in text
    quotes = {
        field["evidence"]["quote"]
        for document in json.loads(text)["documents"]
        for field in document["fields"]
        if field["evidence"]
    }
    assert quotes == {"[redacted]"}


def owner_in_capitals(documents):
    documents["ubo_declaration"].field("shareholders[0].full_name").value = "ANNA  TESTESEN"


@pytest.mark.parametrize("edit", [None, owner_in_capitals])
def test_same_person_gets_the_same_label_in_every_document(tmp_path, candidate, edit):
    export_overrides([candidate(edit=edit)], PACKS, tmp_path)
    (path,) = tmp_path.iterdir()
    documents = {document.doc_type: document for document in load(tmp_path, path.name).documents}
    director = documents["company_registry"].field("directors[0]").value
    owner = documents["ubo_declaration"].field("shareholders[0].full_name").value
    assert director == owner == "Person 1"
    assert documents["company_registry"].field("directors[1]").value == "Person 2"


def test_corrected_personal_values_are_replaced_too(tmp_path, candidate):
    corrected = {"iban": "DK50 0040 0440 1162 43"}
    item = candidate("case_10_invalid_iban", "KYB_008_IBAN_VALIDITY", corrected_fields=corrected)
    export_overrides([item], PACKS, tmp_path)
    (path,) = tmp_path.iterdir()
    fixture = load(tmp_path, path.name)
    assert fixture.corrected_fields["iban"].endswith("9999 9999 9999 99")
    assert check_fixture(fixture, PACKS) is None


def test_corrected_field_that_was_not_extracted_is_added(tmp_path, candidate):
    corrected = {"shareholders[1].dob": "1975-09-03"}
    item = candidate(
        "case_08_missing_dob_30pct_owner", "KYB_005_UBO_THRESHOLD", corrected_fields=corrected
    )
    documents = {document.doc_type: document for document in item.documents}
    ubo = documents["ubo_declaration"]
    ubo.fields = [field for field in ubo.fields if field.field_name != "shareholders[1].dob"]
    assert export_overrides([item], PACKS, tmp_path).skipped == []
    (path,) = tmp_path.iterdir()
    assert check_fixture(load(tmp_path, path.name), PACKS) is None


def name_in_company(documents):
    documents["company_registry"].field("company_name").value = "Testesen Holding ApS"


def iban_in_address(documents):
    documents["bank_statement"].field("billing_address").value = "Vej 1, DK50 0040 0440 1162 43"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"category": "POLICY_EXCEPTION"}, "POLICY_EXCEPTION"),
        ({"category": "TYPO"}, "not a valid override"),
        ({"corrected_fields": {}}, "corrected_fields"),
        ({"edit": name_in_company}, "personal data"),
        ({"edit": iban_in_address}, "personal data"),
        ({"corrected_fields": {"billing_address": "c/o Bo Prøvemand"}}, "personal data"),
    ],
)
def test_unsafe_or_useless_override_is_skipped_with_a_reason(tmp_path, candidate, changes, reason):
    report = export_overrides([candidate(**changes)], PACKS, tmp_path)
    assert report.exported == []
    (skipped,) = report.skipped
    assert (skipped.case_id, skipped.rule_id) == (WRONG_ADDRESS, ADDRESS_RULE)
    assert reason in skipped.reason
    assert not any(word in skipped.reason for word in ("Testesen", "Prøvemand", "DK50"))
    assert list(tmp_path.iterdir()) == []


def test_correction_of_a_document_that_is_not_in_the_case_is_skipped(tmp_path, candidate):
    item = candidate("case_11_missing_bank_statement")
    (skipped,) = export_overrides([item], PACKS, tmp_path).skipped
    assert "bank_statement" in skipped.reason


def test_the_latest_run_of_a_case_wins(tmp_path, candidate):
    older, newer = candidate(status="FAIL"), candidate(status="PASS")
    report = export_overrides([older, newer], PACKS, tmp_path)
    assert len(report.exported) == 1
    assert load(tmp_path, report.exported[0]).expected_rule_status == "PASS"


@pytest.fixture
def fixture(tmp_path, candidate):
    export_overrides([candidate()], PACKS, tmp_path)
    (path,) = tmp_path.iterdir()
    return load(tmp_path, path.name)


def test_regression_is_reported_with_both_statuses(fixture):
    fixture.corrected_fields = {"billing_address": "Somewhere else 1"}
    assert check_fixture(fixture, PACKS) == "expected PASS, got REVIEW_NEEDED"


def test_uncorrected_false_positive_stays_red_until_the_rule_is_fixed(tmp_path, candidate):
    item = candidate(category="FALSE_POSITIVE_RULE", corrected_fields={})
    report = export_overrides([item], PACKS, tmp_path)
    problem = check_fixture(load(tmp_path, report.exported[0]), PACKS)
    assert problem == "expected PASS, got REVIEW_NEEDED"


def test_fixture_for_an_unknown_rule_or_domain_fails(fixture):
    unknown_rule = fixture.model_copy(update={"rule_id": "KYB_999"})
    assert "KYB_999" in check_fixture(unknown_rule, PACKS)
    unknown_domain = fixture.model_copy(update={"domain": "insurance"})
    assert "insurance" in check_fixture(unknown_domain, PACKS)


def test_fixture_with_personal_data_added_by_hand_fails(fixture):
    bank = next(d for d in fixture.documents if d.doc_type == "bank_statement")
    bank.field("iban").value = "DK50 0040 0440 1162 43"
    assert "not sanitized" in check_fixture(fixture, PACKS)
