"""Unit tests for the nine KYB rules: happy path, boundaries, malformed and null inputs."""

from datetime import date, timedelta

import pytest

from backend.core.schemas import Case, Document, EvidenceSpan, ExtractedField
from backend.domains.kyb.validators import (
    EVALUATORS,
    is_valid_iban,
    load_ruleset,
    name_similarity,
    split_legal_form,
)

REFERENCE_DATE = date(2026, 6, 30)
RULES = {rule.rule_id: rule for rule in load_ruleset()}

REGISTRY = {
    "company_name": "Nordic Tech ApS",
    "registration_number": "12345678",
    "registered_address": "Havnevej 16, 2100 København",
    "incorporation_date": "2019-03-04",
    "issue_date": "2026-06-01",
}
UBO = {
    "company_name": "Nordic Tech ApS",
    "declaration_date": "2026-06-01",
    "shareholders[0].full_name": "Test Person One",
    "shareholders[0].ownership_pct": 60.0,
    "shareholders[0].dob": "1980-01-02",
    "shareholders[0].nationality": "Danish",
    "shareholders[1].full_name": "Test Person Two",
    "shareholders[1].ownership_pct": 40.0,
    "shareholders[1].dob": "1985-03-04",
    "shareholders[1].nationality": "Swedish",
}
BANK = {
    "account_holder_name": "Nordic Tech ApS",
    "iban": "DK50 0040 0440 1162 43",
    "billing_address": "Havnevej 16, 2100 København",
    "statement_date": "2026-06-01",
    "currency": "DKK",
}
ABSENT = object()  # Marks a field that was never extracted, as opposed to an explicit null


def make_document(doc_type, values, confidence=None):
    confidence = confidence or {}
    fields = []
    for name, value in values.items():
        if value is ABSENT:
            continue
        evidence = None
        if value is not None:
            evidence = EvidenceSpan(
                document_id=f"{doc_type}-1",
                doc_type=doc_type,
                page=1,
                bbox=[0.1, 0.1, 0.5, 0.2],
                quote=str(value),
            )
        fields.append(
            ExtractedField(
                field_name=name,
                value=value,
                confidence=confidence.get(name, 0.99),
                evidence=evidence,
            )
        )
    return Document(document_id=f"{doc_type}-1", doc_type=doc_type, fields=fields)


def make_case(registry=None, ubo=None, bank=None, without=(), confidence=None):
    documents = [
        make_document("company_registry", {**REGISTRY, **(registry or {})}, confidence),
        make_document("ubo_declaration", {**UBO, **(ubo or {})}, confidence),
        make_document("bank_statement", {**BANK, **(bank or {})}, confidence),
    ]
    return Case(
        case_id="case-1",
        domain="kyb",
        documents=[document for document in documents if document.doc_type not in without],
    )


def evaluate(rule_id, case):
    rule = RULES[rule_id]
    return EVALUATORS[rule.evaluator](case, rule, REFERENCE_DATE)


def quotes(result):
    return [evidence.quote for evidence in result.evidences]


def ubo_with_percentages(*percentages):
    ubo = {name: value for name, value in UBO.items() if not name.startswith("shareholders")}
    for index, pct in enumerate(percentages):
        ubo[f"shareholders[{index}].full_name"] = f"Test Person {index}"
        ubo[f"shareholders[{index}].ownership_pct"] = pct
        ubo[f"shareholders[{index}].dob"] = "1980-01-02"
        ubo[f"shareholders[{index}].nationality"] = "Danish"
    return Case(case_id="case-1", domain="kyb", documents=[make_document("ubo_declaration", ubo)])


# --- Ruleset -------------------------------------------------------------------------


def test_ruleset_declares_the_nine_spec_rules_with_their_severities():
    assert {rule_id: rule.severity for rule_id, rule in RULES.items()} == {
        "KYB_001_MISSING_DOCS": "CRITICAL",
        "KYB_002_COMPANY_NAME": "HIGH",
        "KYB_003_ADDRESS_MATCH": "HIGH",
        "KYB_004_UBO_SUM": "CRITICAL",
        "KYB_005_UBO_THRESHOLD": "HIGH",
        "KYB_006_BANK_FRESHNESS": "HIGH",
        "KYB_007_REGISTRY_FRESHNESS": "MEDIUM",
        "KYB_008_IBAN_VALIDITY": "HIGH",
        "KYB_009_LOW_CONFIDENCE": "MEDIUM",
    }


@pytest.mark.parametrize("rule_id", RULES)
def test_clean_case_passes_every_rule_and_reports_the_rule_identity(rule_id):
    result = evaluate(rule_id, make_case())
    assert result.status == "PASS"
    assert (result.rule_id, result.rule_name, result.severity) == (
        rule_id,
        RULES[rule_id].rule_name,
        RULES[rule_id].severity,
    )


@pytest.mark.parametrize("rule_id", RULES)
def test_no_rule_passes_on_a_case_without_documents(rule_id):
    result = evaluate(rule_id, Case(case_id="empty", domain="kyb"))
    assert result.status == ("FAIL" if rule_id == "KYB_001_MISSING_DOCS" else "REVIEW_NEEDED")


@pytest.mark.parametrize(
    "rule_id",
    [
        "KYB_002_COMPANY_NAME",
        "KYB_003_ADDRESS_MATCH",
        "KYB_006_BANK_FRESHNESS",
        "KYB_008_IBAN_VALIDITY",
    ],
)
def test_two_documents_of_one_type_need_review_because_neither_is_known_to_be_current(rule_id):
    case = make_case()
    second = make_document("bank_statement", BANK).model_copy(update={"document_id": "bank-2"})
    case.documents.append(second)
    assert evaluate(rule_id, case).status == "REVIEW_NEEDED"


@pytest.mark.parametrize("rule_id", RULES)
def test_messages_never_contain_iban_or_date_of_birth(rule_id):
    broken = make_case(
        ubo={"shareholders[0].nationality": None, "shareholders[1].ownership_pct": 1.0},
        bank={"iban": "DK50 0040 0440 1162 44"},
        confidence={"iban": 0.1, "shareholders[0].dob": 0.1},
    )
    message = evaluate(rule_id, broken).message.replace(" ", "")
    assert "0040044011624" not in message
    assert "1980-01-02" not in message


# --- KYB_001 -------------------------------------------------------------------------


@pytest.mark.parametrize("doc_type", ["company_registry", "ubo_declaration", "bank_statement"])
def test_missing_docs_fails_and_names_the_missing_document(doc_type):
    result = evaluate("KYB_001_MISSING_DOCS", make_case(without=[doc_type]))
    assert result.status == "FAIL"
    assert doc_type in result.message


# --- KYB_002 -------------------------------------------------------------------------


SUFFIXES = RULES["KYB_002_COMPANY_NAME"].params["legal_suffixes"]


@pytest.mark.parametrize(
    ("name", "legal_form"),
    [
        ("Nordic Tech ApS", "aps"),
        ("NORDIC TECH", None),
        ("Nordic Tech A/S", "a/s"),
        ("Nordic Tech, Ltd.", "ltd"),
        ("Nordic Tech Inc.", "inc"),
        ("  nordic   tech  aps ", "aps"),
    ],
)
def test_company_name_splits_into_base_name_and_legal_form(name, legal_form):
    assert split_legal_form(name, SUFFIXES) == ("nordic tech", legal_form)


@pytest.mark.parametrize("name", ["Incident Labs", "Limited Edition Books", "Altd"])
def test_suffix_letters_inside_words_are_not_a_legal_form(name):
    assert split_legal_form(name, SUFFIXES) == (name.lower(), None)


def test_name_similarity_does_not_depend_on_argument_order():
    left, right = "tide", "diet"
    assert name_similarity(left, right) == name_similarity(right, left)


@pytest.mark.parametrize("other_form", ["A/S", "Ltd", "Inc."])
def test_conflicting_legal_forms_need_review_with_all_spans(other_form):
    other = f"Nordic Tech {other_form}"
    result = evaluate("KYB_002_COMPANY_NAME", make_case(bank={"account_holder_name": other}))
    assert result.status == "REVIEW_NEEDED"
    assert "legal form" in result.message
    assert quotes(result) == ["Nordic Tech ApS", "Nordic Tech ApS", other]


def test_conflicting_legal_forms_are_found_when_the_third_document_omits_the_form():
    case = make_case(
        registry={"company_name": "Nordic Tech"}, bank={"account_holder_name": "Nordic Tech A/S"}
    )
    assert evaluate("KYB_002_COMPANY_NAME", case).status == "REVIEW_NEEDED"


def test_different_companies_fail_even_when_their_legal_forms_also_conflict():
    case = make_case(bank={"account_holder_name": "Completely Different A/S"})
    assert evaluate("KYB_002_COMPANY_NAME", case).status == "FAIL"


def test_company_name_passes_when_one_document_omits_the_suffix():
    result = evaluate(
        "KYB_002_COMPANY_NAME", make_case(bank={"account_holder_name": "NORDIC TECH"})
    )
    assert result.status == "PASS"


@pytest.mark.parametrize(
    ("length", "expected"),
    [(25, "REVIEW_NEEDED"), (23, "FAIL")],
    ids=["ratio-0.88", "ratio-0.87"],
)
def test_company_name_ratio_boundary(length, expected):
    # Names of equal length that differ in their last 3 characters: ratio (length - 3) / length.
    original = "abcdefghijklmnopqrstuvwxy"[:length]
    changed = original[:-3] + "000"
    case = make_case(
        registry={"company_name": original},
        ubo={"company_name": original},
        bank={"account_holder_name": changed},
    )
    result = evaluate("KYB_002_COMPANY_NAME", case)
    assert result.status == expected
    assert quotes(result) == [original, original, changed]


@pytest.mark.parametrize("name", [None, ABSENT, "", "  ", "...", 42])
def test_company_name_needs_review_when_one_name_is_unusable(name):
    case = make_case(ubo={"company_name": name})
    assert evaluate("KYB_002_COMPANY_NAME", case).status == "REVIEW_NEEDED"


def test_company_name_still_fails_on_a_conflict_when_a_third_name_is_missing():
    case = make_case(
        ubo={"company_name": None}, bank={"account_holder_name": "Completely Different"}
    )
    assert evaluate("KYB_002_COMPANY_NAME", case).status == "FAIL"


# --- KYB_003 -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "address", ["HAVNEVEJ 16 2100 KØBENHAVN", "Havnevej  16,\n2100   København."]
)
def test_address_match_ignores_case_whitespace_and_punctuation(address):
    case = make_case(bank={"billing_address": address})
    assert evaluate("KYB_003_ADDRESS_MATCH", case).status == "PASS"


def test_address_house_number_mismatch_needs_review_with_both_spans():
    case = make_case(bank={"billing_address": "Havnevej 18, 2100 København"})
    result = evaluate("KYB_003_ADDRESS_MATCH", case)
    assert result.status == "REVIEW_NEEDED"
    assert quotes(result) == ["Havnevej 16, 2100 København", "Havnevej 18, 2100 København"]


def test_address_punctuation_does_not_merge_separate_numbers():
    case = make_case(
        registry={"registered_address": "Havnevej 1-6"}, bank={"billing_address": "Havnevej 16"}
    )
    assert evaluate("KYB_003_ADDRESS_MATCH", case).status == "REVIEW_NEEDED"


@pytest.mark.parametrize("address", [None, ABSENT, "", ",.", 16])
def test_address_needs_review_when_both_sides_are_equally_unusable(address):
    case = make_case(registry={"registered_address": address}, bank={"billing_address": address})
    assert evaluate("KYB_003_ADDRESS_MATCH", case).status == "REVIEW_NEEDED"


# --- KYB_004 -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("percentages", "expected"),
    [
        ((100.0,), "PASS"),
        ((33.33, 33.33, 33.34), "PASS"),
        ((60.0, 39.99), "PASS"),
        ((60.0, 40.01), "PASS"),
        ((60.0, 39.989), "FAIL"),
        ((60.0, 40.011), "FAIL"),
        ((58.5, 40.0), "FAIL"),
        ((60, "40.0"), "PASS"),
        ((0.1,) * 1000, "PASS"),
    ],
)
def test_ubo_sum_tolerance(percentages, expected):
    assert evaluate("KYB_004_UBO_SUM", ubo_with_percentages(*percentages)).status == expected


def test_ubo_sum_failure_reports_the_sum_and_every_contributing_span():
    result = evaluate("KYB_004_UBO_SUM", ubo_with_percentages(58.5, 40.0))
    assert "98.5" in result.message
    assert quotes(result) == ["58.5", "40.0"]


@pytest.mark.parametrize("bad", [None, ABSENT, "", "forty", float("nan"), float("inf"), True, []])
def test_ubo_sum_needs_review_when_a_percentage_is_unusable(bad):
    assert evaluate("KYB_004_UBO_SUM", ubo_with_percentages(100.0, bad)).status == "REVIEW_NEEDED"


def test_ubo_sum_needs_review_when_impossible_percentages_cancel_out():
    assert evaluate("KYB_004_UBO_SUM", ubo_with_percentages(110.0, -10.0)).status == "REVIEW_NEEDED"


def test_ubo_sum_needs_review_when_no_shareholders_were_extracted():
    assert evaluate("KYB_004_UBO_SUM", ubo_with_percentages()).status == "REVIEW_NEEDED"


# --- KYB_005 -------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["dob", "nationality"])
@pytest.mark.parametrize("empty", [None, ABSENT, "", "  "])
def test_ubo_threshold_fails_when_an_identity_field_is_missing_at_exactly_25(missing, empty):
    case = make_case(
        ubo={"shareholders[1].ownership_pct": 25.0, f"shareholders[1].{missing}": empty}
    )
    result = evaluate("KYB_005_UBO_THRESHOLD", case)
    assert result.status == "FAIL"
    assert "Test Person Two" in result.message
    assert {"dob": "date of birth", "nationality": "nationality"}[missing] in result.message
    assert "Test Person Two" in quotes(result)
    assert "Test Person One" not in quotes(result)


def test_ubo_threshold_ignores_missing_identity_just_below_25():
    case = make_case(ubo={"shareholders[1].ownership_pct": 24.99, "shareholders[1].dob": None})
    assert evaluate("KYB_005_UBO_THRESHOLD", case).status == "PASS"


@pytest.mark.parametrize("pct", [None, ABSENT, "forty", -30.0])
def test_ubo_threshold_needs_review_when_identity_is_missing_and_ownership_unusable(pct):
    case = make_case(ubo={"shareholders[1].ownership_pct": pct, "shareholders[1].dob": None})
    assert evaluate("KYB_005_UBO_THRESHOLD", case).status == "REVIEW_NEEDED"


def test_ubo_threshold_failure_outranks_another_unusable_shareholder():
    case = make_case(
        ubo={
            "shareholders[0].ownership_pct": None,
            "shareholders[0].dob": None,
            "shareholders[1].dob": None,
        }
    )
    assert evaluate("KYB_005_UBO_THRESHOLD", case).status == "FAIL"


def test_ubo_threshold_needs_review_when_no_shareholders_were_extracted():
    assert evaluate("KYB_005_UBO_THRESHOLD", ubo_with_percentages()).status == "REVIEW_NEEDED"


# --- KYB_006 and KYB_007 -------------------------------------------------------------

FRESHNESS = [
    ("KYB_006_BANK_FRESHNESS", "bank", "statement_date", 90),
    ("KYB_007_REGISTRY_FRESHNESS", "registry", "issue_date", 180),
]


@pytest.mark.parametrize(("rule_id", "document", "field", "limit"), FRESHNESS)
@pytest.mark.parametrize(("extra_days", "expected"), [(0, "PASS"), (1, "FAIL")])
def test_freshness_boundary(rule_id, document, field, limit, extra_days, expected):
    issued = (REFERENCE_DATE - timedelta(days=limit + extra_days)).isoformat()
    result = evaluate(rule_id, make_case(**{document: {field: issued}}))
    assert result.status == expected
    assert quotes(result) == [issued]


@pytest.mark.parametrize(("rule_id", "document", "field", "limit"), FRESHNESS)
def test_freshness_accepts_a_document_issued_on_the_reference_date(rule_id, document, field, limit):
    case = make_case(**{document: {field: REFERENCE_DATE}})
    assert evaluate(rule_id, case).status == "PASS"


@pytest.mark.parametrize(("rule_id", "document", "field", "limit"), FRESHNESS)
@pytest.mark.parametrize(
    "value", [None, ABSENT, "", "soon", "2026-02-30", "01/06/2026", 20260601, "2026-07-01"]
)
def test_freshness_needs_review_when_date_is_unusable_or_in_the_future(
    rule_id, document, field, limit, value
):
    case = make_case(**{document: {field: value}})
    assert evaluate(rule_id, case).status == "REVIEW_NEEDED"


# --- KYB_008 -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "iban",
    [
        "DK5000400440116243",
        "GB82 WEST 1234 5698 7654 32",
        "de89370400440532013000",
        "NO9386011117947",
    ],
)
def test_published_example_ibans_are_valid(iban):
    assert is_valid_iban(iban)


@pytest.mark.parametrize(
    "iban",
    [
        "DK5000400440116244",
        "DK5000400440112643",
        "DK50",
        "",
        "5000400440116243DK",
        "DK50-0040-0440-1162-43",
        "DK５０00400440116243",
        "DK" + "0" * 40,
    ],
    ids=["digit", "transposed", "short", "empty", "order", "dashes", "fullwidth", "long"],
)
def test_malformed_or_corrupted_ibans_are_invalid(iban):
    assert not is_valid_iban(iban)


def test_iban_with_out_of_range_check_digits_is_invalid():
    # Mod-97 alone accepts 99 wherever 02 is correct; ISO 13616 only issues 02 to 98.
    bban = next(
        f"{number:014d}"
        for number in range(1000)
        if int(f"{number:014d}" + "1320" + "02") % 97 == 1
    )
    assert is_valid_iban(f"DK02{bban}")
    assert not is_valid_iban(f"DK99{bban}")


@pytest.mark.parametrize("iban", ["DK50 0040 0440 1162 44", "not an iban"])
def test_iban_rule_fails_on_a_bad_iban_and_points_at_it(iban):
    result = evaluate("KYB_008_IBAN_VALIDITY", make_case(bank={"iban": iban}))
    assert result.status == "FAIL"
    assert quotes(result) == [iban]


@pytest.mark.parametrize("iban", [None, ABSENT, "", 5000400440116243])
def test_iban_rule_needs_review_when_no_iban_was_read(iban):
    case = make_case(bank={"iban": iban})
    assert evaluate("KYB_008_IBAN_VALIDITY", case).status == "REVIEW_NEEDED"


# --- KYB_009 -------------------------------------------------------------------------


@pytest.mark.parametrize(("confidence", "expected"), [(0.80, "PASS"), (0.79, "REVIEW_NEEDED")])
def test_low_confidence_boundary(confidence, expected):
    case = make_case(confidence={"iban": confidence})
    assert evaluate("KYB_009_LOW_CONFIDENCE", case).status == expected


def test_low_confidence_covers_every_shareholder_and_points_at_the_field():
    case = make_case(confidence={"shareholders[1].ownership_pct": 0.5})
    result = evaluate("KYB_009_LOW_CONFIDENCE", case)
    assert result.status == "REVIEW_NEEDED"
    assert "shareholders[1].ownership_pct" in result.message
    assert quotes(result) == ["40.0"]


def test_low_confidence_ignores_fields_no_rule_depends_on():
    case = make_case(confidence={"currency": 0.1})
    assert evaluate("KYB_009_LOW_CONFIDENCE", case).status == "PASS"


def test_low_confidence_flags_an_uncertain_null():
    case = make_case(bank={"iban": None}, confidence={"iban": 0.2})
    assert evaluate("KYB_009_LOW_CONFIDENCE", case).status == "REVIEW_NEEDED"


def test_failed_grounding_needs_review_even_when_confidence_looks_high():
    case = make_case()
    iban = case.documents_of_type("bank_statement")[0].field("iban")
    iban.confidence_signals = {"grounding_match": False}
    result = evaluate("KYB_009_LOW_CONFIDENCE", case)
    assert result.status == "REVIEW_NEEDED"
    assert "iban" in result.message


def test_unread_page_needs_review_because_it_may_hold_more_facts():
    case = make_case()
    case.documents_of_type("ubo_declaration")[0].unreadable_pages = [2]
    result = evaluate("KYB_009_LOW_CONFIDENCE", case)
    assert result.status == "REVIEW_NEEDED"
    assert "ubo_declaration page 2" in result.message
