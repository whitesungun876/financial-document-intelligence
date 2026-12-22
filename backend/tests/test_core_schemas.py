import pytest
from pydantic import ValidationError

from backend.core.schemas import Case, Document, EvidenceSpan, ExtractedField, RuleResult


def span(**overrides):
    values = {
        "document_id": "doc-1",
        "doc_type": "invoice",
        "page": 1,
        "bbox": [0.1, 0.2, 0.3, 0.4],
        "quote": "text",
    }
    return EvidenceSpan(**{**values, **overrides})


def test_evidence_span_accepts_the_full_page_as_bbox():
    assert span(bbox=[0.0, 0.0, 1.0, 1.0]).bbox == [0.0, 0.0, 1.0, 1.0]


def test_evidence_is_an_exact_box_unless_stated_otherwise():
    assert span().provenance_mode == "exact_bbox"
    with pytest.raises(ValidationError):
        span(provenance_mode="guessed")


def test_page_only_evidence_may_not_claim_a_position():
    assert span(provenance_mode="page_only", bbox=[0.0, 0.0, 1.0, 1.0]).page == 1
    with pytest.raises(ValidationError):
        span(provenance_mode="page_only")


def test_document_keeps_its_page_routes_through_json():
    document = Document(
        document_id="d",
        doc_type="bank",
        parser_tier_used={1: "digital_fast", 2: "vlm_vision"},
        routing_reasons={1: [], 2: ["no text"]},
    )
    assert Document.model_validate(document.model_dump(mode="json")) == document
    assert Document.model_validate_json(document.model_dump_json()) == document


def test_evidence_span_rejects_page_zero_because_pages_are_one_indexed():
    with pytest.raises(ValidationError):
        span(page=0)


@pytest.mark.parametrize(
    "bbox",
    [
        [0.1, 0.2, 0.3],
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [-0.01, 0.2, 0.3, 0.4],
        [0.1, 0.2, 72.0, 0.4],
        [0.3, 0.2, 0.1, 0.4],
        [0.1, 0.4, 0.3, 0.2],
        [0.1, 0.2, 0.1, 0.4],
        [float("nan"), 0.2, 0.3, 0.4],
    ],
    ids=["short", "long", "negative", "points", "x-flipped", "y-flipped", "zero-width", "nan"],
)
def test_evidence_span_rejects_bbox_that_is_not_a_normalized_rectangle(bbox):
    with pytest.raises(ValidationError):
        span(bbox=bbox)


def test_extracted_field_defaults_to_explicit_null_without_evidence():
    field = ExtractedField(field_name="iban", confidence=0.0)
    assert field.model_dump() == {
        "field_name": "iban",
        "value": None,
        "confidence": 0.0,
        "confidence_signals": {},
        "evidence": None,
    }


@pytest.mark.parametrize("confidence", [-0.01, 1.01, float("nan")])
def test_extracted_field_rejects_confidence_outside_unit_interval(confidence):
    with pytest.raises(ValidationError):
        ExtractedField(field_name="iban", confidence=confidence)


@pytest.mark.parametrize("change", [{"status": "MAYBE"}, {"severity": "SEVERE"}])
def test_rule_result_rejects_unknown_status_and_severity(change):
    values = {
        "rule_id": "R1",
        "rule_name": "Rule",
        "status": "PASS",
        "severity": "LOW",
        "message": "ok",
    }
    with pytest.raises(ValidationError):
        RuleResult(**{**values, **change})


def test_document_field_lookup_returns_none_when_field_was_not_extracted():
    iban = ExtractedField(field_name="iban", value="X", confidence=1.0)
    document = Document(document_id="doc-1", doc_type="bank", fields=[iban])
    assert document.field("iban") == iban
    assert document.field("currency") is None


def test_document_rejects_two_values_for_the_same_field():
    iban = ExtractedField(field_name="iban", value="X", confidence=1.0)
    with pytest.raises(ValidationError):
        Document(document_id="doc-1", doc_type="bank", fields=[iban, iban])


def test_case_finds_documents_by_type():
    bank = Document(document_id="b", doc_type="bank")
    case = Case(
        case_id="c", domain="kyb", documents=[Document(document_id="r", doc_type="reg"), bank]
    )
    assert case.documents_of_type("bank") == [bank]
    assert case.documents_of_type("other") == []


def test_case_survives_a_json_round_trip():
    field = ExtractedField(field_name="iban", value="X", confidence=0.9, evidence=span())
    case = Case(
        case_id="c",
        domain="kyb",
        documents=[Document(document_id="doc-1", doc_type="invoice", fields=[field])],
    )
    assert Case.model_validate_json(case.model_dump_json()) == case
