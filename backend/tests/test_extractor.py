import json
from datetime import date

import pytest
from pydantic import BaseModel, Field

from backend.core.extractor import DocumentSpec, Extractor, RawExtraction, RawField
from backend.core.parser import ParsedDocument, TextChunk, parse_pdf
from backend.domains.kyb.pack import KYB_PACK

GOLDEN_CASES = [
    "case_01_clean_single_owner",
    "case_02_clean_two_owners",
    "case_03_clean_oldest_allowed_documents",
    "case_04_clean_rounded_thirds",
    "case_05_clean_minor_owner_without_dob",
    "case_06_expired_bank_statement",
    "case_07_ubo_sum_98_5",
    "case_08_missing_dob_30pct_owner",
    "case_09_address_house_number",
    "case_10_invalid_iban",
    "case_11_missing_bank_statement",
    "case_12_company_suffix_variation",
    "case_13_stale_registry_extract",
    "case_14_different_company",
    "case_15_conflicting_legal_form",
]


class Item(BaseModel):
    label: str | None = None
    share: float | None = None


class Facts(BaseModel):
    title: str | None = None
    issued: date | None = None
    code: str | None = None
    tags: list[str] = Field(default_factory=list)
    items: list[Item] = Field(default_factory=list)


class CannedLLM:
    """Stands in for a provider: returns prepared fields and records what it was asked."""

    name = "canned"

    def __init__(self, *fields):
        self.fields = [RawField(**field) for field in fields]
        self.calls = []

    def generate(self, *, system, prompt, response_model):
        self.calls.append((system, prompt))
        return response_model(fields=self.fields)


def extract(chunk_text, *fields, **chunk_changes):
    parsed = ParsedDocument(
        page_count=1,
        chunks=[
            TextChunk(
                chunk_id="p1_c1",
                page=1,
                text=chunk_text,
                **{"bbox": [0.1, 0.1, 0.5, 0.2], **chunk_changes},
            )
        ],
    )
    spec = DocumentSpec(
        facts_model=Facts,
        prompt="Read the toy document.",
        classify_keywords=("toy",),
        mock_reader=lambda parsed: RawExtraction(fields=[]),
        format_checks={"code": lambda text: text.startswith("X")},
    )
    return Extractor(CannedLLM(*fields)).extract(parsed, spec, "doc-1", "toy")


def raw(name, value, *, chunk="p1_c1", confidence=0.95):
    return {
        "field_name": name,
        "value": value,
        "evidence_chunk_id": chunk,
        "confidence": confidence,
    }


# --- Evidence and grounding ----------------------------------------------------------


def test_grounded_value_keeps_its_confidence_and_cites_the_chunk():
    field = extract("Title: Nordic Tech", raw("title", "Nordic Tech")).field("title")
    assert field.value == "Nordic Tech"
    assert field.confidence == 0.95
    assert field.confidence_signals == {
        "grounding_match": True,
        "format_valid": True,
        "ocr_conf": 1.0,
        "llm_confidence": 0.95,
        "provenance_mode": "exact_bbox",
    }
    assert field.evidence.model_dump() == {
        "document_id": "doc-1",
        "doc_type": "toy",
        "page": 1,
        "bbox": [0.1, 0.1, 0.5, 0.2],
        "quote": "Title: Nordic Tech",
        "provenance_mode": "exact_bbox",
    }


def test_invented_value_gets_zero_confidence_however_sure_the_model_is():
    field = extract("Title: Nordic Tech", raw("title", "Acme", confidence=1.0)).field("title")
    assert field.confidence == 0.0
    assert field.confidence_signals["grounding_match"] is False


@pytest.mark.parametrize("chunk", [None, "p9_c9"])
def test_value_without_a_real_citation_is_not_grounded_and_has_no_evidence(chunk):
    field = extract("Nordic Tech", raw("title", "Nordic Tech", chunk=chunk)).field("title")
    assert field.confidence == 0.0
    assert field.evidence is None


@pytest.mark.parametrize(
    ("chunk_text", "value", "grounded"),
    [
        ("NORDIC   TECH", "Nordic Tech", True),
        ("DK50 0040 0440", "DK5000400440", True),
        ("ﬁrma ApS", "firma ApS", True),
        ("share 60.0%", "60.0%", True),
        ("share 60.0%", "0.0%", False),
        ("share 60.5%", "60", False),
        ("share 58.5", "8.5", False),
        ("total 1000", "100", False),
        ("a.b", "axb", False),
    ],
)
def test_grounding_ignores_case_and_spacing_but_not_partial_numbers(chunk_text, value, grounded):
    field = extract(chunk_text, raw("title", value)).field("title")
    assert field.confidence_signals["grounding_match"] is grounded


# --- Format validity and typed values ------------------------------------------------


@pytest.mark.parametrize(
    ("name", "text", "value", "valid"),
    [
        ("issued", "2026-06-01", "2026-06-01", True),
        ("issued", "01/06/2026", "01/06/2026", False),
        ("issued", "2026-02-30", "2026-02-30", False),
        ("items[0].share", "60.0%", 60.0, True),
        ("items[0].share", "60 %", 60.0, True),
        ("items[0].share", "33,3%", "33,3%", False),
        ("items[0].share", "sixty", "sixty", False),
        ("code", "X-1", "X-1", True),
        ("code", "Y-1", "Y-1", False),
    ],
)
def test_values_are_converted_by_type_and_bad_formats_fall_below_the_review_limit(
    name, text, value, valid
):
    field = extract(text, raw(name, text, confidence=1.0)).field(name)
    assert field.value == value
    assert field.confidence_signals["format_valid"] is valid
    assert field.confidence == (1.0 if valid else 0.5)


def test_low_ocr_confidence_caps_the_composite():
    field = extract("Nordic", raw("title", "Nordic"), ocr_confidence=0.6).field("title")
    assert field.confidence == 0.6


PAGE_ONLY = {"bbox": [0.0, 0.0, 1.0, 1.0], "provenance_mode": "page_only"}


def test_page_only_value_is_capped_below_the_review_limit():
    field = extract("Nordic", raw("title", "Nordic", confidence=1.0), **PAGE_ONLY).field("title")
    assert field.confidence == 0.75
    assert field.evidence.provenance_mode == "page_only"
    assert field.evidence.bbox == [0.0, 0.0, 1.0, 1.0]


def test_page_only_cap_never_raises_a_lower_confidence():
    field = extract("Nordic", raw("title", "Nordic", confidence=0.4), **PAGE_ONLY).field("title")
    assert field.confidence == 0.4
    field = extract("Nordic", raw("title", "Acme"), **PAGE_ONLY).field("title")
    assert field.confidence == 0.0


def test_ocr_box_keeps_its_confidence_and_names_its_provenance():
    changes = {"provenance_mode": "ocr_snapped_bbox", "ocr_confidence": 0.9}
    field = extract("Nordic", raw("title", "Nordic"), **changes).field("title")
    assert (field.confidence, field.evidence.provenance_mode) == (0.9, "ocr_snapped_bbox")


@pytest.mark.parametrize("confidence", [-1.0, 7.0, float("nan")])
def test_nonsense_model_confidence_counts_as_zero(confidence):
    assert extract("A", raw("title", "A", confidence=confidence)).field("title").confidence == 0.0


# --- Nulls, lists and malformed model output -----------------------------------------


@pytest.mark.parametrize("value", [None, "", "  ", "Not provided", "N/A", "-"])
def test_missing_values_and_placeholders_become_null_without_evidence(value):
    field = extract("Not provided N/A -", raw("title", value)).field("title")
    assert field.value is None
    assert field.evidence is None
    assert field.confidence == 0.95


def test_fields_the_model_skipped_are_null_with_zero_confidence():
    document = extract("Nordic", raw("title", "Nordic"), raw("items[0].label", None))
    assert {field.field_name: field.confidence for field in document.fields} == {
        "title": 0.95,
        "issued": 0.0,
        "code": 0.0,
        "items[0].label": 0.95,
        "items[0].share": 0.0,
    }


def test_list_items_keep_their_index():
    document = extract("alpha beta", raw("tags[1]", "beta"), raw("tags[0]", "alpha"))
    assert [document.field(f"tags[{i}]").value for i in range(2)] == ["alpha", "beta"]


def test_field_names_outside_the_schema_are_dropped():
    document = extract("A", raw("verdict", "A"), raw("items[0].verdict", "A"), raw("title[0]", "A"))
    assert {field.field_name for field in document.fields} == {"title", "issued", "code"}


def test_page_routes_and_unread_pages_are_carried_onto_the_document():
    routes = {
        "parser_tier_used": {1: "digital_fast", 2: "vlm_vision"},
        "routing_reasons": {1: [], 2: ["no text"]},
        "unreadable_pages": [2],
    }
    parsed = ParsedDocument(page_count=2, chunks=[], **routes)
    spec = KYB_PACK.document_specs["bank_statement"]
    document = Extractor().extract(parsed, spec, "d", "bank_statement")
    assert document.model_dump(include=set(routes)) == routes


def test_model_is_not_told_a_position_that_nobody_knows():
    parsed = ParsedDocument(
        page_count=1, chunks=[TextChunk(chunk_id="v1", page=1, text="IBAN", **PAGE_ONLY)]
    )
    llm = CannedLLM()
    Extractor(llm).extract(parsed, KYB_PACK.document_specs["bank_statement"], "d", "bank")
    assert json.loads(llm.calls[0][1]) == {"id": "v1", "page": 1, "text": "IBAN"}


def test_two_answers_for_one_field_are_not_trusted():
    field = extract("A B", raw("title", "A"), raw("title", "B")).field("title")
    assert field.confidence == 0.0
    assert field.confidence_signals["conflicting_values"] is True


def test_prompt_carries_instructions_field_names_and_chunk_ids():
    parsed = ParsedDocument(
        page_count=1,
        chunks=[TextChunk(chunk_id="p1_c1", page=1, bbox=[0, 0, 1, 1], text='a "quoted"\nline')],
    )
    llm = CannedLLM()
    Extractor(llm).extract(parsed, KYB_PACK.document_specs["ubo_declaration"], "d", "ubo")
    system, prompt = llm.calls[0]
    assert "shareholders[*].ownership_pct" in system
    # One JSON object per line, so document text cannot break out of its own record.
    assert [json.loads(line)["text"] for line in prompt.splitlines()] == ['a "quoted"\nline']


# --- Offline mock mode ---------------------------------------------------------------


@pytest.mark.parametrize("case_id", GOLDEN_CASES)
def test_mock_mode_reproduces_the_golden_fields_from_the_pdf(dataset, load_golden, case_id):
    extractor = Extractor()
    for golden in load_golden(case_id)["documents"]:
        parsed = parse_pdf((dataset / case_id / golden["filename"]).read_bytes())
        spec = KYB_PACK.document_specs[golden["doc_type"]]
        document = extractor.extract(parsed, spec, golden["document_id"], golden["doc_type"])

        expected = {field["field_name"]: field for field in golden["fields"]}
        assert {field.field_name for field in document.fields} == set(expected)
        for field in document.fields:
            assert field.value == expected[field.field_name]["value"], field.field_name
            assert field.confidence >= 0.8, field.field_name
            if field.value is None:
                assert field.evidence is None
            else:
                golden_evidence = expected[field.field_name]["evidence"]
                assert field.confidence_signals["grounding_match"] is True
                assert field.evidence.quote == golden_evidence["quote"]
                assert field.evidence.bbox == pytest.approx(golden_evidence["bbox"], abs=0.01)


@pytest.mark.parametrize("doc_type", ["company_registry", "ubo_declaration", "bank_statement"])
def test_mock_mode_reads_nothing_from_an_unknown_layout(doc_type):
    parsed = ParsedDocument(
        page_count=1,
        chunks=[TextChunk(chunk_id="p1_c1", page=1, bbox=[0, 0, 1, 1], text="Unrelated letter")],
    )
    document = Extractor().extract(parsed, KYB_PACK.document_specs[doc_type], "d", doc_type)
    assert document.fields
    assert all(field.value is None and field.confidence == 0.0 for field in document.fields)
