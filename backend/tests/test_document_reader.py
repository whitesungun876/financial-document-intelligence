import pytest
from scans import mock_vision, printed_lines, scan
from test_parser import LONG_TEXT, pdf_bytes

from backend.core.document_reader import DocumentReader
from backend.core.extractor import DocumentSpec, Extractor, RawExtraction, RawField
from backend.domains.kyb.pack import KYB_PACK
from backend.domains.kyb.schemas import BankStatement


class ScriptedLLM:
    """Answers with the next prepared (value, cited chunk) for the currency field."""

    name = "scripted"

    def __init__(self, *answers):
        self.answers = list(answers)

    def generate(self, *, system, prompt, response_model):
        value, chunk = self.answers.pop(0)
        answer = RawField(
            field_name="currency", value=value, evidence_chunk_id=chunk, confidence=0.95
        )
        return RawExtraction(fields=[answer])


SPEC = DocumentSpec(
    facts_model=BankStatement, prompt="", classify_keywords=(), mock_reader=lambda parsed: None
)
PDF = pdf_bytes(f"{LONG_TEXT} EUR", LONG_TEXT)


def read(llm, vision=None, data=PDF):
    document = DocumentReader(Extractor(llm), vision=vision).read(data, SPEC, "d", "bank")
    return document, document.field("currency")


def test_value_missing_from_its_citation_sends_that_page_to_vision_and_extracts_again():
    llm = ScriptedLLM(("DKK", "p1_c1"), ("DKK", "p1_v1"))
    document, currency = read(llm, mock_vision(PDF, ["DKK"], ["never asked for"]))
    assert document.parser_tier_used == {1: "vlm_vision", 2: "digital_fast"}
    assert any("grounding" in reason for reason in document.routing_reasons[1])
    assert (currency.value, currency.evidence.provenance_mode) == ("DKK", "page_only")
    assert currency.confidence == 0.75


def test_value_stays_untrusted_if_vision_cannot_read_the_page():
    llm = ScriptedLLM(("DKK", "p1_c1"))
    document, currency = read(llm)
    assert currency.confidence == 0.0
    assert document.parser_tier_used[1] == "digital_fast"
    assert any("grounding" in reason for reason in document.routing_reasons[1])


def test_grounded_values_and_missing_citations_do_not_cost_a_vision_call():
    class NoVision:
        name = "none"

        def read_page(self, image):
            raise AssertionError("vision was called")

    assert read(ScriptedLLM(("EUR", "p1_c1")), NoVision())[1].confidence == 0.95
    assert read(ScriptedLLM(("DKK", "p9_c9")), NoVision())[1].confidence == 0.0


def test_page_already_read_by_vision_is_not_read_again():
    data = scan(pdf_bytes(LONG_TEXT))
    vision = mock_vision(data, ["EUR"])
    calls = []

    class CountingVision:
        name = "counting"

        def read_page(self, image):
            calls.append(image)
            return vision.read_page(image)

    _, currency = read(ScriptedLLM(("DKK", "p1_v1")), CountingVision(), data)
    assert currency.confidence == 0.0
    assert len(calls) == 1


@pytest.mark.parametrize("positions_known", [True, False], ids=["snapped", "page-only"])
@pytest.mark.parametrize("doc_type", ["company_registry", "ubo_declaration", "bank_statement"])
def test_mock_mode_reads_a_transcribed_scan(dataset, load_golden, doc_type, positions_known):
    case_id = "case_02_clean_two_owners"
    original = (dataset / case_id / f"{doc_type}.pdf").read_bytes()
    data = scan(original, hidden_text=positions_known)
    reader = DocumentReader(Extractor(), vision=mock_vision(data, *printed_lines(original)))
    document = reader.read(data, KYB_PACK.document_specs[doc_type], "d", doc_type)

    golden = next(d for d in load_golden(case_id)["documents"] if d["doc_type"] == doc_type)
    expected = {field["field_name"]: field["value"] for field in golden["fields"]}
    assert {field.field_name: field.value for field in document.fields} == expected
    assert document.unreadable_pages == []
    if not positions_known:
        assert all(field.confidence <= 0.75 for field in document.fields if field.evidence)
