"""Reads one PDF into structured facts: parse, extract, and re-read what cannot be verified."""

from backend.core.extractor import DocumentSpec, Extractor
from backend.core.llm.vision import MockVision, VisionModel
from backend.core.parser import OcrEngine, ParsedDocument, parse_pdf, reread_with_vision
from backend.core.schemas import Document


class DocumentReader:
    def __init__(
        self,
        extractor: Extractor,
        ocr: OcrEngine | None = None,
        vision: VisionModel | None = None,
    ):
        self._extractor = extractor
        self._ocr = ocr
        self._vision = vision or MockVision()
        self.extractor_name = extractor.name
        self.vision_name = self._vision.name

    def parse(self, data: bytes) -> ParsedDocument:
        return parse_pdf(data, self._ocr, self._vision)

    def read(self, data: bytes, spec: DocumentSpec, document_id: str, doc_type: str) -> Document:
        parsed = self.parse(data)
        document = self._extractor.extract(parsed, spec, document_id, doc_type)
        pages = _pages_that_contradict_a_citation(document)
        if not pages:
            return document

        reread = reread_with_vision(
            data, parsed, pages, self._vision, "post-extraction grounding failed"
        )
        if reread.parser_tier_used == parsed.parser_tier_used:
            return document.model_copy(update={"routing_reasons": reread.routing_reasons})
        # The whole document is extracted again: list items of two answers cannot be mixed safely.
        return self._extractor.extract(reread, spec, document_id, doc_type)


def _pages_that_contradict_a_citation(document: Document) -> set[int]:
    """Pages cited for a value they do not contain, unless the vision model has read them."""
    return {
        field.evidence.page
        for field in document.fields
        if field.evidence
        and field.confidence_signals.get("grounding_match") is False
        and document.parser_tier_used.get(field.evidence.page) != "vlm_vision"
    }
