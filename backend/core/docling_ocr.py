"""Optional tier 2 engine: layout-aware OCR with Docling.

Install with ``pip install docling``. Docling downloads its models the first time it is used.
"""

import math
from importlib.util import find_spec
from io import BytesIO
from threading import Lock
from typing import Any

from backend.core.parser import OcrEngine, TextChunk, normalized_box, score_or_zero


def create_ocr() -> OcrEngine | None:
    """Return None if Docling is not installed; the parser then goes straight to vision."""
    return DoclingOcr() if find_spec("docling") else None


class DoclingOcr:
    def __init__(self) -> None:
        self._converters: dict[bool, Any] = {}
        self._lock = Lock()

    def read_page(self, data: bytes, page: int, *, ignore_text_layer: bool) -> list[TextChunk]:
        from docling.datamodel.base_models import DocumentStream

        with self._lock:
            result = self._converter(ignore_text_layer).convert(
                DocumentStream(name="document.pdf", stream=BytesIO(data)), page_range=(page, page)
            )
        confidence = page_confidence(result.confidence.ocr_score, ignore_text_layer)
        return docling_chunks(result.document, page, confidence)

    def _converter(self, ignore_text_layer: bool) -> Any:
        """Loading the models is slow, so each converter is built once, when first needed."""
        if ignore_text_layer not in self._converters:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import (
                OcrAutoOptions,
                OcrMode,
                PdfPipelineOptions,
            )
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions()
            if ignore_text_layer:
                options.ocr_options = OcrAutoOptions(mode=OcrMode.FULL_PAGE)
            self._converters[ignore_text_layer] = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
            )
        return self._converters[ignore_text_layer]


def page_confidence(ocr_score: float, ignore_text_layer: bool) -> float:
    """Docling reports NaN if it did not need OCR, which is fine only for exact digital text."""
    if math.isnan(ocr_score):
        return 0.0 if ignore_text_layer else 1.0
    return score_or_zero(ocr_score)


def docling_chunks(document: Any, page: int, confidence: float) -> list[TextChunk]:
    """Turn the text items and table cells of one page into chunks."""
    size = document.pages[page].size
    chunks: list[TextChunk] = []
    for text, box in _texts_with_boxes(document, page):
        box = box.to_top_left_origin(size.height)
        bbox = normalized_box(box.l, box.t, box.r, box.b, size.width, size.height)
        if text.strip() and bbox[0] < bbox[2] and bbox[1] < bbox[3]:
            chunks.append(
                TextChunk(
                    chunk_id=f"p{page}_o{len(chunks) + 1}",
                    page=page,
                    bbox=bbox,
                    text=text.strip(),
                    ocr_confidence=confidence,
                    provenance_mode="ocr_snapped_bbox",
                )
            )
    return chunks


def _texts_with_boxes(document: Any, page: int):
    from_every_layer = _content_layers()  # Headers and footers can hold dates and names
    for item, _ in document.iterate_items(
        page_no=page, traverse_pictures=True, included_content_layers=from_every_layer
    ):
        if data := getattr(item, "data", None):
            yield from ((c.text, c.bbox) for c in getattr(data, "table_cells", ()) if c.bbox)
        elif text := getattr(item, "text", None):
            yield from ((text, source.bbox) for source in item.prov[:1])


def _content_layers() -> set[Any] | None:
    try:
        from docling_core.types.doc import ContentLayer
    except ImportError:  # Only in tests, which bring their own document
        return None
    return {ContentLayer.BODY, ContentLayer.FURNITURE}
