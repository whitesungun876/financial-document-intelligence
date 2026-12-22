"""Turn a PDF into text chunks that keep their page and normalized bounding box.

Every page is routed on its own to the cheapest engine that can read it:

1. ``digital_fast``: the PDF's own text, which is exact.
2. ``layout_ocr``: an optional OCR plugin (see ``docling_ocr.py``).
3. ``vlm_vision``: a vision model (see ``llm/vision.py``).
"""

import unicodedata
from collections import Counter
from collections.abc import Collection, Sequence
from threading import Lock
from typing import Any, NamedTuple, Protocol

import pymupdf
from pydantic import BaseModel, Field

from backend.core.llm.vision import MockVision, VisionModel
from backend.core.schemas import FULL_PAGE, ParserTier, ProvenanceMode, UnitInterval

# A page leaves the digital tier if any of these limits is not met.
MIN_CHARS_PER_PAGE = 50
MAX_IMAGE_SHARE = 0.60
MAX_GARBLED_SHARE = 0.02
COMPLEX_TABLE_MIN_ROWS = 3  # A table counts as complex if it is this long and has merged cells

MIN_OCR_CONFIDENCE = 0.70  # Mean per page; below this the page goes on to the vision model

RENDER_DPI = 150
MAX_RENDER_PIXELS = 2_000  # Longest side of the image that is sent to a vision model

# MuPDF is not thread-safe and the API serves requests from a thread pool.
_PYMUPDF_LOCK = Lock()


class ParseError(ValueError):
    """The file is not a readable PDF."""


class TextChunk(BaseModel):
    """One line of text. ``bbox`` is [x0, y0, x1, y1] from the top-left of the shown page."""

    chunk_id: str
    page: int = Field(ge=1)
    bbox: list[UnitInterval] = Field(min_length=4, max_length=4)
    text: str
    ocr_confidence: UnitInterval = 1.0  # Native PDF text is exact; OCR and vision lower this.
    provenance_mode: ProvenanceMode = "exact_bbox"


class ParsedDocument(BaseModel):
    page_count: int
    chunks: list[TextChunk]
    parser_tier_used: dict[int, ParserTier] = Field(default_factory=dict)
    routing_reasons: dict[int, list[str]] = Field(default_factory=dict)
    unreadable_pages: list[int] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(chunk.text for chunk in self.chunks)


class OcrEngine(Protocol):
    def read_page(self, data: bytes, page: int, *, ignore_text_layer: bool) -> list[TextChunk]:
        """Read one page. ``ignore_text_layer`` asks for real OCR of the page image."""
        ...


class _NativePage(NamedTuple):
    chunks: list[TextChunk]
    reasons: list[str]  # Why the page must leave the digital tier; empty if it need not
    text_is_exact: bool  # False if the page's own text is missing, garbled or behind an image


class _PageResult(NamedTuple):
    chunks: list[TextChunk]
    tier: ParserTier
    reasons: list[str]
    readable: bool = True


def parse_pdf(
    data: bytes,
    ocr: OcrEngine | None = None,
    vision: VisionModel | None = None,
    detect_tables: bool = True,
) -> ParsedDocument:
    """Read every page with the first tier that can. Without engines this runs offline.

    Table detection takes most of the time for digital pages, so a caller that only needs the
    words can switch it off.
    """
    vision = vision or MockVision()
    results = {
        number: _route(data, number, page, ocr, vision)
        for number, page in enumerate(_read_native(data, detect_tables), start=1)
    }
    return ParsedDocument(
        page_count=len(results),
        chunks=[chunk for result in results.values() for chunk in result.chunks],
        parser_tier_used={number: result.tier for number, result in results.items()},
        routing_reasons={number: result.reasons for number, result in results.items()},
        unreadable_pages=[number for number, result in results.items() if not result.readable],
    )


def reread_with_vision(
    data: bytes, parsed: ParsedDocument, pages: Collection[int], vision: VisionModel, reason: str
) -> ParsedDocument:
    """Replace the text of some pages by what the vision model reads, if it reads anything."""
    chunks = {
        number: [chunk for chunk in parsed.chunks if chunk.page == number]
        for number in range(1, parsed.page_count + 1)
    }
    tiers, reasons = dict(parsed.parser_tier_used), dict(parsed.routing_reasons)
    for number in sorted(pages):
        reasons[number] = [*reasons.get(number, []), reason]
        if read := _read_with_vision(data, number, vision, chunks[number]):
            chunks[number] = read
            tiers[number] = "vlm_vision"
        else:
            reasons[number].append("vision model read no text; kept the earlier text")
    return parsed.model_copy(
        update={
            "chunks": [chunk for page_chunks in chunks.values() for chunk in page_chunks],
            "parser_tier_used": tiers,
            "routing_reasons": reasons,
        }
    )


def _route(
    data: bytes, number: int, page: _NativePage, ocr: OcrEngine | None, vision: VisionModel
) -> _PageResult:
    if not page.reasons:
        return _PageResult(page.chunks, "digital_fast", [])

    reasons = list(page.reasons)
    known_positions = page.chunks
    if ocr is None:
        reasons.append("layout OCR is not installed")
    else:
        try:
            chunks = ocr.read_page(data, number, ignore_text_layer=not page.text_is_exact)
        except Exception as error:  # Whatever goes wrong in a plugin, the next tier takes over
            reasons.append(f"layout OCR failed ({type(error).__name__})")
        else:
            problem = _ocr_problem(chunks)
            if problem is None:
                return _PageResult(chunks, "layout_ocr", reasons)
            reasons.append(problem)
            known_positions = chunks or known_positions

    if chunks := _read_with_vision(data, number, vision, known_positions):
        return _PageResult(chunks, "vlm_vision", reasons)
    if page.text_is_exact:
        reasons.append("vision model read no text; kept the digital text")
        return _PageResult(page.chunks, "digital_fast", reasons)
    reasons.append("vision model read no text")
    return _PageResult([], "vlm_vision", reasons, readable=False)


# --- Tier 1: the PDF's own text ------------------------------------------------------


def _read_native(data: bytes, detect_tables: bool) -> list[_NativePage]:
    if not data.lstrip().startswith(b"%PDF-"):
        raise ParseError("The file is not a PDF.")
    with _PYMUPDF_LOCK:
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise ParseError("The PDF is password protected.")
                if pdf.page_count == 0:
                    raise ParseError("The PDF has no pages.")
                return [_native_page(page, detect_tables) for page in pdf]
        except (RuntimeError, ValueError) as error:
            if isinstance(error, ParseError):
                raise
            raise ParseError("The PDF is damaged or unreadable.") from error


def _native_page(page: pymupdf.Page, detect_tables: bool) -> _NativePage:
    chunks = _page_chunks(page)
    text = "".join(chunk.text for chunk in chunks)
    drawings = page.get_drawings()
    image_share = _image_share(page)
    garbled = garbled_share(text)

    reasons = []
    # Blank and short pages without graphics are complete as they are.
    if len(text) < MIN_CHARS_PER_PAGE and (image_share > 0 or drawings):
        reasons.append(f"only {len(text)} characters of text")
    if image_share >= MAX_IMAGE_SHARE:
        reasons.append(f"images cover {image_share:.0%} of the page")
    if garbled >= MAX_GARBLED_SHARE:
        reasons.append(f"{garbled:.0%} unreadable characters")
    if reasons:
        return _NativePage(chunks, reasons, text_is_exact=False)
    if detect_tables and _has_column_lines(drawings) and _has_complex_table(page):
        reasons.append("complex table with merged cells")
    return _NativePage(chunks, reasons, text_is_exact=True)


def _page_chunks(page: pymupdf.Page) -> list[TextChunk]:
    number = page.number + 1
    chunks: list[TextChunk] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            box = _shown_box(page, line["bbox"])
            if not text or box.is_empty:
                continue
            chunks.append(
                TextChunk(
                    chunk_id=f"p{number}_c{len(chunks) + 1}",
                    page=number,
                    bbox=normalized_box(*box, page.rect.width, page.rect.height),
                    text=text,
                )
            )
    return chunks


def _shown_box(page: pymupdf.Page, bbox: Sequence[float]) -> pymupdf.Rect:
    """PDF coordinates ignore page rotation, so convert them to the page as shown."""
    return (pymupdf.Rect(bbox) * page.rotation_matrix) & page.rect


def _image_share(page: pymupdf.Page) -> float:
    # Scans are often stored as strips, so add up all images. Overlaps can only raise the share.
    boxes = [_shown_box(page, image["bbox"]) for image in page.get_image_info()]
    area = sum(box.width * box.height for box in boxes if not box.is_empty)
    return min(area / (page.rect.width * page.rect.height), 1.0)


def _has_column_lines(drawings: list[dict[str, Any]]) -> bool:
    """Without drawn columns, PyMuPDF guesses tables from the text and "merges" cells wrongly."""
    return any(
        item[0] in ("re", "qu") or (item[0] == "l" and abs(item[1].x - item[2].x) < 1)
        for drawing in drawings
        for item in drawing["items"]
    )


def _has_complex_table(page: pymupdf.Page) -> bool:
    """Plain grids can be read from the text positions; merged cells need layout analysis."""
    return any(
        table.row_count >= COMPLEX_TABLE_MIN_ROWS
        and any(cell is None for row in table.extract() for cell in row)
        for table in page.find_tables().tables
    )


def garbled_share(text: str) -> float:
    """Share of characters without a readable meaning, as left by broken font encodings."""
    characters = [character for character in text if not character.isspace()]
    bad = sum(
        character == "\ufffd" or unicodedata.category(character) in ("Cc", "Cn", "Co", "Cs")
        for character in characters
    )
    return bad / len(characters) if characters else 0.0


# --- Tier 2: layout OCR --------------------------------------------------------------


def _ocr_problem(chunks: Sequence[TextChunk]) -> str | None:
    if not chunks:
        return "layout OCR read no text"
    garbled = garbled_share("".join(chunk.text for chunk in chunks))
    if garbled >= MAX_GARBLED_SHARE:
        return f"layout OCR returned {garbled:.0%} unreadable characters"
    mean = sum(chunk.ocr_confidence for chunk in chunks) / len(chunks)
    if round(mean, 6) < MIN_OCR_CONFIDENCE:
        return f"mean OCR confidence {mean:.2f} is below {MIN_OCR_CONFIDENCE:.2f}"
    return None


# --- Tier 3: vision model ------------------------------------------------------------


def render_page(data: bytes, number: int) -> bytes:
    """The page as shown, as a PNG for the vision model."""
    with _PYMUPDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as pdf:
        page = pdf[number - 1]
        longest = max(page.rect.width, page.rect.height)
        zoom = min(RENDER_DPI / 72, MAX_RENDER_PIXELS / longest)
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")


def _read_with_vision(
    data: bytes, number: int, vision: VisionModel, known_positions: Sequence[TextChunk]
) -> list[TextChunk]:
    page = vision.read_page(render_page(data, number))
    lines = [line for line in page.lines if line.text.strip()]
    boxes = _matching_boxes([line.text for line in lines], known_positions)
    return [
        TextChunk(
            chunk_id=f"p{number}_v{index}",
            page=number,
            bbox=box or list(FULL_PAGE),
            text=line.text.strip(),
            ocr_confidence=score_or_zero(line.confidence),
            provenance_mode="ocr_snapped_bbox" if box else "page_only",
        )
        for index, (line, box) in enumerate(zip(lines, boxes, strict=True), start=1)
    ]


def _matching_boxes(
    texts: Sequence[str], known_positions: Sequence[TextChunk]
) -> list[list[float] | None]:
    """Find where an independent reader saw exactly the same text.

    Text that occurs several times is matched in reading order, but only if both readers saw it
    equally often. Otherwise it is unclear which box belongs to which line.
    """
    boxes: dict[str, list[list[float]]] = {}
    for chunk in sorted(known_positions, key=lambda chunk: (chunk.bbox[1], chunk.bbox[0])):
        if chunk.provenance_mode != "page_only":
            boxes.setdefault(compact_text(chunk.text), []).append(chunk.bbox)
    keys = [compact_text(text) for text in texts]
    counts = Counter(keys)
    clear = {key: iter(found) for key, found in boxes.items() if len(found) == counts[key]}
    return [next(clear[key]) if key in clear else None for key in keys]


# --- Shared helpers ------------------------------------------------------------------


def normalized_box(
    x0: float, y0: float, x1: float, y1: float, width: float, height: float
) -> list[float]:
    return [_unit(x0 / width), _unit(y0 / height), _unit(x1 / width), _unit(y1 / height)]


def _unit(value: float) -> float:
    return round(min(max(value, 0.0), 1.0), 6)


def score_or_zero(score: float) -> float:
    """A score outside 0 to 1, or NaN, says nothing, so it must not help a value."""
    return score if 0.0 <= score <= 1.0 else 0.0


def fold_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def compact_text(text: str) -> str:
    """For comparing texts regardless of case and whitespace."""
    return "".join(fold_text(text).split())
