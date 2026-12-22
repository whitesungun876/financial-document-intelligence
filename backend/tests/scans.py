"""Builds scanned pages and the transcripts that the mock vision model returns for them."""

import pymupdf

from backend.core.llm.vision import MockVision, VisionLine, VisionPage, image_key
from backend.core.parser import parse_pdf, render_page


def scan(pdf_data, hidden_text=False):
    """Rasterize every page, as a scanner does, optionally with an invisible text layer."""
    with pymupdf.open(stream=pdf_data, filetype="pdf") as source, pymupdf.open() as target:
        for page in source:
            copy = target.new_page(width=page.rect.width, height=page.rect.height)
            copy.insert_image(copy.rect, pixmap=page.get_pixmap(dpi=100))
            if hidden_text:
                for block in page.get_text("dict")["blocks"]:
                    for line in block.get("lines", []):
                        for span in line["spans"]:
                            copy.insert_text(
                                span["origin"], span["text"], fontsize=span["size"], render_mode=3
                            )
        return target.tobytes()


def printed_lines(pdf_data):
    """What a perfect reader would transcribe from each page, from top to bottom."""
    parsed = parse_pdf(pdf_data)
    chunks = sorted(parsed.chunks, key=lambda chunk: (round(chunk.bbox[1], 2), chunk.bbox[0]))
    return [
        [chunk.text for chunk in chunks if chunk.page == number]
        for number in range(1, parsed.page_count + 1)
    ]


def mock_vision(data, *pages, confidence=0.95):
    """A mock vision model that reads the given lines from pages 1, 2, ... of this PDF."""
    return MockVision(
        {
            image_key(render_page(data, number)): VisionPage(
                lines=[VisionLine(text=text, confidence=confidence) for text in lines]
            )
            for number, lines in enumerate(pages, start=1)
        }
    )
