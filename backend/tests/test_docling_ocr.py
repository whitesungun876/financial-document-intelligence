"""Docling is optional and large, so these tests use objects shaped like its own."""

from types import SimpleNamespace as Obj

import pytest

from backend.core import docling_ocr
from backend.core.docling_ocr import create_ocr, docling_chunks


class Box:
    def __init__(self, left, top, right, bottom):
        self.l, self.t, self.r, self.b = left, top, right, bottom

    def to_top_left_origin(self, page_height):
        return Box(self.l, page_height - self.t, self.r, page_height - self.b)


class FakeDocument:
    def __init__(self, *items):
        self.items = items
        self.pages = {2: Obj(size=Obj(width=600, height=800))}

    def iterate_items(self, **options):
        assert options["page_no"] == 2
        return ((item, 0) for item in self.items)


def text_item(text, box):
    return Obj(text=text, prov=[Obj(page_no=2, bbox=box)])


def test_text_and_table_cells_become_chunks_with_top_left_boxes():
    table = Obj(
        prov=[Obj(page_no=2, bbox=Box(0, 400, 600, 0))],
        data=Obj(
            table_cells=[
                Obj(text="60.0%", bbox=Box(300, 400, 360, 380)),
                Obj(text="", bbox=Box(0, 400, 10, 380)),
                Obj(text="no box", bbox=None),
            ]
        ),
    )
    document = FakeDocument(text_item("Nordic", Box(60, 760, 120, 720)), table)
    chunks = docling_chunks(document, 2, 0.8)
    assert [(chunk.text, chunk.page, chunk.ocr_confidence) for chunk in chunks] == [
        ("Nordic", 2, 0.8),
        ("60.0%", 2, 0.8),
    ]
    assert chunks[0].bbox == pytest.approx([0.1, 0.05, 0.2, 0.1])
    assert chunks[1].bbox == pytest.approx([0.5, 0.5, 0.6, 0.525])
    assert {chunk.provenance_mode for chunk in chunks} == {"ocr_snapped_bbox"}
    assert len({chunk.chunk_id for chunk in chunks}) == 2


def test_items_without_text_or_position_are_skipped():
    document = FakeDocument(
        text_item(" ", Box(60, 760, 120, 720)),
        text_item("flat", Box(60, 760, 60, 720)),
        Obj(text="nowhere", prov=[]),
        Obj(prov=[]),
    )
    assert docling_chunks(document, 2, 0.8) == []


@pytest.mark.parametrize(
    ("score", "ignore_text_layer", "expected"),
    [(0.83, True, 0.83), (float("nan"), False, 1.0), (float("nan"), True, 0.0)],
    ids=["ocr", "exact-digital-text", "ocr-without-a-score"],
)
def test_missing_ocr_score_is_only_trusted_for_digital_text(score, ignore_text_layer, expected):
    assert docling_ocr.page_confidence(score, ignore_text_layer) == expected


def test_plugin_is_left_out_when_docling_is_not_installed(monkeypatch):
    monkeypatch.setattr(docling_ocr, "find_spec", lambda name: None)
    assert create_ocr() is None
    monkeypatch.setattr(docling_ocr, "find_spec", lambda name: object())
    assert create_ocr() is not None
