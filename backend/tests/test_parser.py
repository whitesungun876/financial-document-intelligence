import pymupdf
import pytest
from scans import mock_vision, scan

from backend.core.llm.vision import MockVision
from backend.core.parser import (
    ParseError,
    TextChunk,
    garbled_share,
    parse_pdf,
    render_page,
    reread_with_vision,
)


def pdf_bytes(*texts, rotation=0, **save_options):
    """Build a PDF with one page per text, written near the top-left corner."""
    with pymupdf.open() as pdf:
        for text in texts:
            page = pdf.new_page(width=600, height=800)
            if text:
                page.insert_text((30, 40), text, fontsize=12)
            page.set_rotation(rotation)
        return pdf.tobytes(**save_options)


LONG_TEXT = "A line of text that is long enough to count"


def test_chunks_carry_text_one_indexed_page_and_unique_ids():
    parsed = parse_pdf(pdf_bytes(f"{LONG_TEXT} one", f"{LONG_TEXT} two"))
    assert [(chunk.page, chunk.text) for chunk in parsed.chunks] == [
        (1, f"{LONG_TEXT} one"),
        (2, f"{LONG_TEXT} two"),
    ]
    assert len({chunk.chunk_id for chunk in parsed.chunks}) == 2
    assert parsed.page_count == 2


def test_bbox_is_normalized_from_the_top_left_corner():
    x0, y0, x1, y1 = parse_pdf(pdf_bytes(LONG_TEXT)).chunks[0].bbox
    assert x0 == pytest.approx(30 / 600, abs=0.005)
    assert y0 < 40 / 800 < y1 < 0.1
    assert x0 < x1 < 1


def test_bbox_follows_the_page_as_displayed_when_it_is_rotated():
    # Turned 90 degrees clockwise, text from the top-left corner shows at the top right.
    x0, y0, x1, y1 = parse_pdf(pdf_bytes(LONG_TEXT, rotation=90)).chunks[0].bbox
    assert x0 > 0.9
    assert y0 == pytest.approx(30 / 600, abs=0.005)
    assert y1 - y0 > x1 - x0


def test_text_outside_the_visible_page_is_ignored():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((30, 40), LONG_TEXT)
        page.insert_text((700, 40), "hidden off the page")
        parsed = parse_pdf(pdf.tobytes())
    assert [chunk.text for chunk in parsed.chunks] == [LONG_TEXT]


@pytest.mark.parametrize(
    "case_id", ["case_02_clean_two_owners", "case_12_company_suffix_variation"]
)
def test_every_golden_quote_is_found_at_its_golden_position(dataset, load_golden, case_id):
    for document in load_golden(case_id)["documents"]:
        parsed = parse_pdf((dataset / case_id / document["filename"]).read_bytes())
        for field in document["fields"]:
            evidence = field["evidence"]
            matches = [
                chunk
                for chunk in parsed.chunks
                if chunk.text == evidence["quote"] and chunk.page == evidence["page"]
            ]
            assert any(chunk.bbox == pytest.approx(evidence["bbox"], abs=0.01) for chunk in matches)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not a pdf",
        b"%PDF-1.7 truncated",
        pdf_bytes(
            LONG_TEXT, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret"
        ),
    ],
    ids=["empty", "text", "truncated", "encrypted"],
)
def test_unreadable_files_raise_a_parse_error(data):
    with pytest.raises(ParseError):
        parse_pdf(data)


def test_password_protection_is_named_as_the_reason():
    locked = pdf_bytes(
        LONG_TEXT, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret"
    )
    with pytest.raises(ParseError, match="password"):
        parse_pdf(locked)


def test_other_file_types_are_rejected_even_if_the_library_can_open_them():
    with pytest.raises(ParseError):
        parse_pdf(b"<svg xmlns='http://www.w3.org/2000/svg' width='9' height='9'></svg>")


# --- Page router: which pages leave the digital tier ---------------------------------

ENOUGH_TEXT = "x" * 50


def page_with_image(share, text=ENOUGH_TEXT):
    """A page whose image covers the given share of it, with real text on top."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        image = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 20, 20), False)
        image.clear_with(200)
        area = pymupdf.Rect(0, 0, 600, 800 * share)
        page.insert_image(area, pixmap=image, keep_proportion=False)
        if text:
            page.insert_text((30, 40), text)
        return pdf.tobytes()


def table_pdf(merged_header):
    """A ruled table of 4 rows and 3 columns, optionally with one header cell across it."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        for y in range(50, 171, 30):
            page.draw_line((50, y), (350, y))
        for x in (50, 150, 250, 350):
            top = 80 if merged_header and x in (150, 250) else 50
            page.draw_line((x, top), (x, 170))
        for row in range(4):
            for column in range(3):
                if row or not column or not merged_header:
                    page.insert_text((55 + column * 100, 70 + row * 30), f"cell {row}-{column}")
        return pdf.tobytes()


def test_text_that_crosses_columns_below_a_ruled_line_is_no_merged_cell(dataset):
    # One owner: the table is short and the signature line below looks like another row.
    path = dataset / "case_01_clean_single_owner" / "ubo_declaration.pdf"
    assert parse_pdf(path.read_bytes()).routing_reasons == {1: []}


def tier(data, **engines):
    return parse_pdf(data, **engines).parser_tier_used[1]


def test_clean_digital_pages_stay_on_the_fast_tier():
    parsed = parse_pdf(pdf_bytes(LONG_TEXT, LONG_TEXT))
    assert parsed.parser_tier_used == {1: "digital_fast", 2: "digital_fast"}
    assert parsed.routing_reasons == {1: [], 2: []}
    assert parsed.unreadable_pages == []
    assert {chunk.provenance_mode for chunk in parsed.chunks} == {"exact_bbox"}


@pytest.mark.parametrize(
    ("characters", "expected"), [(50, "digital_fast"), (49, "vlm_vision"), (0, "vlm_vision")]
)
def test_image_page_needs_fifty_characters_of_its_own(characters, expected):
    assert tier(page_with_image(0.2, "x" * characters)) == expected


@pytest.mark.parametrize(("share", "expected"), [(0.59, "digital_fast"), (0.61, "vlm_vision")])
def test_image_may_cover_less_than_sixty_percent(share, expected):
    parsed = parse_pdf(page_with_image(share))
    assert parsed.parser_tier_used == {1: expected}
    assert any("image" in reason for reason in parsed.routing_reasons[1]) == (share > 0.6)


@pytest.mark.parametrize("bad", ["\ufffd", "\ue000", "\x01"])
def test_garbled_share_counts_characters_without_a_readable_meaning(bad):
    assert garbled_share(bad + "x" * 49) == 0.02
    assert garbled_share("Müller & Søn,\n1.000 €\t") == 0.0
    assert garbled_share("") == 0.0


def test_two_percent_garbled_characters_leave_the_digital_tier(monkeypatch):
    data = pdf_bytes(LONG_TEXT)
    monkeypatch.setattr("backend.core.parser.garbled_share", lambda text: 0.019)
    assert tier(data) == "digital_fast"
    monkeypatch.setattr("backend.core.parser.garbled_share", lambda text: 0.02)
    parsed = parse_pdf(data)
    assert parsed.parser_tier_used == {1: "vlm_vision"}
    assert parsed.chunks == []  # Garbled text must not reach the rules


def test_blank_and_short_digital_pages_are_not_mistaken_for_scans():
    parsed = parse_pdf(pdf_bytes(LONG_TEXT, "", "tiny"))
    assert set(parsed.parser_tier_used.values()) == {"digital_fast"}


def test_every_page_is_routed_on_its_own():
    digital = pdf_bytes(LONG_TEXT)
    with pymupdf.open(stream=digital) as pdf, pymupdf.open(stream=scan(digital)) as scanned:
        pdf.insert_pdf(scanned)
        parsed = parse_pdf(pdf.tobytes())
    assert parsed.parser_tier_used == {1: "digital_fast", 2: "vlm_vision"}
    assert parsed.unreadable_pages == [2]
    assert [chunk.page for chunk in parsed.chunks] == [1]


# --- Page router: tier 2, layout OCR -------------------------------------------------


class FakeOcr:
    """Stands in for Docling: returns one line per text, or raises."""

    def __init__(self, *texts, confidence=0.9, error=None):
        self.texts, self.confidence, self.error = texts, confidence, error
        self.calls = []

    def read_page(self, data, page, *, ignore_text_layer):
        self.calls.append((page, ignore_text_layer))
        if self.error:
            raise self.error
        return [
            TextChunk(
                chunk_id=f"p{page}_o{index}",
                page=page,
                bbox=[0.1, 0.1 * index, 0.5, 0.1 * index + 0.05],
                text=text,
                ocr_confidence=self.confidence,
                provenance_mode="ocr_snapped_bbox",
            )
            for index, text in enumerate(self.texts, start=1)
        ]


@pytest.mark.parametrize(("confidence", "expected"), [(0.70, "layout_ocr"), (0.69, "vlm_vision")])
def test_ocr_result_is_used_from_seventy_percent_mean_confidence(confidence, expected):
    parsed = parse_pdf(scan(pdf_bytes(LONG_TEXT)), ocr=FakeOcr("A", "B", confidence=confidence))
    assert parsed.parser_tier_used == {1: expected}
    assert len(parsed.chunks) == (2 if expected == "layout_ocr" else 0)


@pytest.mark.parametrize(
    ("ocr", "reason"),
    [
        (None, "not installed"),
        (FakeOcr(), "no text"),
        (FakeOcr("\ufffd\ufffd"), "unreadable characters"),
        (FakeOcr(error=RuntimeError("SECRET page content")), "failed (RuntimeError)"),
    ],
    ids=["missing", "empty", "garbled", "crash"],
)
def test_failed_ocr_escalates_to_vision_and_says_why(ocr, reason):
    parsed = parse_pdf(scan(pdf_bytes(LONG_TEXT)), ocr=ocr)
    assert parsed.parser_tier_used == {1: "vlm_vision"}
    assert any(reason in text for text in parsed.routing_reasons[1])
    assert "SECRET" not in str(parsed.routing_reasons)


def test_ocr_only_sees_pages_that_need_it_and_does_not_trust_a_scans_text_layer():
    ocr = FakeOcr("A")
    parse_pdf(pdf_bytes(LONG_TEXT), ocr=ocr)
    assert ocr.calls == []
    parse_pdf(scan(pdf_bytes(LONG_TEXT), hidden_text=True), ocr=ocr)
    assert ocr.calls == [(1, True)]


def test_only_tables_with_merged_cells_go_to_layout_ocr():
    ocr = FakeOcr("A")
    assert tier(table_pdf(merged_header=False), ocr=ocr) == "digital_fast"
    assert tier(table_pdf(merged_header=True), ocr=ocr) == "layout_ocr"
    assert ocr.calls == [(1, False)]  # The digital text of such a page is still exact


def test_table_detection_can_be_switched_off():
    ocr = FakeOcr("A")
    parsed = parse_pdf(table_pdf(merged_header=True), ocr=ocr, detect_tables=False)
    assert parsed.routing_reasons == {1: []}
    assert ocr.calls == []


def test_complex_digital_table_keeps_its_exact_text_when_no_engine_can_do_better():
    parsed = parse_pdf(table_pdf(merged_header=True))
    assert parsed.parser_tier_used == {1: "digital_fast"}
    assert parsed.unreadable_pages == []
    assert "cell 3-2" in parsed.text
    assert any("table" in reason for reason in parsed.routing_reasons[1])


# --- Page router: tier 3, vision -----------------------------------------------------


def test_vision_text_without_a_verified_position_is_page_only():
    data = scan(pdf_bytes(LONG_TEXT))
    parsed = parse_pdf(data, vision=mock_vision(data, [LONG_TEXT]))
    (chunk,) = parsed.chunks
    assert (chunk.text, chunk.provenance_mode) == (LONG_TEXT, "page_only")
    assert chunk.bbox == [0.0, 0.0, 1.0, 1.0]
    assert parsed.parser_tier_used == {1: "vlm_vision"}
    assert parsed.unreadable_pages == []


def test_vision_text_is_snapped_to_the_position_where_ocr_read_the_same():
    data = scan(pdf_bytes(LONG_TEXT))
    parsed = parse_pdf(
        data,
        ocr=FakeOcr("nordic  tech", "DK5O", confidence=0.5),
        vision=mock_vision(data, ["Nordic Tech", "DK50"]),
    )
    snapped, misread = parsed.chunks
    assert snapped.provenance_mode == "ocr_snapped_bbox"
    assert snapped.bbox == pytest.approx([0.1, 0.1, 0.5, 0.15])
    assert snapped.ocr_confidence == 0.95  # Two independent readers agree on this line
    assert misread.provenance_mode == "page_only"


def test_repeated_text_is_snapped_in_reading_order_only_if_the_counts_agree():
    data = scan(pdf_bytes(LONG_TEXT))
    ocr = FakeOcr("50%", "50%", confidence=0.5)
    both = parse_pdf(data, ocr=ocr, vision=mock_vision(data, ["50%", "50%"])).chunks
    assert [chunk.bbox[1] for chunk in both] == [0.1, 0.2]
    (single,) = parse_pdf(data, ocr=ocr, vision=mock_vision(data, ["50%"])).chunks
    assert single.provenance_mode == "page_only"


def test_hidden_text_layer_gives_positions_but_never_text():
    data = scan(pdf_bytes(LONG_TEXT), hidden_text=True)
    assert parse_pdf(data).chunks == []
    (chunk,) = parse_pdf(data, vision=mock_vision(data, [LONG_TEXT])).chunks
    assert chunk.provenance_mode == "ocr_snapped_bbox"
    (chunk,) = parse_pdf(data, vision=mock_vision(data, ["Something else"])).chunks
    assert chunk.provenance_mode == "page_only"


def test_page_that_no_engine_can_read_is_reported_as_unreadable():
    parsed = parse_pdf(scan(pdf_bytes(LONG_TEXT)))
    assert parsed.unreadable_pages == [1]
    assert parsed.parser_tier_used == {1: "vlm_vision"}


@pytest.mark.parametrize("confidence", [-1.0, 7.0, float("nan")])
def test_nonsense_vision_confidence_counts_as_zero(confidence):
    data = scan(pdf_bytes(LONG_TEXT))
    vision = mock_vision(data, ["A", " "], confidence=confidence)
    (chunk,) = parse_pdf(data, vision=vision).chunks
    assert chunk.ocr_confidence == 0.0


def test_huge_pages_are_rendered_at_a_bounded_size():
    with pymupdf.open() as pdf:
        pdf.new_page(width=14_000, height=7_000)
        image = pymupdf.Pixmap(render_page(pdf.tobytes(), 1))
    assert max(image.width, image.height) <= 2_001


def test_rereading_with_vision_replaces_one_page_and_keeps_known_positions():
    data = pdf_bytes(f"{LONG_TEXT} one", f"{LONG_TEXT} two")
    parsed = parse_pdf(data)
    vision = mock_vision(data, [], [f"{LONG_TEXT} two", "extra"])
    reread = reread_with_vision(data, parsed, {2}, vision, "why")
    assert reread.parser_tier_used == {1: "digital_fast", 2: "vlm_vision"}
    assert reread.routing_reasons[2] == ["why"]
    assert reread.chunks[0] == parsed.chunks[0]
    assert reread.chunks[1].bbox == parsed.chunks[1].bbox
    assert reread.chunks[2].provenance_mode == "page_only"
    assert parsed.parser_tier_used[2] == "digital_fast"  # The first result is left alone


def test_rereading_keeps_the_text_if_vision_reads_nothing():
    data = pdf_bytes(LONG_TEXT)
    parsed = parse_pdf(data)
    reread = reread_with_vision(data, parsed, {1}, MockVision(), "why")
    assert reread.chunks == parsed.chunks
    assert reread.parser_tier_used == {1: "digital_fast"}
    assert reread.routing_reasons[1][0] == "why"
