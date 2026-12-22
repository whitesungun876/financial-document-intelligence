"""Offline stand-ins for the LLM that read the synthetic PDF layouts by position.

Text that a vision model read has no reliable position. Such pages are read in the order in which
the model returned the lines.

They only understand documents from evals/generate_synthetic_kyb.py. For any other layout they
return nothing, which sends the case to manual review.
"""

from backend.core.extractor import RawExtraction, RawField
from backend.core.parser import ParsedDocument, TextChunk

MOCK_CONFIDENCE = 0.95
SAME_LINE = 0.005  # Largest vertical offset within one line, as a share of page height
SAME_COLUMN = 0.01


def read_company_registry(parsed: ParsedDocument) -> RawExtraction:
    fields = _labelled_fields(
        parsed,
        {
            "Company name": "company_name",
            "Registration number": "registration_number",
            "Registered address": "registered_address",
            "Date of incorporation": "incorporation_date",
            "Extract issued on": "issue_date",
        },
    )
    for index, label in enumerate(_find_all(parsed, "Director")):
        fields.append(_raw(f"directors[{index}]", _right_of(parsed, label)))
    return RawExtraction(fields=fields)


def read_ubo_declaration(parsed: ParsedDocument) -> RawExtraction:
    fields = _labelled_fields(parsed, {"Declared on": "declaration_date"})
    for intro in _find_all(parsed, "The undersigned declares the following shareholders of:"):
        fields.append(_raw("company_name", _nearest_below(parsed, intro)))

    columns = {
        name: _find_all(parsed, header)
        for header, name in {
            "Full name": "full_name",
            "Ownership": "ownership_pct",
            "Date of birth": "dob",
            "Nationality": "nationality",
        }.items()
    }
    end = _find_all(parsed, "Declared on")
    if not all(columns.values()) or not end:
        return RawExtraction(fields=fields)

    if _lacks_positions(parsed):
        start = parsed.chunks.index(columns["nationality"][0]) + 1
        cells = parsed.chunks[start : parsed.chunks.index(end[0])]
        for number, cell in enumerate(cells):
            index, column = divmod(number, len(columns))
            fields.append(_raw(f"shareholders[{index}].{list(columns)[column]}", cell))
        return RawExtraction(fields=fields)

    name_header = columns["full_name"][0]
    rows = [
        chunk
        for chunk in parsed.chunks
        if _same_column(chunk, name_header) and name_header.bbox[3] < chunk.bbox[1] < end[0].bbox[1]
    ]
    for index, row in enumerate(rows):
        for name, headers in columns.items():
            cell = next(
                (
                    chunk
                    for chunk in parsed.chunks
                    if _same_line(chunk, row) and _same_column(chunk, headers[0])
                ),
                None,
            )
            fields.append(_raw(f"shareholders[{index}].{name}", cell))
    return RawExtraction(fields=fields)


def read_bank_statement(parsed: ParsedDocument) -> RawExtraction:
    fields = _labelled_fields(
        parsed, {"Statement date": "statement_date", "Currency": "currency", "IBAN": "iban"}
    )
    # The holder's name and address are printed without labels: directly above the IBAN, and to
    # the left of these two labels.
    if _lacks_positions(parsed):
        for name, neighbour in {
            "account_holder_name": "Statement date",
            "billing_address": "Currency",
        }.items():
            for label in _find_all(parsed, neighbour):
                index = parsed.chunks.index(label)
                fields.append(_raw(name, parsed.chunks[index - 1] if index else None))
        return RawExtraction(fields=fields)
    for label in _find_all(parsed, "IBAN"):
        above = [
            chunk
            for chunk in parsed.chunks
            if _same_column(chunk, label) and chunk.bbox[1] < label.bbox[1]
        ]
        if len(above) >= 2:
            holder, address = sorted(above, key=lambda chunk: chunk.bbox[1])[-2:]
            fields += [_raw("account_holder_name", holder), _raw("billing_address", address)]
    return RawExtraction(fields=fields)


def _labelled_fields(parsed: ParsedDocument, labels: dict[str, str]) -> list[RawField]:
    return [
        _raw(name, _right_of(parsed, label))
        for text, name in labels.items()
        for label in _find_all(parsed, text)
    ]


def _raw(name: str, chunk: TextChunk | None) -> RawField:
    return RawField(
        field_name=name,
        value=chunk.text if chunk else None,
        evidence_chunk_id=chunk.chunk_id if chunk else None,
        confidence=MOCK_CONFIDENCE,
    )


def _lacks_positions(parsed: ParsedDocument) -> bool:
    return any(chunk.provenance_mode == "page_only" for chunk in parsed.chunks)


def _following(parsed: ParsedDocument, label: TextChunk) -> TextChunk | None:
    return next(iter(parsed.chunks[parsed.chunks.index(label) + 1 :]), None)


def _find_all(parsed: ParsedDocument, text: str) -> list[TextChunk]:
    return [chunk for chunk in parsed.chunks if chunk.text == text]


def _right_of(parsed: ParsedDocument, label: TextChunk) -> TextChunk | None:
    if _lacks_positions(parsed):
        return _following(parsed, label)
    candidates = [
        chunk
        for chunk in parsed.chunks
        if _same_line(chunk, label) and chunk.bbox[0] > label.bbox[2]
    ]
    return min(candidates, key=lambda chunk: chunk.bbox[0], default=None)


def _nearest_below(parsed: ParsedDocument, anchor: TextChunk) -> TextChunk | None:
    if _lacks_positions(parsed):
        return _following(parsed, anchor)
    candidates = [
        chunk
        for chunk in parsed.chunks
        if _same_column(chunk, anchor) and chunk.bbox[1] > anchor.bbox[1]
    ]
    return min(candidates, key=lambda chunk: chunk.bbox[1], default=None)


def _same_line(a: TextChunk, b: TextChunk) -> bool:
    return a.page == b.page and abs(a.bbox[1] - b.bbox[1]) < SAME_LINE


def _same_column(a: TextChunk, b: TextChunk) -> bool:
    return a.page == b.page and abs(a.bbox[0] - b.bbox[0]) < SAME_COLUMN
