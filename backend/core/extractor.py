"""Schema-enforced extraction with evidence and a composite confidence.

The model only copies text and cites a chunk. Type conversion, grounding and confidence are
computed here, so a value the model invented can never look trustworthy.
"""

import json
import math
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, get_args, get_origin

from pydantic import BaseModel

from backend.core.llm.client import StructuredLLM
from backend.core.parser import (
    ParsedDocument,
    TextChunk,
    compact_text,
    fold_text,
    score_or_zero,
)
from backend.core.schemas import Document, EvidenceSpan, ExtractedField

# Multiplier for a value that does not parse; keeps it below any sensible review limit.
INVALID_FORMAT_FACTOR = 0.5
# Highest confidence for a value whose position on the page nothing confirms.
PAGE_ONLY_CONFIDENCE_CAP = 0.75
PLACEHOLDERS = {"", "-", "–", "—", "n/a", "none", "null", "not provided", "not available"}

_LIST_INDEX = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*%?")


class RawField(BaseModel):
    """What the model returns for one field: text copied verbatim, and where it was read."""

    field_name: str
    value: str | None
    evidence_chunk_id: str | None
    confidence: float


class RawExtraction(BaseModel):
    fields: list[RawField]


@dataclass(frozen=True)
class DocumentSpec:
    """Everything a domain pack declares about one document type."""

    facts_model: type[BaseModel]
    prompt: str
    classify_keywords: tuple[str, ...]  # All must occur for automatic classification
    mock_reader: Callable[[ParsedDocument], RawExtraction]  # Offline stand-in for the LLM
    # Extra format checks for text fields, by field name
    format_checks: Mapping[str, Callable[[str], bool]] = field(default_factory=dict)

    def has_field(self, name: str) -> bool:
        """Whether the document type has this field, e.g. ``iban`` or ``shareholders[0].dob``."""
        return "[*]" not in name and field_template(name) in dict(_leaf_types(self.facts_model))


class Extractor:
    """Extracts with the given LLM, or offline with the domain's mock readers if it is None."""

    def __init__(self, llm: StructuredLLM | None = None):
        self._llm = llm
        self.name = llm.name if llm else "mock"

    def extract(
        self, parsed: ParsedDocument, spec: DocumentSpec, document_id: str, doc_type: str
    ) -> Document:
        raw = self._read(parsed, spec)
        types = dict(_leaf_types(spec.facts_model))
        chunks = {chunk.chunk_id: chunk for chunk in parsed.chunks}

        answers: dict[str, list[RawField]] = {}
        for raw_field in raw.fields:
            if field_template(raw_field.field_name) in types:
                answers.setdefault(raw_field.field_name, []).append(raw_field)

        fields = []
        for name in _expected_names(types, answers):
            given = answers.get(name)
            if not given:
                fields.append(ExtractedField(field_name=name, confidence=0.0))
                continue
            template = field_template(name)
            extracted = _build_field(
                given[0],
                types[template],
                spec.format_checks.get(template),
                chunks,
                document_id,
                doc_type,
            )
            if len(given) > 1:
                extracted.confidence = 0.0
                extracted.confidence_signals["conflicting_values"] = True
            fields.append(extracted)
        return Document(
            document_id=document_id,
            doc_type=doc_type,
            fields=fields,
            parser_tier_used=parsed.parser_tier_used,
            routing_reasons=parsed.routing_reasons,
            unreadable_pages=parsed.unreadable_pages,
        )

    def _read(self, parsed: ParsedDocument, spec: DocumentSpec) -> RawExtraction:
        if self._llm is None:
            return spec.mock_reader(parsed)
        names = "\n".join(f"- {name}" for name, _ in _leaf_types(spec.facts_model))
        return self._llm.generate(
            system=f"{spec.prompt}\n\nFields:\n{names}",
            prompt="\n".join(_chunk_line(chunk) for chunk in parsed.chunks),
            response_model=RawExtraction,
        )


def _chunk_line(chunk: TextChunk) -> str:
    """One JSON object per chunk. The position lets the model relate labels and columns."""
    record: dict[str, Any] = {"id": chunk.chunk_id, "page": chunk.page}
    if chunk.provenance_mode != "page_only":
        record |= {"x": round(chunk.bbox[0], 3), "y": round(chunk.bbox[1], 3)}
    return json.dumps(record | {"text": chunk.text}, ensure_ascii=False)


# --- Field names ---------------------------------------------------------------------


def _leaf_types(model: type[BaseModel], prefix: str = "") -> Iterator[tuple[str, type]]:
    """Yield ("shareholders[*].dob", date) style pairs for every leaf of a facts model."""
    for name, info in model.model_fields.items():
        kind: Any = info.annotation
        path = f"{prefix}{name}"
        if get_origin(kind) is list:
            path = f"{path}[*]"
        elif type(None) not in get_args(kind):
            raise TypeError(f"{model.__name__}.{name} must be optional or a list")
        kind = next(arg for arg in get_args(kind) if arg is not type(None))
        if isinstance(kind, type) and issubclass(kind, BaseModel):
            yield from _leaf_types(kind, f"{path}.")
        else:
            yield path, kind


def field_template(name: str) -> str:
    return _LIST_INDEX.sub("[*]", name)


def _expected_names(types: Mapping[str, type], answers: Mapping[str, Any]) -> Iterator[str]:
    """Every scalar field, plus every leaf of each list item the model mentioned."""
    indexes: dict[str, set[int]] = {}
    for name in answers:
        if match := _LIST_INDEX.search(name):
            indexes.setdefault(name[: match.start()], set()).add(int(match[1]))
    listed: set[str] = set()
    for template in types:
        list_name, marker, _ = template.partition("[*]")
        if not marker:
            yield template
        elif list_name not in listed:
            listed.add(list_name)
            leaves = [leaf for leaf in types if leaf.startswith(f"{list_name}[*]")]
            for index in sorted(indexes.get(list_name, ())):
                yield from (leaf.replace("[*]", f"[{index}]", 1) for leaf in leaves)


# --- Values and confidence -----------------------------------------------------------


def _build_field(
    raw: RawField,
    kind: type,
    format_check: Callable[[str], bool] | None,
    chunks: Mapping[str, TextChunk],
    document_id: str,
    doc_type: str,
) -> ExtractedField:
    # The model's own score can only lower the result, never vouch for a value.
    score = score_or_zero(raw.confidence)
    text = (raw.value or "").strip()
    if text.casefold() in PLACEHOLDERS:
        return ExtractedField(
            field_name=raw.field_name,
            confidence=score,
            confidence_signals={"llm_confidence": score},
        )

    chunk = chunks.get(raw.evidence_chunk_id or "")
    value, valid = _convert(text, kind, format_check)
    signals = {
        "grounding_match": chunk is not None and is_grounded(text, chunk.text),
        "format_valid": valid,
        "ocr_conf": chunk.ocr_confidence if chunk else None,
        "llm_confidence": score,
        "provenance_mode": chunk.provenance_mode if chunk else None,
    }
    evidence = None
    if chunk:
        evidence = EvidenceSpan(
            document_id=document_id,
            doc_type=doc_type,
            page=chunk.page,
            bbox=chunk.bbox,
            quote=chunk.text,
            provenance_mode=chunk.provenance_mode,
        )
    return ExtractedField(
        field_name=raw.field_name,
        value=value,
        confidence=composite_confidence(signals),
        confidence_signals=signals,
        evidence=evidence,
    )


def composite_confidence(signals: Mapping[str, Any]) -> float:
    if not signals["grounding_match"]:
        return 0.0
    score = min(signals["llm_confidence"], signals["ocr_conf"])
    if signals["provenance_mode"] == "page_only":
        score = min(score, PAGE_ONLY_CONFIDENCE_CAP)
    return score if signals["format_valid"] else score * INVALID_FORMAT_FACTOR


def is_grounded(value: str, source: str) -> bool:
    """Check that the value occurs in the source, ignoring case and whitespace.

    It must not be part of a longer word or number: "0.0%" is not found in "60.0%".
    """
    characters = compact_text(value)
    pattern = r"\s*".join(re.escape(character) for character in characters)
    bounded = rf"(?<!\w)(?<!\d[.,]){pattern}(?!\w)(?![.,]\d)"
    return bool(characters) and re.search(bounded, fold_text(source)) is not None


def _convert(text: str, kind: type, format_check: Callable[[str], bool] | None) -> tuple[Any, bool]:
    """Return the typed value, or the original text if it does not parse."""
    if kind is date:
        try:
            return date.fromisoformat(text).isoformat(), True
        except ValueError:
            return text, False
    if kind is float:
        match = _NUMBER.fullmatch(text)
        number = float(match[1]) if match else math.inf
        return (number, True) if math.isfinite(number) else (text, False)
    return text, format_check is None or format_check(text)
