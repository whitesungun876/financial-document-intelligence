"""Turns promoted overrides into regression fixtures without personal data, and replays them.

A fixture stores what a rule saw and what a reviewer says it should have concluded. IBANs, birth
dates and names are replaced by stand-ins. Quotes, the reviewer and the free-text reason are left
out. Company names and addresses stay, because the rules compare them.
"""

import re
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.core.case_manager import EvalCandidate
from backend.core.domain import DomainPack
from backend.core.pii import NameLabels, PersonalValue, find_personal_data, stand_in
from backend.core.schemas import Case, Document, ExtractedField, RuleOverride, RuleStatus

DEFAULT_FEEDBACK_DIR = Path(__file__).resolve().parents[2] / "evals" / "feedback_cases"
REDACTED = "[redacted]"

CorrectedFields = dict[str, str | float | None]


class FeedbackFixture(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fixture_version: Literal[1] = 1
    case_id: str
    rule_id: str
    domain: str
    category: Literal["EXTRACTION_ERROR", "FALSE_POSITIVE_RULE", "DOCUMENT_QUALITY"]
    expected_rule_status: RuleStatus
    reference_date: date
    documents: list[Document]
    corrected_fields: CorrectedFields
    source_override_timestamp: str


class SkippedOverride(BaseModel):
    case_id: str
    rule_id: str
    reason: str


class ExportReport(BaseModel):
    exported: list[str]  # File names
    skipped: list[SkippedOverride]


class FeedbackError(ValueError):
    """An override or fixture cannot be used. The message never contains values."""


def export_overrides(
    candidates: Iterable[EvalCandidate], packs: Mapping[str, DomainPack], directory: Path
) -> ExportReport:
    """Write one file per case and rule. The latest run wins if a case has several."""
    latest = {(item.case_id, item.result.rule_id): item for item in candidates}
    report = ExportReport(exported=[], skipped=[])
    for (case_id, rule_id), candidate in latest.items():
        try:
            fixture = _build_fixture(candidate, packs[candidate.domain])
        except FeedbackError as error:
            skipped = SkippedOverride(case_id=case_id, rule_id=rule_id, reason=str(error))
            report.skipped.append(skipped)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{case_id}_{rule_id}.json"
        (directory / name).write_text(fixture.model_dump_json(indent=2) + "\n", encoding="utf-8")
        report.exported.append(name)
    return report


def check_fixture(fixture: FeedbackFixture, packs: Mapping[str, DomainPack]) -> str | None:
    """Replay a fixture and return what is wrong, or None if the reviewer's verdict holds."""
    if fixture.domain not in packs:
        return f"unknown domain {fixture.domain}"
    pack = packs[fixture.domain]
    try:
        if _sanitize(fixture, pack) != fixture:
            return "not sanitized: it may contain personal data"
        status = _replay(fixture, pack)
    except FeedbackError as error:
        return str(error)
    if status != fixture.expected_rule_status:
        return f"expected {fixture.expected_rule_status}, got {status}"
    return None


def _build_fixture(candidate: EvalCandidate, pack: DomainPack) -> FeedbackFixture:
    stored = dict(candidate.result.human_override or {})
    timestamp = stored.pop("timestamp", "")
    if stored.get("category") == "POLICY_EXCEPTION":
        raise FeedbackError("a POLICY_EXCEPTION applies to one case only")
    try:
        override = RuleOverride.model_validate(stored)
    except ValidationError:
        raise FeedbackError("the stored record is not a valid override") from None
    if override.category == "EXTRACTION_ERROR" and not override.corrected_fields:
        raise FeedbackError("an EXTRACTION_ERROR needs corrected_fields to be replayed")

    original = FeedbackFixture(
        case_id=candidate.case_id,
        rule_id=candidate.result.rule_id,
        domain=candidate.domain,
        category=override.category,
        expected_rule_status=override.status,
        reference_date=candidate.reference_date,
        documents=candidate.documents,
        corrected_fields=override.corrected_fields,
        source_override_timestamp=timestamp,
    )
    sanitized = _sanitize(original, pack)
    if _still_personal(original, sanitized, pack):
        raise FeedbackError("personal data is left in a company name, an address or another field")
    if _replay(sanitized, pack) != _replay(original, pack):
        raise FeedbackError("the rule reacts differently once personal data is removed")
    return sanitized


# --- Replay --------------------------------------------------------------------------


def _replay(fixture: FeedbackFixture, pack: DomainPack) -> RuleStatus:
    documents = {d.doc_type: d.model_copy(deep=True) for d in fixture.documents}
    for name, value in fixture.corrected_fields.items():
        doc_type, field_name = _resolve(pack, name)
        if doc_type not in documents:
            raise FeedbackError(f"a corrected field belongs to {doc_type}, which is missing")
        document = documents[doc_type]
        # A person vouches for the value, so the quote and confidence of the misreading are void.
        corrected = ExtractedField(
            field_name=field_name,
            value=value,
            confidence=1.0,
            confidence_signals={"human_corrected": True},
        )
        others = [field for field in document.fields if field.field_name != field_name]
        document.fields = [*others, corrected]

    case = Case(case_id=fixture.case_id, domain=pack.name, documents=list(documents.values()))
    for result in pack.rule_engine.run(case, fixture.reference_date):
        if result.rule_id == fixture.rule_id:
            return result.status
    raise FeedbackError(f"unknown rule {fixture.rule_id}")


def _resolve(pack: DomainPack, name: str) -> tuple[str, str]:
    try:
        return pack.resolve_field(name)
    except ValueError as error:
        raise FeedbackError(str(error)) from None


# --- Sanitizing ----------------------------------------------------------------------


def _sanitize(fixture: FeedbackFixture, pack: DomainPack) -> FeedbackFixture:
    labels = NameLabels()
    documents = []
    for document in fixture.documents:
        copy = document.model_copy(deep=True)
        for field in copy.fields:
            field.value = _replace(pack, labels, copy.doc_type, field.field_name, field.value)
            if field.evidence:
                field.evidence.quote = REDACTED  # May hold more than the value itself
        documents.append(copy)
    corrected = {
        name: _replace(pack, labels, *_resolve(pack, name), value)
        for name, value in fixture.corrected_fields.items()
    }
    return fixture.model_copy(update={"documents": documents, "corrected_fields": corrected})


def _replace(pack: DomainPack, labels: NameLabels, doc_type: str, name: str, value):
    kind = pack.personal_kind(doc_type, name)
    if kind is None or value is None or not str(value).strip():
        return value
    return labels.label(str(value)) if kind == "name" else stand_in(kind, str(value))


def _still_personal(
    original: FeedbackFixture, sanitized: FeedbackFixture, pack: DomainPack
) -> bool:
    known = [
        PersonalValue(kind, str(value))
        for doc_type, name, value in _values(original, pack)
        if (kind := pack.personal_kind(doc_type, name)) and value is not None
    ]
    if find_personal_data(sanitized.model_dump_json(), known):
        return True
    # A family company or a "c/o" address may carry only part of a name.
    parts = {
        part
        for kind, value in known
        if kind == "name"
        for part in re.findall(r"\w{3,}", value.casefold())
    }
    public = " ".join(
        str(value)
        for doc_type, name, value in _values(sanitized, pack)
        if pack.personal_kind(doc_type, name) is None
    )
    return not parts.isdisjoint(re.findall(r"\w+", public.casefold()))


def _values(fixture: FeedbackFixture, pack: DomainPack):
    """Every stored value as (doc_type, field name, value)."""
    for document in fixture.documents:
        for field in document.fields:
            yield document.doc_type, field.field_name, field.value
    for name, value in fixture.corrected_fields.items():
        yield *_resolve(pack, name), value
