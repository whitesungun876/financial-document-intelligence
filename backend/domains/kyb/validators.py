"""Deterministic evaluators for the KYB ruleset. No LLM output decides a verdict here.

A rule only passes when its inputs were present and readable. If they were not, the rule
returns REVIEW_NEEDED, so that an extraction gap can never look like a clean result.

Messages may end up in logs, so they never contain IBANs or dates of birth.
"""

import json
import re
import unicodedata
from collections.abc import Callable, Iterable
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from functools import wraps
from itertools import combinations
from pathlib import Path
from typing import Any

from backend.core.rule_engine import Evaluator
from backend.core.schemas import (
    Case,
    Document,
    ExtractedField,
    RuleDefinition,
    RuleResult,
    RuleStatus,
)

ShareholderFields = dict[str, ExtractedField]

RULESET_PATH = Path(__file__).with_name("ruleset.json")
EVALUATORS: dict[str, Evaluator] = {}

_IBAN_FORMAT = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}")
_SHAREHOLDER_FIELD = re.compile(r"shareholders\[(\d+)\]\.(\w+)")
_LIST_INDEX = re.compile(r"\[\d+\]")


def load_ruleset() -> list[RuleDefinition]:
    rules = json.loads(RULESET_PATH.read_text(encoding="utf-8"))
    return [RuleDefinition.model_validate(rule) for rule in rules]


# --- Shared plumbing -----------------------------------------------------------------


class CannotEvaluateError(Exception):
    """A rule's input is missing or unreadable, so a human has to look at it."""

    def __init__(self, reason: str, fields: Iterable[ExtractedField] = ()):
        super().__init__(reason)
        self.fields = list(fields)


def _evaluator(name: str) -> Callable[[Evaluator], Evaluator]:
    """Register an evaluator under the name used in ruleset.json."""

    def register(function: Evaluator) -> Evaluator:
        @wraps(function)
        def evaluate(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
            try:
                return function(case, rule, reference_date)
            except CannotEvaluateError as error:
                return _result(rule, "REVIEW_NEEDED", f"Cannot evaluate: {error}.", error.fields)

        EVALUATORS[name] = evaluate
        return evaluate

    return register


def _result(
    rule: RuleDefinition,
    status: RuleStatus,
    message: str,
    fields: Iterable[ExtractedField] = (),
) -> RuleResult:
    return RuleResult(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        status=status,
        severity=rule.severity,
        message=message,
        evidences=[field.evidence for field in fields if field.evidence],
    )


def _sole_document(case: Case, doc_type: str) -> Document:
    documents = case.documents_of_type(doc_type)
    if not documents:
        raise CannotEvaluateError(f"{doc_type} is missing")
    if len(documents) > 1:
        raise CannotEvaluateError(f"{len(documents)} {doc_type} documents, expected one")
    return documents[0]


def _text_field(case: Case, doc_type: str, name: str) -> ExtractedField:
    """Return a field whose value is a string with at least one letter or digit."""
    field = _sole_document(case, doc_type).field(name)
    if field is None or not isinstance(field.value, str) or not re.search(r"[^\W_]", field.value):
        raise CannotEvaluateError(f"{doc_type}.{name} was not read", [field] if field else [])
    return field


def _parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _parse_percentage(field: ExtractedField | None) -> Decimal | None:
    if field is None or isinstance(field.value, bool):
        return None
    try:
        percentage = Decimal(str(field.value))
    except InvalidOperation:
        return None
    if not percentage.is_finite() or not 0 <= percentage <= 100:
        return None
    return percentage


def _shareholders(case: Case) -> list[ShareholderFields]:
    """Group indexed fields such as ``shareholders[0].dob`` by shareholder."""
    grouped: dict[int, ShareholderFields] = {}
    for field in _sole_document(case, "ubo_declaration").fields:
        match = _SHAREHOLDER_FIELD.fullmatch(field.field_name)
        if match:
            grouped.setdefault(int(match[1]), {})[match[2]] = field
    if not grouped:
        raise CannotEvaluateError("no shareholders were read from ubo_declaration")
    return [grouped[index] for index in sorted(grouped)]


def _is_blank(field: ExtractedField | None) -> bool:
    return field is None or field.value is None or not str(field.value).strip()


# --- Normalization and checksums -----------------------------------------------------


def split_legal_form(name: str, legal_suffixes: Iterable[str]) -> tuple[str, str | None]:
    """Return the normalized base name and the legal form, or None if the form is omitted."""
    text = unicodedata.normalize("NFKC", name).casefold().replace(".", "").replace(",", " ")
    text = " ".join(text.split())
    suffixes = "|".join(re.escape(suffix) for suffix in legal_suffixes)
    match = re.fullmatch(rf"(.+)\s({suffixes})", text)
    return (match[1], match[2]) if match else (text, None)


def name_similarity(left: str, right: str) -> float:
    # SequenceMatcher can score (a, b) and (b, a) differently, so fix the order.
    first, second = sorted((left, right))
    return SequenceMatcher(None, first, second, autojunk=False).ratio()


def normalize_address(address: str) -> str:
    text = unicodedata.normalize("NFKC", address).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def _compact_iban(iban: str) -> str:
    return "".join(iban.split()).upper()


def has_iban_format(iban: str) -> bool:
    """Check only the structure, so that a wrong checksum stays a finding of its own."""
    return _IBAN_FORMAT.fullmatch(_compact_iban(iban)) is not None


def is_valid_iban(iban: str) -> bool:
    """Check the ISO 13616 structure and mod-97 checksum (not country-specific lengths)."""
    compact = _compact_iban(iban)
    if not has_iban_format(iban) or not 2 <= int(compact[2:4]) <= 98:
        return False
    rearranged = compact[4:] + compact[:4]
    return int("".join(str(int(character, 36)) for character in rearranged)) % 97 == 1


# --- Rules ---------------------------------------------------------------------------


@_evaluator("required_documents")
def check_required_documents(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    missing = [
        doc_type
        for doc_type in rule.params["required_doc_types"]
        if not case.documents_of_type(doc_type)
    ]
    if missing:
        return _result(rule, "FAIL", f"Missing required documents: {', '.join(missing)}.")
    return _result(rule, "PASS", "All required documents are present.")


@_evaluator("company_name_match")
def check_company_name(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    fields: list[ExtractedField] = []
    problems: list[str] = []
    for doc_type, field_name in rule.params["name_fields"].items():
        try:
            fields.append(_text_field(case, doc_type, field_name))
        except CannotEvaluateError as error:
            problems.append(str(error))

    parts = [split_legal_form(field.value, rule.params["legal_suffixes"]) for field in fields]
    names = [name for name, _ in parts]
    legal_forms = sorted({form for _, form in parts if form})
    lowest = min((name_similarity(a, b) for a, b in combinations(names, 2)), default=None)

    # A conflict between two readable names stands even if the third is unreadable.
    if lowest is not None and lowest < rule.params["review_ratio"]:
        message = f"Company names differ (lowest similarity {lowest:.2f})."
        return _result(rule, "FAIL", message, fields)
    if problems:
        raise CannotEvaluateError("; ".join(problems), fields)
    if len(set(names)) > 1:
        message = f"Company names are similar but not identical (lowest similarity {lowest:.2f})."
        return _result(rule, "REVIEW_NEEDED", message, fields)
    if len(legal_forms) > 1:
        message = f"Same name but conflicting legal forms: {', '.join(legal_forms)}."
        return _result(rule, "REVIEW_NEEDED", message, fields)
    return _result(rule, "PASS", "Company names match across all documents.", fields)


@_evaluator("address_match")
def check_address_match(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    registered = _text_field(case, "company_registry", "registered_address")
    billing = _text_field(case, "bank_statement", "billing_address")
    fields = [registered, billing]
    if normalize_address(registered.value) != normalize_address(billing.value):
        message = "Registered address and bank billing address differ."
        return _result(rule, "REVIEW_NEEDED", message, fields)
    return _result(rule, "PASS", "Registered and billing addresses match.", fields)


@_evaluator("ownership_sum")
def check_ownership_sum(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    fields = [holder.get("ownership_pct") for holder in _shareholders(case)]
    percentages = [_parse_percentage(field) for field in fields]
    present = [field for field in fields if field is not None]
    if None in percentages:
        raise CannotEvaluateError("an ownership percentage is missing or invalid", present)

    # Decimal keeps the tolerance exact; float sums drift around the 0.01 boundary.
    total = sum(percentages, Decimal(0))
    expected = Decimal(str(rule.params["expected_pct"]))
    if abs(total - expected) > Decimal(str(rule.params["tolerance_pct"])):
        message = f"Ownership sums to {total}%, expected {expected}%."
        return _result(rule, "FAIL", message, present)
    return _result(rule, "PASS", f"Ownership sums to {total}%.", present)


@_evaluator("beneficial_owner_identity")
def check_beneficial_owners(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    threshold = Decimal(str(rule.params["threshold_pct"]))
    failures: list[str] = []
    failed_fields: list[ExtractedField] = []
    unclear_fields: list[ExtractedField] = []
    unclear = False

    for position, holder in enumerate(_shareholders(case), start=1):
        missing = [
            label
            for name, label in rule.params["required_fields"].items()
            if _is_blank(holder.get(name))
        ]
        if not missing:
            continue
        shown = [holder[name] for name in ("full_name", "ownership_pct") if name in holder]
        percentage = _parse_percentage(holder.get("ownership_pct"))
        if percentage is None:
            unclear = True
            unclear_fields += shown
        elif percentage >= threshold:
            name = holder.get("full_name")
            label = f"shareholder {position}" if _is_blank(name) else name.value
            failures.append(f"{label} ({percentage}%) lacks {', '.join(missing)}")
            failed_fields += shown

    if failures:
        return _result(rule, "FAIL", f"{'; '.join(failures)}.", failed_fields)
    if unclear:
        raise CannotEvaluateError(
            "a shareholder lacks identity data and has no valid ownership percentage",
            unclear_fields,
        )
    return _result(rule, "PASS", f"All owners at or above {threshold}% are identified.")


@_evaluator("document_freshness")
def check_freshness(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    doc_type, field_name = rule.params["doc_type"], rule.params["date_field"]
    field = _sole_document(case, doc_type).field(field_name)
    issued = _parse_date(field.value) if field else None
    if field is None or issued is None:
        raise CannotEvaluateError(
            f"{doc_type}.{field_name} is missing or not an ISO date", [field] if field else []
        )
    age = (reference_date - issued).days
    if age < 0:
        raise CannotEvaluateError(
            f"{doc_type}.{field_name} is after the reference date {reference_date}", [field]
        )
    limit = rule.params["max_age_days"]
    status: RuleStatus = "PASS" if age <= limit else "FAIL"
    return _result(rule, status, f"{doc_type} is {age} days old (limit {limit}).", [field])


@_evaluator("iban_checksum")
def check_iban(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    field = _text_field(case, "bank_statement", "iban")
    if not is_valid_iban(field.value):
        return _result(rule, "FAIL", "IBAN is malformed or fails its checksum.", [field])
    return _result(rule, "PASS", "IBAN checksum is valid.", [field])


@_evaluator("critical_field_confidence")
def check_confidence(case: Case, rule: RuleDefinition, reference_date: date) -> RuleResult:
    critical = set(rule.params["critical_fields"])
    minimum = rule.params["min_confidence"]
    checked = [
        (f"{document.doc_type}.{field.field_name}", field)
        for document in case.documents
        for field in document.fields
        if f"{document.doc_type}.{_LIST_INDEX.sub('[*]', field.field_name)}" in critical
    ]
    unread = [
        f"{document.doc_type} page {page}"
        for document in case.documents
        for page in document.unreadable_pages
    ]
    if unread:
        raise CannotEvaluateError(f"these pages could not be read: {', '.join(unread)}")
    if not checked:
        raise CannotEvaluateError("no critical fields were read")
    low = [
        (name, field)
        for name, field in checked
        if field.confidence < minimum or field.confidence_signals.get("grounding_match") is False
    ]
    if low:
        names = ", ".join(name for name, _ in low)
        message = f"Confidence below {minimum} or not found at the cited position: {names}."
        return _result(rule, "REVIEW_NEEDED", message, [field for _, field in low])
    return _result(rule, "PASS", f"All critical fields have confidence of at least {minimum}.")
