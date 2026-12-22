"""Finds personal data in text and replaces it by stand-ins that behave the same in rules."""

import re
from collections.abc import Iterable
from datetime import date
from typing import Literal, NamedTuple

PersonalKind = Literal["iban", "birth_date", "name"]

BIRTH_DATE_STAND_IN = "1900-01-01"

_IBAN = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}")
_IBAN_IN_TEXT = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]){11,30}")


class PersonalValue(NamedTuple):
    kind: PersonalKind
    value: str


class NameLabels:
    """Gives every person one label, so that rules still see who is the same person."""

    def __init__(self) -> None:
        self._labels: dict[str, str] = {}

    def label(self, name: str) -> str:
        return self._labels.setdefault(_fold(name), f"Person {len(self._labels) + 1}")


def stand_in(kind: Literal["iban", "birth_date"], value: str | None) -> str | None:
    """Replace a value without changing whether it is missing, well-formed or valid.

    Applying this twice changes nothing more, which shows whether a value was replaced already.
    """
    if value is None or not value.strip():
        return value
    if kind == "iban":
        return _iban_stand_in(value)
    return BIRTH_DATE_STAND_IN if _as_date(value) else _mask(value)


def find_personal_data(text: str, known: Iterable[PersonalValue]) -> list[PersonalKind]:
    """One entry for each known value in the text, and for each other valid IBAN."""
    compact, folded = _compact(text), _fold(text)
    found: dict[str, PersonalKind] = {}
    for kind, value in known:
        if not value.strip():
            continue
        if kind == "iban":
            if _compact(value) in compact:
                found[_compact(value)] = kind
        elif any(_fold(form) in folded for form in _spellings(kind, value)):
            found[value] = kind
    found |= {iban: "iban" for iban in _valid_ibans(text) if set(iban[4:]) - {"9", "X"}}
    return list(found.values())


def _spellings(kind: PersonalKind, value: str) -> list[str]:
    day = _as_date(value) if kind == "birth_date" else None
    if day is None:
        return [value]
    formats = ["%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y"]
    return [day.strftime(form) for form in formats] + [f"({day.year}, {day.month}, {day.day})"]


def _valid_ibans(text: str) -> Iterable[str]:
    for match in _IBAN_IN_TEXT.finditer(text):
        # Capitals after the number belong to the match as well, so try every possible end.
        words = match[0].split(" ")
        for count in range(1, len(words) + 1):
            candidate = "".join(words[:count])
            if _IBAN.fullmatch(candidate) and candidate[2:4] == _check_digits(candidate):
                yield candidate


def _iban_stand_in(value: str) -> str:
    compact = _compact(value)
    if not _IBAN.fullmatch(compact):
        return _mask(value)
    masked = compact[:4] + _mask(compact[4:])
    check = _check_digits(masked)
    if compact[2:4] != _check_digits(compact):
        check = f"{(int(check) - 1) % 97 + 2:02d}"  # The next one, so certainly wrong
    characters = iter(masked[:2] + check + masked[4:])
    return "".join(character if character.isspace() else next(characters) for character in value)


def _check_digits(iban: str) -> str:
    """ISO 7064 mod 97-10, with letters counted as 10 to 35."""
    digits = "".join(str(int(character, 36)) for character in f"{iban[4:]}{iban[:2]}00")
    return f"{98 - int(digits) % 97:02d}"


def _mask(text: str) -> str:
    return re.sub(r"[^\W\d_]", "X", re.sub(r"\d", "9", text))


def _as_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _compact(text: str) -> str:
    return "".join(text.split()).upper()


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())
