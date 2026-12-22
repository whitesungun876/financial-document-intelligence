import pytest

from backend.core.pii import PersonalValue, find_personal_data, stand_in
from backend.domains.kyb.validators import has_iban_format, is_valid_iban

VALID = "DK50 0040 0440 1162 43"


@pytest.mark.parametrize("iban", [VALID, "NO9386011117947", "GB82 WEST 1234 5698 7654 32"])
def test_iban_stand_in_keeps_country_length_and_validity_but_no_account_number(iban):
    replaced = stand_in("iban", iban)
    assert is_valid_iban(replaced)
    assert replaced[:2] == iban[:2]
    assert len(replaced) == len(iban)
    assert set(replaced[4:]) <= {"9", "X", " "}


def test_iban_stand_in_keeps_a_wrong_checksum_wrong():
    replaced = stand_in("iban", "DK50 0040 0440 1162 44")
    assert has_iban_format(replaced) and not is_valid_iban(replaced)


def test_stand_in_for_a_malformed_iban_stays_malformed():
    replaced = stand_in("iban", "DK5O-0040/12")
    assert replaced == "XX9X-9999/99"
    assert not has_iban_format(replaced)


def test_birth_date_stand_in_is_a_fixed_date():
    assert stand_in("birth_date", "1980-02-14") == "1900-01-01"
    assert stand_in("birth_date", "14 Feb 1980") == "99 XXX 9999"  # Still not an ISO date


@pytest.mark.parametrize("kind", ["iban", "birth_date"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_values_stay_missing(kind, value):
    assert stand_in(kind, value) == value


@pytest.mark.parametrize("value", [VALID, "DK50 0040 0440 1162 44", "DK5O-0040/12"])
def test_iban_stand_in_does_not_change_again(value):
    once = stand_in("iban", value)
    assert stand_in("iban", once) == once


@pytest.mark.parametrize(
    ("kind", "value", "text"),
    [
        ("iban", VALID, "row DK5000400440116243 stored"),
        ("iban", VALID, "row dk50 0040 0440 1162 43 stored"),
        ("iban", "DK5000400440116244", "wrong checksum: DK50 0040 0440 1162 44"),
        ("birth_date", "1980-02-14", "born 1980-02-14"),
        ("birth_date", "1980-02-14", "born 14.02.1980"),
        ("birth_date", "1980-02-14", "born 14/02/1980"),
        ("birth_date", "1980-02-14", "datetime.date(1980, 2, 14)"),
        ("name", "Anna Testesen", "owner ANNA  TESTESEN is missing"),
    ],
)
def test_known_personal_value_is_found_however_it_is_written(kind, value, text):
    assert find_personal_data(text, [PersonalValue(kind, value)]) == [kind]


def test_unknown_valid_iban_is_found_too():
    assert find_personal_data(f"paid to {VALID} today", []) == ["iban"]


@pytest.mark.parametrize(
    "text",
    [
        "run_completed case=3f2a9d50aa0040044011624300ffee12",
        "2026-06-30 12:00 KYB_008_IBAN_VALIDITY PASS",
        "DK50 0040 0440 1162 44",  # Neither known nor a valid IBAN
        stand_in("iban", VALID),
        "",
    ],
)
def test_harmless_text_is_not_reported(text):
    known = [PersonalValue("birth_date", "1980-02-14"), PersonalValue("name", " ")]
    assert find_personal_data(text, known) == []
