from datetime import date

import pytest
from pydantic import ValidationError

from backend.domains.kyb.schemas import BankStatement, CompanyRegistry, Shareholder, UboDeclaration


@pytest.mark.parametrize("model", [BankStatement, CompanyRegistry, UboDeclaration, Shareholder])
def test_fields_missing_from_a_document_become_explicit_nulls(model):
    values = model().model_dump()
    assert values
    assert all(value in (None, []) for value in values.values())


def test_iso_date_strings_are_parsed():
    assert BankStatement(statement_date="2026-06-01").statement_date == date(2026, 6, 1)


@pytest.mark.parametrize("model", [BankStatement, CompanyRegistry, UboDeclaration, Shareholder])
def test_unknown_fields_are_rejected(model):
    with pytest.raises(ValidationError):
        model(invented_field="x")
