"""Facts expected from each KYB document. Anything not in the document stays None."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class _DocumentFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CompanyRegistry(_DocumentFacts):
    company_name: str | None = None
    registration_number: str | None = None
    registered_address: str | None = None
    incorporation_date: date | None = None
    issue_date: date | None = None
    directors: list[str] = Field(default_factory=list)


class Shareholder(_DocumentFacts):
    full_name: str | None = None
    ownership_pct: float | None = None
    dob: date | None = None
    nationality: str | None = None


class UboDeclaration(_DocumentFacts):
    company_name: str | None = None
    declaration_date: date | None = None
    shareholders: list[Shareholder] = Field(default_factory=list)


class BankStatement(_DocumentFacts):
    account_holder_name: str | None = None
    iban: str | None = None
    billing_address: str | None = None
    statement_date: date | None = None
    currency: str | None = None
