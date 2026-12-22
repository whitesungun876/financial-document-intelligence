"""Assembles the KYB domain pack that the core pipeline runs."""

from backend.core.domain import DomainPack
from backend.core.extractor import DocumentSpec
from backend.core.rule_engine import RuleEngine
from backend.domains.kyb.mock_readers import (
    read_bank_statement,
    read_company_registry,
    read_ubo_declaration,
)
from backend.domains.kyb.prompts import CLIENT_REQUESTS, EMAIL_PROMPT, extraction_prompt
from backend.domains.kyb.schemas import BankStatement, CompanyRegistry, UboDeclaration
from backend.domains.kyb.validators import EVALUATORS, has_iban_format, load_ruleset

KYB_PACK = DomainPack(
    name="kyb",
    document_specs={
        "company_registry": DocumentSpec(
            facts_model=CompanyRegistry,
            prompt=extraction_prompt("company registry extract"),
            classify_keywords=("registry extract", "registration number"),
            mock_reader=read_company_registry,
        ),
        "ubo_declaration": DocumentSpec(
            facts_model=UboDeclaration,
            prompt=extraction_prompt("declaration of beneficial owners (shareholders)"),
            classify_keywords=("beneficial owner", "shareholder"),
            mock_reader=read_ubo_declaration,
        ),
        "bank_statement": DocumentSpec(
            facts_model=BankStatement,
            prompt=extraction_prompt(
                "corporate bank statement. The account holder's address is the billing address, "
                "not the bank's own address"
            ),
            classify_keywords=("iban", "statement date"),
            mock_reader=read_bank_statement,
            format_checks={"iban": has_iban_format},
        ),
    },
    rule_engine=RuleEngine(load_ruleset(), EVALUATORS),
    client_requests=CLIENT_REQUESTS,
    email_prompt=EMAIL_PROMPT,
    title_fields=(
        "company_registry.company_name",
        "ubo_declaration.company_name",
        "bank_statement.account_holder_name",
    ),
    personal_fields={
        "company_registry.directors[*]": "name",
        "ubo_declaration.shareholders[*].full_name": "name",
        "ubo_declaration.shareholders[*].dob": "birth_date",
        "bank_statement.iban": "iban",
    },
)
