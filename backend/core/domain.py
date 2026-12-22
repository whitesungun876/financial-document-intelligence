"""The contract between the domain-agnostic core and a domain pack."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from backend.core.extractor import DocumentSpec, field_template
from backend.core.pii import PersonalKind
from backend.core.rule_engine import RuleEngine


@dataclass(frozen=True)
class DomainPack:
    name: str
    document_specs: Mapping[str, DocumentSpec]  # By doc_type
    rule_engine: RuleEngine
    client_requests: Mapping[str, str]  # By rule_id: what to ask the client if the rule fails
    email_prompt: str
    # Fields about a person, e.g. {"ubo_declaration.shareholders[*].dob": "birth_date"}
    personal_fields: Mapping[str, PersonalKind] = field(default_factory=dict)

    # Where a readable name for a case can be found, best source first, as "doc_type.field_name"
    title_fields: tuple[str, ...] = ()

    def personal_kind(self, doc_type: str, field_name: str) -> PersonalKind | None:
        return self.personal_fields.get(f"{doc_type}.{field_template(field_name)}")

    def resolve_field(self, name: str) -> tuple[str, str]:
        """Split ``iban`` or ``bank_statement.iban`` into document type and field name."""
        doc_type, _, field_name = name.partition(".")
        if doc_type in self.document_specs:
            owners = [doc_type] if self.document_specs[doc_type].has_field(field_name) else []
        else:
            field_name = name
            owners = [key for key, spec in self.document_specs.items() if spec.has_field(name)]
        if not owners:
            raise ValueError(f"Unknown field: {name}")
        if len(owners) > 1:
            options = " or ".join(f"{owner}.{name}" for owner in owners)
            raise ValueError(f"Several documents have this field. Use {options}.")
        return owners[0], field_name
