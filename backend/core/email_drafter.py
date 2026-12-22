"""Drafts the follow-up email to the client. A person reviews and sends it."""

import json
from collections.abc import Sequence

from pydantic import BaseModel

from backend.core.domain import DomainPack
from backend.core.llm.client import StructuredLLM
from backend.core.rule_engine import effective_status
from backend.core.schemas import RuleResult


class EmailDraft(BaseModel):
    subject: str
    body: str


def draft_email(
    results: Sequence[RuleResult], pack: DomainPack, llm: StructuredLLM | None
) -> EmailDraft | None:
    """Ask for every failed item, or return None if nothing failed."""
    requests = [_request(result, pack) for result in results if effective_status(result) == "FAIL"]
    if not requests:
        return None
    if llm is not None:
        return llm.generate(
            system=pack.email_prompt,
            prompt=json.dumps(requests, ensure_ascii=False),
            response_model=EmailDraft,
        )
    items = "\n".join(f"- {request}" for request in requests)
    return EmailDraft(
        subject="Your application: information we still need",
        body=(
            "Hello,\n\n"
            "Thank you for your documents. To continue, we need the following from you:\n\n"
            f"{items}\n\n"
            "Please reply to this email with the updated documents.\n\n"
            "Kind regards"
        ),
    )


def _request(result: RuleResult, pack: DomainPack) -> str:
    request = pack.client_requests[result.rule_id]
    # After an override the machine's message no longer explains the failure, and the
    # reviewer's reason is internal, so the client gets neither.
    if result.human_override:
        return request
    return f"{request} ({result.message.rstrip('.').replace('_', ' ')})"
