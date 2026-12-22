"""Runs a domain pack's declarative ruleset and derives the case decision."""

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from typing import Literal

from backend.core.schemas import Case, RuleDefinition, RuleResult, RuleStatus

Evaluator = Callable[[Case, RuleDefinition, date], RuleResult]
Decision = Literal["APPROVED", "REJECTED", "MANUAL_REVIEW"]


class RuleEngine:
    """Checks the ruleset up front, so a misconfigured rule cannot be skipped silently."""

    def __init__(self, rules: Sequence[RuleDefinition], evaluators: Mapping[str, Evaluator]):
        if not rules:
            raise ValueError("The ruleset is empty.")
        rule_ids = [rule.rule_id for rule in rules]
        duplicates = sorted({rule_id for rule_id in rule_ids if rule_ids.count(rule_id) > 1})
        if duplicates:
            raise ValueError(f"Duplicate rule ids: {', '.join(duplicates)}")
        unknown = sorted({rule.evaluator for rule in rules} - set(evaluators))
        if unknown:
            raise ValueError(f"Unknown evaluators: {', '.join(unknown)}")
        self.rules = tuple(rules)
        self._evaluators = evaluators

    def run(self, case: Case, reference_date: date) -> list[RuleResult]:
        return [
            _confirm_failure(self._evaluators[rule.evaluator](case, rule, reference_date))
            for rule in self.rules
        ]


def _confirm_failure(result: RuleResult) -> RuleResult:
    """Leave it to a person to reject a case over text that only a vision model read.

    One misread digit on a poor scan is enough to fail a rule.
    """
    unverified = any(evidence.provenance_mode == "page_only" for evidence in result.evidences)
    if result.status != "FAIL" or not unverified:
        return result
    message = f"{result.message} Only a vision model read this text, so check it on the page."
    return result.model_copy(update={"status": "REVIEW_NEEDED", "message": message})


def effective_status(result: RuleResult) -> RuleStatus:
    """The human's status if there is an override, otherwise the machine's."""
    if result.human_override:
        return result.human_override["status"]
    return result.status


def decide(results: Sequence[RuleResult]) -> Decision:
    if not results:
        raise ValueError("Cannot decide a case without rule results.")
    statuses = {effective_status(result) for result in results}
    if "FAIL" in statuses:
        return "REJECTED"
    if "REVIEW_NEEDED" in statuses:
        return "MANUAL_REVIEW"
    return "APPROVED"
