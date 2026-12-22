// Real API responses for synthetic cases 09, 17 and 11.
import type { CaseState, RuleResult } from "../types";
import address from "./fixtures/address-conflict.json";
import missing from "./fixtures/missing-document.json";
import vision from "./fixtures/vision-scan.json";

export const addressConflict = address as unknown as CaseState;
export const visionScan = vision as unknown as CaseState;
export const missingDocument = missing as unknown as CaseState;

export function rule(state: CaseState, id: string): RuleResult {
  const found = state.rule_results.find((result) => result.rule_id.startsWith(id));
  if (!found) throw new Error(`No rule ${id}`);
  return found;
}

export function overridden(state: CaseState, id: string, status: RuleResult["status"]): CaseState {
  const human_override = {
    status,
    category: "FALSE_POSITIVE_RULE" as const,
    reason: "Checked by phone",
    reviewer: "Ada",
    corrected_fields: {},
    promote_to_eval: false,
    timestamp: "2026-07-01T10:00:00.000+00:00",
  };
  return {
    ...state,
    rule_results: state.rule_results.map((result) =>
      result.rule_id.startsWith(id) ? { ...result, human_override } : result,
    ),
  };
}
