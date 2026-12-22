import { describe, expect, it } from "vitest";
import {
  countByStatus,
  effectiveStatus,
  evidenceByDocument,
  fieldLabel,
  marksOnPage,
  parseCorrection,
  plainMessage,
  sortForReview,
} from "./review";
import { addressConflict, missingDocument, overridden, rule, visionScan } from "./test/fixtures";

describe("rule status", () => {
  it("follows the reviewer once a rule is overridden", () => {
    const state = overridden(addressConflict, "KYB_003", "PASS");
    expect(effectiveStatus(rule(addressConflict, "KYB_003"))).toBe("REVIEW_NEEDED");
    expect(effectiveStatus(rule(state, "KYB_003"))).toBe("PASS");
    expect(countByStatus(addressConflict.rule_results)).toEqual({
      FAIL: 0,
      REVIEW_NEEDED: 1,
      PASS: 8,
    });
    expect(countByStatus(state.rule_results).PASS).toBe(9);
  });

  it("puts failures first, then reviews, and keeps the rule order inside each group", () => {
    const ids = sortForReview(missingDocument.rule_results).map((r) => r.rule_id.slice(0, 7));
    expect(ids.slice(0, 5)).toEqual(["KYB_001", "KYB_002", "KYB_003", "KYB_006", "KYB_008"]);
    expect(missingDocument.rule_results.map((r) => r.rule_id)).toEqual(
      [...missingDocument.rule_results.map((r) => r.rule_id)].sort(),
    );
  });
});

it("keeps a rule in its place when it is overridden", () => {
  const order = (state: typeof addressConflict) =>
    sortForReview(state.rule_results).map((result) => result.rule_id);
  expect(order(overridden(addressConflict, "KYB_003", "PASS"))).toEqual(order(addressConflict));
});

describe("evidence", () => {
  it("is grouped by document in the order the rule cites them", () => {
    const groups = evidenceByDocument(rule(addressConflict, "KYB_003").evidences);
    expect(groups.map((g) => [g.docType, g.spans.map((s) => s.quote)])).toEqual([
      ["company_registry", ["Havnevej 16, 2100 København Ø"]],
      ["bank_statement", ["Havnevej 18, 2100 København Ø"]],
    ]);
  });

  it("is only marked on its own document and page", () => {
    const spans = rule(addressConflict, "KYB_003").evidences;
    const [registry] = spans;
    if (!registry) throw new Error("no evidence");
    expect(marksOnPage(spans, registry.document_id, registry.page)).toEqual([registry]);
    expect(marksOnPage(spans, registry.document_id, registry.page + 1)).toEqual([]);
  });

  it("without a known position is never drawn as a box", () => {
    const spans = rule(visionScan, "KYB_004").evidences;
    const [first] = spans;
    if (!first) throw new Error("no evidence");
    expect(first.provenance_mode).toBe("page_only");
    expect(marksOnPage(spans, first.document_id, first.page)).toEqual([]);
  });
});

describe("wording", () => {
  it.each([
    ["company_name", "Company name"],
    ["iban", "IBAN"],
    ["shareholders[1].ownership_pct", "Shareholder 2, ownership %"],
    ["shareholders[0].dob", "Shareholder 1, date of birth"],
    ["directors[0]", "Director 1"],
  ])("names the field %s", (name, label) => {
    expect(fieldLabel(name)).toBe(label);
  });

  it.each([
    ["bank_statement is 20 days old (limit 90).", "Bank statement is 20 days old (limit 90)."],
    ["Missing required documents: bank_statement.", "Missing required documents: bank statement."],
    [
      "Not found: ubo_declaration.shareholders[1].dob, bank_statement.iban.",
      "Not found: UBO declaration (shareholder 2, date of birth), bank statement (IBAN).",
    ],
    ["Company names match.", "Company names match."],
  ])("turns internal names in %j into words", (message, plain) => {
    expect(plainMessage(message)).toBe(plain);
  });
});

describe("corrected values", () => {
  it.each([
    ["40", 10, 40],
    ["33,34", 33.3, 33.34],
    ["Havnevej 18", "Havnevej 16", "Havnevej 18"],
    ["  1980-02-14 ", null, "1980-02-14"],
    ["99000017", "99000071", "99000017"],
    ["", "Danish", null],
  ])("reads %j next to %j as %j", (text, current, value) => {
    expect(parseCorrection(text, current)).toBe(value);
  });

  it("rejects text where the document had a number", () => {
    expect(() => parseCorrection("forty", 10)).toThrow("number");
  });
});
