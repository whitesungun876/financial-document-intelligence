// What the interface derives from a case. Verdicts themselves always come from the server.
import { DOCUMENT_TYPES, FIELD_NAMES } from "./domains/kyb";
import type { EvidenceSpan, FieldValue, RuleResult, RuleStatus } from "./types";

const REVIEW_ORDER: RuleStatus[] = ["FAIL", "REVIEW_NEEDED", "PASS"];

export function effectiveStatus(result: RuleResult): RuleStatus {
  return result.human_override?.status ?? result.status;
}

export function countByStatus(results: RuleResult[]): Record<RuleStatus, number> {
  const counts = { FAIL: 0, REVIEW_NEEDED: 0, PASS: 0 };
  for (const result of results) counts[effectiveStatus(result)] += 1;
  return counts;
}

/** By the machine's verdict, so that a rule does not jump away while someone overrides it. */
export function sortForReview(results: RuleResult[]): RuleResult[] {
  const rank = (result: RuleResult) => REVIEW_ORDER.indexOf(result.status);
  return results.toSorted((a, b) => rank(a) - rank(b));
}

export interface EvidenceGroup {
  documentId: string;
  docType: string;
  spans: EvidenceSpan[];
}

export function evidenceByDocument(spans: EvidenceSpan[]): EvidenceGroup[] {
  const groups = new Map<string, EvidenceGroup>();
  for (const span of spans) {
    const group = groups.get(span.document_id);
    if (group) group.spans.push(span);
    else
      groups.set(span.document_id, {
        documentId: span.document_id,
        docType: span.doc_type,
        spans: [span],
      });
  }
  return [...groups.values()];
}

/** Where to look for a rule. Without evidence, the message says which document is missing. */
export function documentToShow(result: RuleResult, span = result.evidences[0]): string | null {
  if (span) return span.doc_type;
  return DOCUMENT_TYPES.find((type) => result.message.includes(type.id))?.id ?? null;
}

/** A page_only box covers the whole page, so drawing it would claim a position nobody knows. */
export function marksOnPage(
  spans: EvidenceSpan[],
  documentId: string,
  page: number,
): EvidenceSpan[] {
  return spans.filter(
    (span) =>
      span.document_id === documentId && span.page === page && span.provenance_mode !== "page_only",
  );
}

// --- Wording -------------------------------------------------------------------------

export function documentName(docType: string): string {
  return DOCUMENT_TYPES.find((type) => type.id === docType)?.name ?? spaced(docType);
}

export function documentTab(docType: string): string {
  return DOCUMENT_TYPES.find((type) => type.id === docType)?.tab ?? spaced(docType);
}

export function fieldLabel(name: string): string {
  const [, list, index, , key] = /^(\w+)\[(\d+)\](\.(\w+))?$/.exec(name) ?? [];
  if (!list || !index) return capitalized(fieldName(name));
  const item = `${capitalized(spaced(list).replace(/s$/, ""))} ${Number(index) + 1}`;
  return key ? `${item}, ${fieldName(key)}` : item;
}

/** Rule messages name documents and fields by their internal ids. */
export function plainMessage(message: string): string {
  const ids = DOCUMENT_TYPES.map((type) => type.id).join("|");
  const pattern = new RegExp(`\\b(${ids})\\b(?:\\.(\\w+(?:\\[\\d+\\])?(?:\\.\\w+)?))?`, "g");
  return capitalized(
    message.replace(pattern, (_, docType: string, field?: string) => {
      const name = uncapitalized(documentName(docType));
      return field ? `${name} (${uncapitalized(fieldLabel(field))})` : name;
    }),
  );
}

const spaced = (name: string) => name.replaceAll("_", " ");
const fieldName = (name: string) => FIELD_NAMES[name] ?? spaced(name);
const capitalized = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const uncapitalized = (text: string) =>
  /^[A-Z]{2}/.test(text) ? text : text.charAt(0).toLowerCase() + text.slice(1);

// --- Corrections ---------------------------------------------------------------------

/** An empty correction means that the document does not state the value. */
export function parseCorrection(text: string, current: FieldValue): FieldValue {
  const trimmed = text.trim();
  if (!trimmed) return null;
  if (typeof current !== "number") return trimmed;
  const number = Number(trimmed.replace(",", "."));
  if (!Number.isFinite(number)) throw new Error("Enter a number, for example 25.5.");
  return number;
}
