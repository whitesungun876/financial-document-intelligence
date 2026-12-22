// The API's responses, as defined in backend/core/schemas.py and backend/core/case_manager.py.

export type RuleStatus = "PASS" | "FAIL" | "REVIEW_NEEDED";
export type Decision = "APPROVED" | "REJECTED" | "MANUAL_REVIEW";
export type Severity = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
export type ParserTier = "digital_fast" | "layout_ocr" | "vlm_vision";
export type ProvenanceMode = "exact_bbox" | "ocr_snapped_bbox" | "page_only";
export type OverrideCategory =
  | "EXTRACTION_ERROR"
  | "FALSE_POSITIVE_RULE"
  | "POLICY_EXCEPTION"
  | "DOCUMENT_QUALITY";
export type FieldValue = string | number | null;
export type BBox = [number, number, number, number];

export interface EvidenceSpan {
  document_id: string;
  doc_type: string;
  page: number; // 1-indexed
  bbox: BBox; // [x0, y0, x1, y1] from 0 to 1, origin top left
  quote: string;
  provenance_mode: ProvenanceMode;
}

export interface ExtractedField {
  field_name: string;
  value: FieldValue;
  confidence: number;
  evidence: EvidenceSpan | null;
}

export interface DocumentState {
  document_id: string;
  doc_type: string;
  filename: string;
  uploaded_at: string;
  fields: ExtractedField[];
  parser_tier_used: Record<string, ParserTier>;
  routing_reasons: Record<string, string[]>;
  unreadable_pages: number[];
}

export interface RuleOverride {
  status: RuleStatus;
  category: OverrideCategory;
  reason: string;
  reviewer: string;
  corrected_fields: Record<string, FieldValue>;
  promote_to_eval: boolean;
}

export interface RuleResult {
  rule_id: string;
  rule_name: string;
  status: RuleStatus;
  severity: Severity;
  message: string;
  evidences: EvidenceSpan[];
  human_override: (RuleOverride & { timestamp: string }) | null;
}

export interface AuditEvent {
  timestamp: string;
  actor: string;
  action: string;
  details: Record<string, unknown>;
}

export interface CaseState {
  case_id: string;
  domain: string;
  created_at: string;
  run: number | null;
  reference_date: string | null;
  decision: Decision | null;
  documents: DocumentState[];
  rule_results: RuleResult[];
  audit_log: AuditEvent[];
}

export interface CaseSummary {
  case_id: string;
  domain: string;
  title: string | null;
  decision: Decision | null;
  document_count: number;
  updated_at: string;
}

export interface EmailDraft {
  subject: string;
  body: string;
}

export interface ExportReport {
  exported: string[];
  skipped: { case_id: string; rule_id: string; reason: string }[];
}
