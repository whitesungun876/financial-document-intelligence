// All wording that belongs to KYB. The rest of the interface works for any domain.

export interface DocumentType {
  id: string;
  tab: string; // Short name for tabs and buttons
  name: string;
}

export const DOCUMENT_TYPES: DocumentType[] = [
  { id: "company_registry", tab: "Registry", name: "Registry extract" },
  { id: "ubo_declaration", tab: "UBO", name: "UBO declaration" },
  { id: "bank_statement", tab: "Bank", name: "Bank statement" },
];

// Field names that do not read well with their underscores simply taken out
export const FIELD_NAMES: Record<string, string> = {
  dob: "date of birth",
  iban: "IBAN",
  ownership_pct: "ownership %",
};
