import type { CaseState, CaseSummary, EmailDraft, ExportReport, RuleOverride } from "./types";

/** The message is written for the person at the screen. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly code?: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError("The server cannot be reached. Check that it is running, then try again.");
  }
  if (!response.ok) throw await problem(response);
  return (await response.json()) as T;
}

async function problem(response: Response): Promise<ApiError> {
  const body = (await response.json().catch(() => null)) as {
    detail?: unknown;
    code?: string;
  } | null;
  if (typeof body?.detail === "string") return new ApiError(body.detail, body.code);
  if (response.status === 422) return new ApiError("The server did not accept this input.");
  return new ApiError(`The server reported an error (${response.status}). Try again.`);
}

function post<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    ...(body !== undefined && { body: JSON.stringify(body) }),
  });
}

export const listCases = () => request<CaseSummary[]>("/api/cases");
export const createCase = () => post<CaseState>("/api/cases");
export const getCase = (caseId: string) => request<CaseState>(`/api/cases/${caseId}`);

export function uploadDocument(caseId: string, file: File, docType: string | null) {
  const body = new FormData();
  body.append("files", file);
  if (docType) body.append("doc_type", docType);
  return request<CaseState>(`/api/cases/${caseId}/documents`, { method: "POST", body });
}

export const runCase = (caseId: string, referenceDate: string) =>
  post<CaseState>(`/api/cases/${caseId}/run`, { reference_date: referenceDate });

export const overrideRule = (caseId: string, ruleId: string, override: RuleOverride) =>
  post<CaseState>(`/api/cases/${caseId}/rules/${ruleId}/override`, override);

export const draftEmail = (caseId: string) =>
  post<EmailDraft>(`/api/cases/${caseId}/draft-email`);

export const exportOverrides = () => post<ExportReport>("/api/evals/export-overrides");

export const documentUrl = (caseId: string, documentId: string) =>
  `/api/cases/${caseId}/documents/${documentId}/file`;
