import { type DragEvent, type KeyboardEvent, type ReactNode, useState } from "react";
import { ApiError, documentUrl, uploadDocument } from "../api";
import { DOCUMENT_TYPES } from "../domains/kyb";
import { documentName } from "../review";
import type { CaseState, DocumentState, EvidenceSpan, ParserTier } from "../types";
import { messageOf } from "../useAction";
import { PdfViewer, type Target } from "./PdfViewer";
import { Button, Problem } from "./ui";

const TIER_NAMES: Record<ParserTier, string> = {
  digital_fast: "Fast",
  layout_ocr: "OCR",
  vlm_vision: "Vision",
};

interface DocumentPaneProps {
  state: CaseState;
  docType: string;
  onDocType: (docType: string) => void;
  onChange: (state: CaseState) => void;
  spans: EvidenceSpan[];
  target: Target | null;
}

export function DocumentPane(props: DocumentPaneProps) {
  const { state, docType, onDocType, onChange, spans, target } = props;
  const uploads = useUploads(state.case_id, onChange);
  const document = state.documents.find((item) => item.doc_type === docType);
  const name = documentName(docType);

  return (
    <section
      aria-label="Documents"
      className="on-blotter flex min-h-0 flex-col bg-blotter text-white max-lg:h-[85dvh]"
    >
      <div className="flex items-end justify-between gap-4 bg-blotter-deep pt-3 pr-6">
        <Tabs state={state} docType={docType} onDocType={onDocType} />
        {document && (
          <FilePicker onFiles={(files) => void uploads.send(files, docType)}>
            <span className="block py-2 text-blotter-text underline underline-offset-4 hover:text-white">
              {uploads.busy ? "Uploading…" : `Replace ${lower(name)}`}
            </span>
          </FilePicker>
        )}
      </div>

      {uploads.failures.length > 0 && (
        <div className="grid gap-2 px-6 pt-4">
          {uploads.failures.map((failure) => (
            <UploadFailure key={failure.id} failure={failure} uploads={uploads} />
          ))}
        </div>
      )}

      <div role="tabpanel" aria-label={name} className="flex min-h-0 flex-1 flex-col">
        {document ? (
          <PdfViewer
            key={document.document_id}
            url={documentUrl(state.case_id, document.document_id)}
            documentId={document.document_id}
            spans={spans}
            target={target}
            pageHeader={(page) => <PageOrigin document={document} page={page} />}
          />
        ) : (
          <EmptySlot
            busy={uploads.busy}
            isFirst={state.documents.length === 0}
            name={name}
            onFiles={(files) =>
              void uploads.send(files, state.documents.length === 0 ? null : docType)
            }
          />
        )}
      </div>
    </section>
  );
}

const lower = (name: string) => (/^[A-Z]{2}/.test(name) ? name : name.toLowerCase());

// --- Tabs ----------------------------------------------------------------------------

type TabsProps = Pick<DocumentPaneProps, "state" | "docType" | "onDocType">;

function Tabs({ state, docType, onDocType }: TabsProps) {
  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    const current = DOCUMENT_TYPES.findIndex((type) => type.id === docType);
    const next = DOCUMENT_TYPES.at((current + step) % DOCUMENT_TYPES.length);
    if (!next) return;
    onDocType(next.id);
    event.currentTarget.querySelector<HTMLElement>(`[data-type="${next.id}"]`)?.focus();
  }

  return (
    <div role="tablist" aria-label="Documents" className="flex gap-1 pl-6" onKeyDown={onKeyDown}>
      {DOCUMENT_TYPES.map((type) => {
        const selected = type.id === docType;
        const missing = !state.documents.some((document) => document.doc_type === type.id);
        return (
          <button
            key={type.id}
            type="button"
            role="tab"
            data-type={type.id}
            aria-selected={selected}
            tabIndex={selected ? 0 : -1}
            onClick={() => onDocType(type.id)}
            className={`rounded-t-md px-4 py-2 font-medium ${
              selected ? "bg-blotter text-white" : "text-blotter-text hover:text-white"
            }`}
          >
            {type.tab}
            {missing && <span className="font-normal text-marker"> missing</span>}
          </button>
        );
      })}
    </div>
  );
}

// --- How a page was read -------------------------------------------------------------

function PageOrigin({ document, page }: { document: DocumentState; page: number }) {
  if (document.unreadable_pages.includes(page)) {
    return (
      <>
        <Badge look="bg-fail text-white">Unreadable</Badge>
        <span>No engine could read this page.</span>
      </>
    );
  }
  const tier = document.parser_tier_used[page];
  if (!tier) return null; // Not checked yet
  const reasons = document.routing_reasons[page] ?? [];
  return (
    <>
      <Badge look={tier === "digital_fast" ? "border border-blotter-text" : "bg-white text-ink"}>
        {TIER_NAMES[tier]}
      </Badge>
      {reasons.length > 0 && <span>{reasons.join(", ")}</span>}
    </>
  );
}

function Badge({ look, children }: { look: string; children: ReactNode }) {
  return <span className={`rounded-sm px-1.5 font-semibold ${look}`}>{children}</span>;
}

// --- Uploads -------------------------------------------------------------------------

interface Failure {
  id: number;
  file: File;
  message: string;
  needsType: boolean;
}

function useUploads(caseId: string, onChange: (state: CaseState) => void) {
  const [busy, setBusy] = useState(false);
  const [failures, setFailures] = useState<Failure[]>([]);

  /** One request per file, so that one bad file does not hold back the others. */
  async function send(files: File[], docType: string | null) {
    setBusy(true);
    for (const file of files) {
      try {
        onChange(await uploadDocument(caseId, file, docType));
      } catch (error) {
        const failure = {
          id: Date.now() + Math.random(),
          file,
          message: messageOf(error),
          needsType: error instanceof ApiError && error.code === "unclear_doc_type",
        };
        setFailures((current) => [...current, failure]);
      }
    }
    setBusy(false);
  }

  const dismiss = (id: number) =>
    setFailures((current) => current.filter((failure) => failure.id !== id));

  return { busy, failures, send, dismiss };
}

interface UploadFailureProps {
  failure: Failure;
  uploads: ReturnType<typeof useUploads>;
}

function UploadFailure({ failure, uploads }: UploadFailureProps) {
  return (
    <Problem>
      <p>
        <strong className="break-all">{failure.file.name}</strong> was not added. {failure.message}
      </p>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        {failure.needsType && (
          <>
            <span>Add it as</span>
            {DOCUMENT_TYPES.map((type) => (
              <Button
                key={type.id}
                disabled={uploads.busy}
                onClick={() => {
                  uploads.dismiss(failure.id);
                  void uploads.send([failure.file], type.id);
                }}
              >
                {type.tab}
              </Button>
            ))}
          </>
        )}
        <Button onClick={() => uploads.dismiss(failure.id)}>Dismiss</Button>
      </div>
    </Problem>
  );
}

interface FilePickerProps {
  onFiles: (files: File[]) => void;
  multiple?: boolean;
  className?: string;
  children: ReactNode;
}

function FilePicker({ onFiles, multiple = false, className = "", children }: FilePickerProps) {
  return (
    <label
      className={`cursor-pointer rounded has-focus-visible:outline-3 has-focus-visible:outline-marker ${className}`}
    >
      {children}
      <input
        type="file"
        accept="application/pdf"
        multiple={multiple}
        className="sr-only"
        onChange={(event) => {
          const files = [...(event.target.files ?? [])];
          event.target.value = ""; // Lets the same file be chosen again
          if (files.length > 0) onFiles(files);
        }}
      />
    </label>
  );
}

interface EmptySlotProps {
  busy: boolean;
  isFirst: boolean;
  name: string;
  onFiles: (files: File[]) => void;
}

function EmptySlot({ busy, isFirst, name, onFiles }: EmptySlotProps) {
  function onDrop(event: DragEvent) {
    event.preventDefault();
    const files = [...event.dataTransfer.files];
    if (files.length > 0) onFiles(isFirst ? files : files.slice(0, 1));
  }
  const names = DOCUMENT_TYPES.map((type) => lower(type.name));

  return (
    <div
      className="grid flex-1 place-items-center p-6"
      onDragOver={(event) => event.preventDefault()}
      onDrop={onDrop}
    >
      <FilePicker
        multiple={isFirst}
        onFiles={onFiles}
        className="grid aspect-[1/1.414] max-h-full w-full max-w-sm place-content-center gap-3 border-2 border-dashed border-blotter-text p-8 text-center hover:border-white"
      >
        <span className="text-xl font-bold">
          {busy ? "Uploading…" : isFirst ? "Add documents" : `Add the ${lower(name)}`}
        </span>
        <span className="text-blotter-text">
          {isFirst
            ? `Drop the ${names.slice(0, -1).join(", ")} and ${names.at(-1) ?? ""} here, or choose the PDFs.`
            : "Drop the PDF here, or choose it."}
        </span>
      </FilePicker>
    </div>
  );
}
