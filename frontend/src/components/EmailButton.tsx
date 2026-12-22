import { useState } from "react";
import { draftEmail, getCase } from "../api";
import type { CaseState, EmailDraft } from "../types";
import { useAction } from "../useAction";
import { Button, Dialog, Problem } from "./ui";

interface EmailButtonProps {
  caseId: string;
  canAsk: boolean;
  onChange: (state: CaseState) => void;
}

export function EmailButton({ caseId, canAsk, onChange }: EmailButtonProps) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState<EmailDraft | null>(null);
  const write = useAction(async () => {
    setDraft(null);
    setDraft(await draftEmail(caseId));
    onChange(await getCase(caseId)); // The audit trail has a new entry
  });

  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-line bg-white px-6 py-3">
      <Button
        disabled={!canAsk}
        onClick={() => {
          setOpen(true);
          write.run();
        }}
      >
        Generate follow-up email
      </Button>
      {!canAsk && (
        <span className="text-sm text-muted">Nothing has failed, so there is nothing to ask.</span>
      )}
      {open && (
        <Dialog title="Follow-up email" onClose={() => setOpen(false)}>
          {write.error && <Problem>{write.error}</Problem>}
          {!draft && !write.error && <p className="text-muted">Writing the email…</p>}
          {draft && (
            <div className="grid gap-4">
              <CopyText label="Subject" action="Copy subject" text={draft.subject} />
              <CopyText label="Email" action="Copy email" text={draft.body} />
              <p className="text-sm text-muted">Nothing is sent. Read it before you use it.</p>
            </div>
          )}
        </Dialog>
      )}
    </div>
  );
}

interface CopyTextProps {
  label: string;
  action: string;
  text: string;
}

function CopyText({ label, action, text }: CopyTextProps) {
  const [result, setResult] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setResult("Copied");
    } catch {
      setResult("The browser did not allow copying. Select the text instead.");
    }
  }
  return (
    <div>
      <div className="mb-1 flex items-center justify-between gap-3">
        <h3 className="font-semibold">{label}</h3>
        <span role="status" className="ml-auto text-sm text-muted">
          {result}
        </span>
        <Button onClick={() => void copy()}>{action}</Button>
      </div>
      <p className="rounded border border-line p-3 whitespace-pre-wrap">{text}</p>
    </div>
  );
}
