import { type ButtonHTMLAttributes, type ReactNode, useEffect, useId, useRef } from "react";
import type { Decision, RuleStatus } from "../types";

const LOOKS = {
  primary: "bg-blotter text-white hover:bg-blotter-deep",
  plain: "border border-line bg-white text-ink hover:border-muted",
  pen: "border border-pen text-pen bg-white hover:bg-pen-tint",
};

export function Button({
  look = "plain",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { look?: keyof typeof LOOKS }) {
  return (
    <button
      type="button"
      {...props}
      className={`rounded px-3 py-1.5 font-medium disabled:opacity-50 ${LOOKS[look]} ${props.className ?? ""}`}
    />
  );
}

export function Problem({ children }: { children: ReactNode }) {
  return (
    <div role="alert" className="rounded border-l-4 border-fail bg-fail-tint px-3 py-2 text-ink">
      {children}
    </div>
  );
}

const STATUS = {
  FAIL: { label: "Failed", look: "bg-fail text-white" },
  REVIEW_NEEDED: { label: "Review", look: "bg-pen text-white" },
  PASS: { label: "Passed", look: "border border-line bg-white text-muted" },
};

export const statusLabel = (status: RuleStatus) => STATUS[status].label;

export function StatusTag({ status }: { status: RuleStatus }) {
  return (
    <span
      className={`inline-block w-17 shrink-0 rounded-sm py-0.5 text-center text-sm font-semibold ${STATUS[status].look}`}
    >
      {STATUS[status].label}
    </span>
  );
}

const DECISION = {
  APPROVED: { label: "Approved", look: "text-blotter" },
  REJECTED: { label: "Rejected", look: "text-fail" },
  MANUAL_REVIEW: { label: "Manual review", look: "text-pen" },
};

export const decisionLabel = (decision: Decision | null) =>
  decision ? DECISION[decision].label : "Not checked yet";
export const decisionLook = (decision: Decision | null) =>
  decision ? DECISION[decision].look : "text-muted";

interface DialogProps {
  title: string;
  onClose: () => void;
  children: ReactNode;
  side?: boolean; // A drawer on the right instead of a window in the middle
}

/** The browser's own modal dialog: it traps focus, closes on Escape and gives focus back. */
export function Dialog({ title, onClose, children, side = false }: DialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);

  const shape = side
    ? "ml-auto h-dvh max-h-none w-full max-w-md"
    : "m-auto max-h-[90dvh] w-full max-w-xl rounded-lg";
  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      onClose={onClose}
      className={`overflow-y-auto bg-white p-6 text-ink ${shape}`}
    >
      <div className="mb-4 flex items-start justify-between gap-4">
        <h2 id={titleId} className="text-xl font-bold text-balance">
          {title}
        </h2>
        <Button onClick={() => ref.current?.close()}>Close</Button>
      </div>
      {children}
    </dialog>
  );
}
