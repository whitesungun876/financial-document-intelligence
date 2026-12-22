import { type FormEvent, type ReactNode, useState } from "react";
import { overrideRule } from "../api";
import { documentName, fieldLabel, parseCorrection } from "../review";
import type { CaseState, FieldValue, OverrideCategory, RuleResult, RuleStatus } from "../types";
import { useAction } from "../useAction";
import { Button, Dialog, Problem } from "./ui";

const VERDICTS: [RuleStatus, string][] = [
  ["PASS", "Pass"],
  ["FAIL", "Fail"],
  ["REVIEW_NEEDED", "Needs review"],
];

const CATEGORIES: [OverrideCategory, string][] = [
  ["EXTRACTION_ERROR", "A value was read wrongly"],
  ["FALSE_POSITIVE_RULE", "The rule itself is wrong"],
  ["DOCUMENT_QUALITY", "The document is hard to read"],
  ["POLICY_EXCEPTION", "Exception for this client"],
];

const REVIEWER_KEY = "reviewer";
const INPUT = "w-full rounded border border-muted bg-white px-2 py-1.5";

interface Correction {
  field: string; // "doc_type.field_name", or empty until chosen
  text: string;
}

interface OverrideDialogProps {
  state: CaseState;
  result: RuleResult;
  onClose: () => void;
  onChange: (state: CaseState) => void;
}

export function OverrideDialog({ state, result, onClose, onChange }: OverrideDialogProps) {
  const [status, setStatus] = useState<RuleStatus | null>(null);
  const [category, setCategory] = useState<OverrideCategory | "">("");
  const [reason, setReason] = useState("");
  const [reviewer, setReviewer] = useState(() => localStorage.getItem(REVIEWER_KEY) ?? "");
  const [corrections, setCorrections] = useState<Correction[]>([]);
  const [promote, setPromote] = useState(false);
  const values = readValues(state, result);
  const canPromote = category !== "POLICY_EXCEPTION";

  const save = useAction(async () => {
    const missing = [
      !status && "a result",
      !category && "a category",
      !reason.trim() && "a reason",
      !reviewer.trim() && "your name",
    ].filter(Boolean);
    if (!status || !category || missing.length > 0) {
      throw new Error(`Still needed: ${missing.join(", ")}.`);
    }
    const chosen = corrections.filter((correction) => correction.field);
    const next = await overrideRule(state.case_id, result.rule_id, {
      status,
      category,
      reason: reason.trim(),
      reviewer: reviewer.trim(),
      corrected_fields: Object.fromEntries(
        chosen.map(({ field, text }) => [field, parseCorrection(text, values.get(field) ?? null)]),
      ),
      promote_to_eval: promote && canPromote,
    });
    localStorage.setItem(REVIEWER_KEY, reviewer.trim());
    onChange(next);
    onClose();
  });

  function submit(event: FormEvent) {
    event.preventDefault();
    save.run();
  }

  function correct(index: number, change: Correction) {
    setCorrections(corrections.map((item, position) => (position === index ? change : item)));
  }

  return (
    <Dialog title={`Override “${result.rule_name}”`} onClose={onClose}>
      <form noValidate onSubmit={submit} className="grid gap-5">
        <fieldset>
          <legend className="mb-1 font-semibold">Result</legend>
          <div className="flex flex-wrap gap-5">
            {VERDICTS.map(([value, label]) => (
              <label key={value} className="flex items-center gap-2">
                <input
                  type="radio"
                  name="status"
                  className="size-4 accent-pen"
                  checked={status === value}
                  onChange={() => setStatus(value)}
                />
                {label}
              </label>
            ))}
          </div>
        </fieldset>

        <Labelled label="Category">
          <select
            className={INPUT}
            value={category}
            onChange={(event) => setCategory(event.target.value as OverrideCategory | "")}
          >
            <option value="">Choose one</option>
            {CATEGORIES.map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </Labelled>

        <Labelled label="Reason">
          <textarea
            className={INPUT}
            rows={3}
            value={reason}
            onChange={(event) => setReason(event.target.value)}
          />
        </Labelled>

        <fieldset className="grid gap-3">
          <legend className="mb-1 font-semibold">Corrected values (optional)</legend>
          {corrections.map((correction, index) => (
            <CorrectionRow
              key={index}
              correction={correction}
              values={values}
              taken={corrections.map((item) => item.field)}
              onChange={(change) => correct(index, change)}
              onRemove={() => setCorrections(corrections.filter((_, other) => other !== index))}
            />
          ))}
          <div className="flex flex-wrap items-center gap-3">
            <Button
              disabled={corrections.length >= values.size}
              onClick={() => setCorrections([...corrections, { field: "", text: "" }])}
            >
              Add a corrected value
            </Button>
            <span className="text-sm text-muted">
              Saved for the evals. The rules are not run again with them.
            </span>
          </div>
        </fieldset>

        <Labelled label="Your name">
          <input
            className={INPUT}
            autoComplete="name"
            value={reviewer}
            onChange={(event) => setReviewer(event.target.value)}
          />
        </Labelled>

        <div>
          <label className="flex items-center gap-2 font-semibold">
            <input
              type="checkbox"
              className="size-4 accent-pen"
              disabled={!canPromote}
              checked={promote && canPromote}
              onChange={(event) => setPromote(event.target.checked)}
            />
            Promote to eval dataset
          </label>
          <p className="text-sm text-muted">{promotionNote(category, promote, corrections)}</p>
        </div>

        {save.error && <Problem>{save.error}</Problem>}
        <div>
          <Button type="submit" look="primary" disabled={save.busy}>
            {save.busy ? "Saving…" : "Save override"}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

function promotionNote(category: string, promote: boolean, corrections: Correction[]): string {
  if (category === "POLICY_EXCEPTION") {
    return "An exception applies to one client only, so it cannot become a test.";
  }
  if (promote && category === "EXTRACTION_ERROR" && !corrections.some((item) => item.field)) {
    return "Add the corrected value too. Without it, the sync skips this override.";
  }
  return "Turns this case into a regression test after the next sync.";
}

/** The values a correction may refer to: those of the cited documents, or of all documents. */
function readValues(state: CaseState, result: RuleResult): Map<string, FieldValue> {
  const cited = new Set(result.evidences.map((span) => span.document_id));
  return new Map(
    state.documents
      .filter((document) => cited.size === 0 || cited.has(document.document_id))
      .flatMap((document) =>
        document.fields.map((field): [string, FieldValue] => [
          `${document.doc_type}.${field.field_name}`,
          field.value,
        ]),
      ),
  );
}

function Labelled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="grid gap-1">
      <span className="font-semibold">{label}</span>
      {children}
    </label>
  );
}

interface CorrectionRowProps {
  correction: Correction;
  values: Map<string, FieldValue>;
  taken: string[];
  onChange: (correction: Correction) => void;
  onRemove: () => void;
}

function CorrectionRow({ correction, values, taken, onChange, onRemove }: CorrectionRowProps) {
  const options = [...values.keys()].filter(
    (name) => name === correction.field || !taken.includes(name),
  );
  return (
    <div className="grid gap-2 border-l-4 border-pen pl-3">
      <Labelled label="Field">
        <select
          className={INPUT}
          value={correction.field}
          onChange={(event) => {
            const field = event.target.value;
            onChange({ field, text: String(values.get(field) ?? "") });
          }}
        >
          <option value="">Choose one</option>
          {options.map((name) => (
            <option key={name} value={name}>
              {optionLabel(name)}
            </option>
          ))}
        </select>
      </Labelled>
      {correction.field && (
        <Labelled label="Correct value">
          <input
            className={INPUT}
            placeholder="Leave empty if the document does not state it"
            value={correction.text}
            onChange={(event) => onChange({ ...correction, text: event.target.value })}
          />
        </Labelled>
      )}
      <div>
        <Button onClick={onRemove}>Remove</Button>
      </div>
    </div>
  );
}

function optionLabel(name: string): string {
  const dot = name.indexOf(".");
  return `${documentName(name.slice(0, dot))}: ${fieldLabel(name.slice(dot + 1))}`;
}
