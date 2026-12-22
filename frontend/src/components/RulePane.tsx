import { type ReactNode, useState } from "react";
import { runCase } from "../api";
import {
  countByStatus,
  documentName,
  documentTab,
  effectiveStatus,
  evidenceByDocument,
  plainMessage,
  sortForReview,
} from "../review";
import type { CaseState, EvidenceSpan, RuleResult } from "../types";
import { useAction } from "../useAction";
import { EmailButton } from "./EmailButton";
import { OverrideDialog } from "./OverrideDialog";
import { Button, decisionLabel, decisionLook, Dialog, Problem, statusLabel, StatusTag } from "./ui";

interface RulePaneProps {
  state: CaseState;
  selected: RuleResult | null;
  onSelect: (ruleId: string, span?: EvidenceSpan) => void;
  onChange: (state: CaseState) => void;
}

export function RulePane({ state, selected, onSelect, onChange }: RulePaneProps) {
  const [overriding, setOverriding] = useState(false);
  const counts = countByStatus(state.rule_results);

  return (
    <section aria-label="Result" className="flex min-h-0 flex-col">
      <div className="border-b border-line bg-white px-6 py-4">
        <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
          <div role="status">
            <p className={`text-3xl font-extrabold ${decisionLook(state.decision)}`}>
              {decisionLabel(state.decision)}
            </p>
            {state.decision && (
              <p className="text-muted">
                {counts.FAIL} failed, {counts.REVIEW_NEEDED} to review, {counts.PASS} passed
              </p>
            )}
          </div>
          <RunControl key={state.run} state={state} onChange={onChange} />
        </div>
      </div>

      <div className="min-h-0 flex-1 lg:overflow-y-auto">
        {state.decision ? (
          <ul>
            {sortForReview(state.rule_results).map((result) => (
              <RuleRow
                key={result.rule_id}
                result={result}
                selected={result.rule_id === selected?.rule_id}
                onSelect={onSelect}
                onOverride={() => setOverriding(true)}
              />
            ))}
          </ul>
        ) : (
          <p className="max-w-prose p-6 text-muted">
            {state.documents.length === 0
              ? "Add the documents of this case, then run the check."
              : "Run the check to read the documents and compare them. Missing documents are reported as failed."}
          </p>
        )}
      </div>

      {state.decision && (
        <EmailButton caseId={state.case_id} canAsk={counts.FAIL > 0} onChange={onChange} />
      )}
      {overriding && selected && (
        <OverrideDialog
          state={state}
          result={selected}
          onClose={() => setOverriding(false)}
          onChange={onChange}
        />
      )}
    </section>
  );
}

// --- Running the check ---------------------------------------------------------------

const today = () => new Date().toLocaleDateString("sv-SE"); // YYYY-MM-DD in local time

function RunControl({ state, onChange }: Pick<RulePaneProps, "state" | "onChange">) {
  const [date, setDate] = useState(state.reference_date ?? today());
  const [confirming, setConfirming] = useState(false);
  const run = useAction(async () => {
    setConfirming(false);
    onChange(await runCase(state.case_id, date));
  });
  const overrides = state.rule_results.filter((result) => result.human_override).length;
  const label = state.decision ? "Run again" : "Run check";

  return (
    <div className="grid justify-items-end gap-2">
      <div className="flex items-end gap-2">
        <label className="grid text-sm text-muted">
          Check as of
          <input
            type="date"
            required
            value={date}
            onChange={(event) => setDate(event.target.value)}
            className="rounded border border-line bg-white px-2 py-1 text-base text-ink"
          />
        </label>
        <Button
          look={state.decision ? "plain" : "primary"}
          disabled={run.busy || !date || state.documents.length === 0}
          onClick={() => (overrides > 0 ? setConfirming(true) : run.run())}
        >
          {run.busy ? "Checking…" : label}
        </Button>
      </div>
      {run.error && <Problem>{run.error}</Problem>}
      {confirming && (
        <Dialog title="Run again without the overrides?" onClose={() => setConfirming(false)}>
          <p className="mb-4">
            {overrides === 1 ? "One result was" : `${overrides} results were`} overridden. A new run
            starts from the documents alone. The audit trail keeps the earlier decisions.
          </p>
          <Button look="primary" onClick={run.run}>
            Run again
          </Button>
        </Dialog>
      )}
    </div>
  );
}

// --- One rule ------------------------------------------------------------------------

interface RuleRowProps {
  result: RuleResult;
  selected: boolean;
  onSelect: RulePaneProps["onSelect"];
  onOverride: () => void;
}

function RuleRow({ result, selected, onSelect, onOverride }: RuleRowProps) {
  const override = result.human_override;
  return (
    <li className={`border-b border-line ${selected ? "bg-white" : ""}`}>
      <button
        type="button"
        aria-current={selected}
        onClick={() => onSelect(result.rule_id)}
        className={`flex w-full items-baseline gap-3 px-6 py-3 text-left -outline-offset-3 ${
          selected ? "" : "hover:bg-white"
        }`}
      >
        <StatusTag status={effectiveStatus(result)} />
        <span className={selected ? "font-bold" : ""}>{result.rule_name}</span>
        {override && !selected && <span className="ml-auto text-sm text-pen">Overridden</span>}
      </button>

      {selected && (
        <div className="grid gap-4 pr-6 pb-5 pl-26">
          <p className="max-w-prose">{plainMessage(result.message)}</p>
          <Evidence result={result} onSelect={onSelect} />
          {override && (
            <div className="border-l-4 border-pen bg-pen-tint px-3 py-2">
              <p className="font-semibold text-pen">
                {override.reviewer} changed “{statusLabel(result.status)}” to “
                {statusLabel(override.status)}”
              </p>
              <p className="break-words">{override.reason}</p>
            </div>
          )}
          <div className="flex items-center justify-between gap-3">
            <Button look="pen" onClick={onOverride}>
              Override result
            </Button>
            <span className="text-sm text-muted">{SEVERITY[result.severity]}</span>
          </div>
        </div>
      )}
    </li>
  );
}

const SEVERITY = {
  CRITICAL: "Critical rule",
  HIGH: "High severity",
  MEDIUM: "Medium severity",
  LOW: "Low severity",
};

function Evidence({ result, onSelect }: Pick<RuleRowProps, "result" | "onSelect">) {
  const groups = evidenceByDocument(result.evidences);
  if (groups.length === 0) return null;
  return (
    <dl className="grid grid-cols-[auto_1fr] items-start gap-x-4 gap-y-3">
      {groups.map((group) => (
        <EvidenceRow
          key={group.documentId}
          button={
            <Button
              title={documentName(group.docType)}
              onClick={() => onSelect(result.rule_id, group.spans[0])}
            >
              View {documentTab(group.docType)}
            </Button>
          }
        >
          {group.spans.map((span, index) => (
            <button
              key={index}
              type="button"
              title={`Show on page ${span.page}`}
              onClick={() => onSelect(result.rule_id, span)}
              className="rounded-xs bg-marker px-1.5 py-0.5 text-left text-ink hover:underline"
            >
              {span.quote}
            </button>
          ))}
        </EvidenceRow>
      ))}
    </dl>
  );
}

function EvidenceRow({ button, children }: { button: ReactNode; children: ReactNode }) {
  return (
    <>
      <dt>{button}</dt>
      <dd className="flex flex-wrap gap-2 self-center">{children}</dd>
    </>
  );
}
