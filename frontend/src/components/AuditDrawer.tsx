import { useState } from "react";
import { exportOverrides } from "../api";
import { documentName } from "../review";
import type { AuditEvent, CaseState, Decision, ExportReport, RuleStatus } from "../types";
import { useAction } from "../useAction";
import { Button, decisionLabel, Dialog, Problem, statusLabel } from "./ui";

interface AuditDrawerProps {
  state: CaseState;
  onClose: () => void;
}

export function AuditDrawer({ state, onClose }: AuditDrawerProps) {
  const [report, setReport] = useState<ExportReport | null>(null);
  const sync = useAction(async () => setReport(await exportOverrides()));
  const ruleNames = new Map(state.rule_results.map((rule) => [rule.rule_id, rule.rule_name]));

  return (
    <Dialog side title="Audit trail" onClose={onClose}>
      <div className="mb-6 grid gap-3 border-b border-line pb-6">
        <p className="text-muted">
          Exports the promoted overrides of all cases as regression tests, with personal data
          replaced.
        </p>
        <div>
          <Button disabled={sync.busy} onClick={sync.run}>
            {sync.busy ? "Syncing…" : "Sync overrides to eval suite"}
          </Button>
        </div>
        {sync.error && <Problem>{sync.error}</Problem>}
        {report && <SyncResult report={report} ruleNames={ruleNames} />}
      </div>

      <ol className="grid gap-5">
        {state.audit_log.toReversed().map((event, index) => {
          const { title, notes } = describe(event, ruleNames);
          return (
            <li key={state.audit_log.length - index}>
              <p className="font-semibold">{title}</p>
              {notes.map((note) => (
                <p key={note} className="break-words">
                  {note}
                </p>
              ))}
              <p className="text-sm text-muted">
                <time dateTime={event.timestamp}>{new Date(event.timestamp).toLocaleString()}</time>
                {event.actor !== "system" && ` by ${event.actor}`}
              </p>
            </li>
          );
        })}
      </ol>
    </Dialog>
  );
}

interface SyncResultProps {
  report: ExportReport;
  ruleNames: Map<string, string>;
}

function SyncResult({ report, ruleNames }: SyncResultProps) {
  const { exported, skipped } = report;
  return (
    <div role="status">
      <p className="font-semibold">
        {exported.length === 0 && skipped.length === 0
          ? "No promoted overrides yet."
          : `${counted(exported.length)} exported, ${skipped.length} skipped.`}
      </p>
      {skipped.map((item) => (
        <p key={`${item.case_id}-${item.rule_id}`}>
          {ruleNames.get(item.rule_id) ?? item.rule_id}: {item.reason}
        </p>
      ))}
    </div>
  );
}

const counted = (count: number) => `${count} ${count === 1 ? "override" : "overrides"}`;

function describe(event: AuditEvent, ruleNames: Map<string, string>) {
  const details = event.details;
  const text = (key: string) => {
    const value = details[key];
    return typeof value === "string" ? value : "";
  };
  const decision = () => `Decision: ${decisionLabel(text("decision") as Decision)}`;
  switch (event.action) {
    case "case_created":
      return { title: "Case created", notes: [] };
    case "document_uploaded": {
      const verb = details.supersedes ? "replaced" : "added";
      return {
        title: `${documentName(text("doc_type"))} ${verb}`,
        notes: details.doc_type_source === "classified" ? ["Type recognised automatically"] : [],
      };
    }
    case "run_completed":
      return {
        title: "Check completed",
        notes: [decision(), `As of ${text("reference_date")}, read by ${text("extractor")}`],
      };
    case "run_failed":
      return { title: "Check failed", notes: [] };
    case "rule_overridden": {
      const [from, to] = [text("from") as RuleStatus, text("to") as RuleStatus];
      return {
        title: `${ruleNames.get(text("rule_id")) ?? text("rule_id")} overridden`,
        notes: [
          `From “${statusLabel(from)}” to “${statusLabel(to)}”`,
          text("reason"),
          decision(),
          ...(details.promote_to_eval ? ["Promoted to the eval dataset"] : []),
        ],
      };
    }
    case "email_drafted":
      return { title: "Follow-up email drafted", notes: [] };
    default:
      return { title: event.action.replaceAll("_", " "), notes: [] };
  }
}
