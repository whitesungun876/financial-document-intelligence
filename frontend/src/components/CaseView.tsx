import { useEffect, useState } from "react";
import { getCase } from "../api";
import { DOCUMENT_TYPES } from "../domains/kyb";
import { documentToShow, effectiveStatus, sortForReview } from "../review";
import type { CaseState, EvidenceSpan, RuleResult } from "../types";
import { messageOf } from "../useAction";
import { AuditDrawer } from "./AuditDrawer";
import { DocumentPane } from "./DocumentPane";
import { RulePane } from "./RulePane";
import { Button, Problem } from "./ui";

export function CaseView({ caseId }: { caseId: string }) {
  const [state, setState] = useState<CaseState | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    getCase(caseId).then(
      (loaded) => current && setState(loaded),
      (problem: unknown) => current && setError(messageOf(problem)),
    );
    return () => {
      current = false;
    };
  }, [caseId]);

  if (error) {
    return (
      <main className="mx-auto grid max-w-xl gap-4 p-8">
        <Problem>{error}</Problem>
        <a href="#/" className="text-pen underline">
          All cases
        </a>
      </main>
    );
  }
  return state ? (
    <Review state={state} onChange={setState} />
  ) : (
    <p className="p-8 text-muted">Opening case…</p>
  );
}

interface Focus {
  ruleId: string | null;
  spanIndex: number;
  request: number;
}

/** Start where attention is needed. */
function firstFocus(state: CaseState): Focus {
  const rules = sortForReview(state.rule_results);
  const open = rules.find((rule) => effectiveStatus(rule) !== "PASS") ?? rules[0];
  return { ruleId: open?.rule_id ?? null, spanIndex: 0, request: 0 };
}

function firstDocType(state: CaseState, rule: RuleResult | null): string {
  return (
    (rule && documentToShow(rule)) ?? state.documents[0]?.doc_type ?? DOCUMENT_TYPES[0]?.id ?? ""
  );
}

const findRule = (state: CaseState, ruleId: string | null) =>
  state.rule_results.find((rule) => rule.rule_id === ruleId) ?? null;

interface ReviewProps {
  state: CaseState;
  onChange: (state: CaseState) => void;
}

function Review({ state, onChange }: ReviewProps) {
  const [focus, setFocus] = useState(() => firstFocus(state));
  const selected = findRule(state, focus.ruleId);
  const [docType, setDocType] = useState(() => firstDocType(state, selected));
  const [showsAudit, setShowsAudit] = useState(false);
  const spans = selected?.evidences ?? [];
  const span = spans[focus.spanIndex];

  function select(ruleId: string, wanted?: EvidenceSpan) {
    const rule = findRule(state, ruleId);
    if (!rule) return;
    const spanIndex = wanted ? rule.evidences.indexOf(wanted) : 0;
    setFocus({ ruleId, spanIndex, request: focus.request + 1 });
    setDocType(documentToShow(rule, wanted) ?? docType);
  }

  function update(next: CaseState) {
    onChange(next);
    if (next.run !== state.run && next.run !== null) {
      const start = firstFocus(next);
      setFocus({ ...start, request: focus.request + 1 });
      setDocType(firstDocType(next, findRule(next, start.ruleId)));
    }
  }

  return (
    <div className="grid lg:h-dvh lg:grid-rows-[auto_minmax(0,1fr)]">
      <header className="flex items-center gap-6 bg-blotter-deep px-6 py-3 text-white">
        <h1 className="min-w-0 truncate text-lg font-bold">{caseTitle(state)}</h1>
        <nav className="on-blotter ml-auto flex shrink-0 items-center gap-5">
          <a href="#/" className="text-blotter-text underline underline-offset-4 hover:text-white">
            All cases
          </a>
          <Button onClick={() => setShowsAudit(true)}>Audit trail</Button>
        </nav>
      </header>
      <main className="grid min-h-0 lg:grid-cols-[minmax(0,55fr)_minmax(0,45fr)]">
        <DocumentPane
          state={state}
          docType={docType}
          onDocType={setDocType}
          onChange={update}
          spans={spans}
          target={span ? { span, request: focus.request } : null}
        />
        <RulePane state={state} selected={selected} onSelect={select} onChange={update} />
      </main>
      {showsAudit && <AuditDrawer state={state} onClose={() => setShowsAudit(false)} />}
    </div>
  );
}

function caseTitle(state: CaseState): string {
  for (const name of ["company_name", "account_holder_name"]) {
    for (const document of state.documents) {
      const value = document.fields.find((field) => field.field_name === name)?.value;
      if (value) return String(value);
    }
  }
  return "Unnamed case";
}
