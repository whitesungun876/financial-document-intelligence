import { useEffect, useState } from "react";
import { createCase, listCases } from "../api";
import type { CaseSummary } from "../types";
import { messageOf, useAction } from "../useAction";
import { Button, decisionLabel, decisionLook, Problem } from "./ui";

export function CaseList() {
  const [cases, setCases] = useState<CaseSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const create = useAction(async () => {
    const created = await createCase();
    location.hash = `#/cases/${created.case_id}`;
  });

  useEffect(() => {
    let current = true;
    listCases().then(
      (loaded) => current && setCases(loaded),
      (problem: unknown) => current && setError(messageOf(problem)),
    );
    return () => {
      current = false;
    };
  }, []);

  const problem = error ?? create.error;
  return (
    <main className="mx-auto max-w-3xl px-6 py-12">
      <div className="mb-8 flex items-center justify-between gap-4">
        <h1 className="text-3xl font-extrabold">Onboarding cases</h1>
        <Button look="primary" disabled={create.busy} onClick={create.run}>
          New case
        </Button>
      </div>
      {problem && <Problem>{problem}</Problem>}
      {cases?.length === 0 && (
        <p className="max-w-prose text-muted">
          No cases yet. Create one, then add the registry extract, UBO declaration and bank
          statement of a company.
        </p>
      )}
      {cases && cases.length > 0 && (
        <ul className="border-t border-line">
          {cases.map((item) => (
            <li key={item.case_id} className="border-b border-line">
              <a
                href={`#/cases/${item.case_id}`}
                className="grid grid-cols-[1fr_auto] items-baseline gap-x-6 px-3 py-3 hover:bg-white sm:grid-cols-[1fr_9rem_9rem]"
              >
                <span className="font-semibold">{item.title ?? "Unnamed case"}</span>
                <span className={`font-semibold ${decisionLook(item.decision)}`}>
                  {decisionLabel(item.decision)}
                </span>
                <time dateTime={item.updated_at} className="text-muted sm:text-right">
                  {new Date(item.updated_at).toLocaleDateString()}
                </time>
              </a>
            </li>
          ))}
        </ul>
      )}
    </main>
  );
}
