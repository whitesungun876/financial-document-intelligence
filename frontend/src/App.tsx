import { useSyncExternalStore } from "react";
import { CaseList } from "./components/CaseList";
import { CaseView } from "./components/CaseView";

function subscribe(onChange: () => void) {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
}

export function App() {
  const hash = useSyncExternalStore(subscribe, () => location.hash);
  const caseId = /^#\/cases\/(\w+)$/.exec(hash)?.[1];
  return caseId ? <CaseView key={caseId} caseId={caseId} /> : <CaseList />;
}
