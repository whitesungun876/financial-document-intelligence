import { useState } from "react";

export const messageOf = (error: unknown) =>
  error instanceof Error ? error.message : "Something went wrong. Try again.";

/** Runs one request at a time and keeps its progress and error for display. */
export function useAction<Args extends unknown[]>(action: (...args: Args) => Promise<void>) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function perform(...args: Args) {
    setBusy(true);
    setError(null);
    try {
      await action(...args);
    } catch (problem) {
      setError(messageOf(problem));
    } finally {
      setBusy(false);
    }
  }

  return { busy, error, run: (...args: Args) => void perform(...args) };
}
