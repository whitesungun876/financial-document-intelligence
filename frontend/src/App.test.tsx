import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { addressConflict, missingDocument, overridden, visionScan } from "./test/fixtures";
import { failure, mockServer } from "./test/server";
import type { CaseState } from "./types";

vi.mock("react-pdf", () => import("./test/react-pdf"));

type Routes = Parameters<typeof mockServer>[0];

async function openCase(state: CaseState, routes: Routes = {}) {
  const path = `/api/cases/${state.case_id}`;
  const own = Object.entries(routes).map(([key, reply]) => [key.replace("CASE", path), reply]);
  const calls = mockServer({
    [`GET ${path}`]: state,
    ...(Object.fromEntries(own) as Routes),
  });
  location.hash = `#/cases/${state.case_id}`;
  render(<App />);
  await screen.findByRole("tablist");
  return { calls, user: userEvent.setup() };
}

const activeTab = () => screen.getByRole("tab", { selected: true });
const marks = () => screen.queryAllByTestId("mark");
const ruleButton = (name: RegExp) => screen.getByRole("button", { name });
const pageOne = () => screen.findByRole("group", { name: "Page 1 of 2" });

describe("case list", () => {
  it("shows cases by company and opens a new one", async () => {
    const created = { ...addressConflict, documents: [], rule_results: [], run: null };
    const calls = mockServer({
      "GET /api/cases": [
        {
          case_id: "abc",
          domain: "kyb",
          title: "Tomrum Studio ApS",
          decision: "REJECTED",
          document_count: 2,
          updated_at: "2026-07-01T10:00:00.000+00:00",
        },
      ],
      "POST /api/cases": { ...created, decision: null },
      [`GET /api/cases/${created.case_id}`]: { ...created, decision: null },
    });
    render(<App />);
    const link = await screen.findByRole("link", { name: /Tomrum Studio ApS/ });
    expect(link).toHaveAttribute("href", "#/cases/abc");
    expect(link).toHaveTextContent("Rejected");
    await userEvent.click(screen.getByRole("button", { name: "New case" }));
    expect(await screen.findByText("Not checked yet")).toBeInTheDocument();
    expect(calls.map((call) => call.method)).toContain("POST");
  });

  it("says what went wrong if the server does not answer", async () => {
    vi.stubGlobal("fetch", () => Promise.reject(new TypeError("Failed to fetch")));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("server cannot be reached");
  });
});

describe("evidence", () => {
  it("opens on the first rule that needs attention, with its evidence marked", async () => {
    await openCase(addressConflict);
    expect(screen.getByRole("status")).toHaveTextContent("Manual review");
    expect(screen.getByRole("status")).toHaveTextContent("0 failed, 1 to review, 8 passed");
    expect(activeTab()).toHaveTextContent("Registry");
    await pageOne();
    expect(marks()).toHaveLength(1);
  });

  it("switches between the conflicting documents", async () => {
    const { user } = await openCase(addressConflict);
    await user.click(screen.getByRole("button", { name: "View Bank" }));
    expect(activeTab()).toHaveTextContent("Bank");
    const bank = addressConflict.documents.find((d) => d.doc_type === "bank_statement");
    expect(await screen.findByTestId("pdf")).toHaveAttribute(
      "data-file",
      `/api/cases/${addressConflict.case_id}/documents/${bank?.document_id ?? ""}/file`,
    );
    await waitFor(() => expect(marks()[0]).toHaveAttribute("data-active", "true"));
    await user.click(screen.getByRole("button", { name: "View Registry" }));
    expect(activeTab()).toHaveTextContent("Registry");
  });

  it("opens on the next open rule once the first is overridden", async () => {
    await openCase(overridden(missingDocument, "KYB_001", "PASS"));
    expect(ruleButton(/Company name matches/)).toHaveAttribute("aria-current", "true");
  });

  it("follows a click on another rule to its document, page and box", async () => {
    const scrolled = vi.spyOn(Element.prototype, "scrollIntoView");
    const { user } = await openCase(addressConflict);
    await pageOne();
    scrolled.mockClear();
    await user.click(ruleButton(/IBAN/));
    expect(activeTab()).toHaveTextContent("Bank");
    await waitFor(() => expect(marks()).toHaveLength(1));
    const [mark] = marks();
    expect(mark).toHaveAttribute("data-active", "true");
    await waitFor(() => expect(scrolled.mock.contexts).toContain(mark));

    // The box is where the API says, give or take the padding of the marker.
    const iban = addressConflict.rule_results.find((r) => r.rule_id.startsWith("KYB_008"));
    const [x0, y0] = iban?.evidences[0]?.bbox ?? [0, 0];
    const width = Number(screen.getByTestId("canvas-1").dataset.width);
    expect(Number(mark?.getAttribute("x"))).toBeCloseTo(x0 * width - 3, 3);
    expect(Number(mark?.getAttribute("y"))).toBeCloseTo((y0 * width * 800) / 600 - 2, 3);
  });

  it("pulses again when the same evidence is asked for twice", async () => {
    const { user } = await openCase(addressConflict);
    await pageOne();
    const [before] = marks();
    await user.click(screen.getByRole("button", { name: "View Registry" }));
    expect(marks()[0]).not.toBe(before);
  });

  it("shows a notice instead of a box for text only a vision model read", async () => {
    const { user } = await openCase(visionScan);
    await user.click(ruleButton(/Ownership|UBO.*(sum|total|100)/i));
    const page = await pageOne();
    expect(within(page).getByRole("note")).toHaveTextContent("exact position is unknown");
    expect(within(page).getByRole("note")).toHaveTextContent("10");
    expect(marks()).toHaveLength(0);
  });

  it("names the parser tier of every page", async () => {
    const { user } = await openCase(visionScan);
    await user.click(screen.getByRole("tab", { name: /Registry/ }));
    expect(await pageOne()).toHaveTextContent("Fast");
    await user.click(screen.getByRole("tab", { name: /UBO/ }));
    await waitFor(async () => expect(await pageOne()).toHaveTextContent("Vision"));
  });

  it("moves between documents with the arrow keys", async () => {
    const { user } = await openCase(addressConflict);
    activeTab().focus();
    await user.keyboard("{ArrowRight}");
    expect(activeTab()).toHaveTextContent("UBO");
    expect(activeTab()).toHaveFocus();
  });

  it("offers an upload where a document is missing", async () => {
    const uploaded = { ...missingDocument, run: null, decision: null, rule_results: [] };
    const { calls, user } = await openCase(missingDocument, { "POST CASE/documents": uploaded });
    // The rule about the missing document has no evidence, but it leads to the empty place.
    expect(activeTab()).toHaveTextContent("Bank missing");
    await user.click(screen.getByRole("tab", { name: "UBO" }));
    await user.click(ruleButton(/Required documents/));
    expect(activeTab()).toHaveTextContent("Bank missing");
    const file = new File(["%PDF-"], "bank.pdf", { type: "application/pdf" });
    await user.upload(screen.getByLabelText(/Add the bank statement/), file);
    await waitFor(() => expect(calls.at(-1)?.method).toBe("POST"));
    const form = calls.at(-1)?.body as FormData;
    expect([form.get("doc_type"), (form.get("files") as File).name]).toEqual([
      "bank_statement",
      "bank.pdf",
    ]);
    expect(await screen.findByText("Not checked yet")).toBeInTheDocument();
  });
});

describe("new case", () => {
  const empty: CaseState = {
    ...addressConflict,
    documents: [],
    rule_results: [],
    run: null,
    decision: null,
    reference_date: null,
  };

  it("asks for the type of a file that is not recognised", async () => {
    const [first] = addressConflict.documents;
    if (!first) throw new Error("no document");
    let attempts = 0;
    const { calls, user } = await openCase(empty, {
      "POST CASE/documents": () => {
        attempts += 1;
        return attempts === 1
          ? Response.json(
              { detail: "The document type is unclear.", code: "unclear_doc_type" },
              { status: 422 },
            )
          : { ...empty, documents: [first] };
      },
    });
    const file = new File(["%PDF-"], "scan.pdf", { type: "application/pdf" });
    await user.upload(screen.getByLabelText(/Add documents/), file);
    const problem = await screen.findByRole("alert");
    expect(problem).toHaveTextContent("scan.pdf");
    expect(problem).toHaveTextContent("type is unclear");
    await user.click(within(problem).getByRole("button", { name: "Bank" }));
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    expect((calls.at(-1)?.body as FormData).get("doc_type")).toBe("bank_statement");
  });

  it("does not ask for the type of a file that cannot be used at all", async () => {
    const { user } = await openCase(empty, {
      "POST CASE/documents": failure(422, "The file is not a PDF."),
    });
    const file = new File(["text"], "notes.pdf", { type: "application/pdf" });
    await user.upload(screen.getByLabelText(/Add documents/), file);
    const problem = within(await screen.findByRole("alert"));
    expect(problem.queryByRole("button", { name: "Bank" })).not.toBeInTheDocument();
    await user.click(problem.getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("runs the check for the chosen date", async () => {
    const { calls, user } = await openCase(
      { ...empty, documents: addressConflict.documents },
      { "POST CASE/run": addressConflict },
    );
    const date = screen.getByLabelText("Check as of");
    await user.clear(date);
    await user.type(date, "2026-06-30");
    await user.click(screen.getByRole("button", { name: "Run check" }));
    expect(await screen.findByText("Manual review")).toBeInTheDocument();
    expect(calls.at(-1)?.body).toEqual({ reference_date: "2026-06-30" });
  });
});

describe("override", () => {
  async function openOverride() {
    const done = overridden(addressConflict, "KYB_003", "PASS");
    const opened = await openCase(addressConflict, {
      "POST CASE/rules/KYB_003_ADDRESS_MATCH/override": { ...done, decision: "APPROVED" },
    });
    await opened.user.click(screen.getByRole("button", { name: "Override result" }));
    return { ...opened, dialog: within(screen.getByRole("dialog")) };
  }

  it("sends the structured verdict with corrected values", async () => {
    const { calls, user, dialog } = await openOverride();
    await user.click(dialog.getByRole("radio", { name: "Pass" }));
    await user.selectOptions(dialog.getByLabelText("Category"), "EXTRACTION_ERROR");
    await user.type(dialog.getByLabelText("Reason"), "House number misread");
    await user.type(dialog.getByLabelText("Your name"), "Ada");
    await user.click(dialog.getByRole("button", { name: "Add a corrected value" }));
    await user.selectOptions(dialog.getByLabelText("Field"), "bank_statement.billing_address");
    const value = dialog.getByLabelText("Correct value");
    expect(value).toHaveValue("Havnevej 18, 2100 København Ø");
    await user.clear(value);
    await user.type(value, "Havnevej 16");
    await user.click(dialog.getByRole("checkbox", { name: /Promote to eval dataset/i }));
    await user.click(dialog.getByRole("button", { name: "Save override" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(calls.at(-1)?.body).toEqual({
      status: "PASS",
      category: "EXTRACTION_ERROR",
      reason: "House number misread",
      reviewer: "Ada",
      corrected_fields: { "bank_statement.billing_address": "Havnevej 16" },
      promote_to_eval: true,
    });
    expect(screen.getByRole("status")).toHaveTextContent("Approved");
    expect(screen.getByText(/Checked by phone/)).toBeInTheDocument();
  });

  it("needs a verdict and a reason that is more than spaces", async () => {
    const { calls, user, dialog } = await openOverride();
    const before = calls.length;
    await user.type(dialog.getByLabelText("Your name"), "Ada");
    await user.type(dialog.getByLabelText("Reason"), "   ");
    await user.click(dialog.getByRole("button", { name: "Save override" }));
    expect(dialog.getByRole("alert")).toHaveTextContent("reason");
    expect(calls).toHaveLength(before);
  });

  it("never promotes a policy exception", async () => {
    const { user, dialog } = await openOverride();
    const promote = dialog.getByRole("checkbox", { name: /Promote to eval dataset/i });
    await user.selectOptions(dialog.getByLabelText("Category"), "DOCUMENT_QUALITY");
    await user.click(promote);
    expect(promote).toBeChecked();
    await user.selectOptions(dialog.getByLabelText("Category"), "POLICY_EXCEPTION");
    expect(promote).toBeDisabled();
    expect(promote).not.toBeChecked();
  });

  it("keeps the form open with the server's message if saving fails", async () => {
    const { user } = await openCase(addressConflict, {
      "POST CASE/rules/KYB_003_ADDRESS_MATCH/override": failure(409, "The case is being changed."),
    });
    await user.click(screen.getByRole("button", { name: "Override result" }));
    const dialog = within(screen.getByRole("dialog"));
    await user.click(dialog.getByRole("radio", { name: "Fail" }));
    await user.selectOptions(dialog.getByLabelText("Category"), "DOCUMENT_QUALITY");
    await user.type(dialog.getByLabelText("Reason"), "Different company");
    await user.type(dialog.getByLabelText("Your name"), "Ada");
    await user.click(dialog.getByRole("button", { name: "Save override" }));
    expect(await dialog.findByRole("alert")).toHaveTextContent("The case is being changed.");
    expect(dialog.getByLabelText("Reason")).toHaveValue("Different company");
  });

  it("warns before a new run drops overrides", async () => {
    const state = overridden(addressConflict, "KYB_003", "PASS");
    const { calls, user } = await openCase(state, { "POST CASE/run": addressConflict });
    await user.click(screen.getByRole("button", { name: "Run again" }));
    expect(calls.filter((call) => call.method === "POST")).toHaveLength(0);
    const dialog = within(screen.getByRole("dialog"));
    await user.click(dialog.getByRole("button", { name: "Run again" }));
    await waitFor(() => expect(calls.at(-1)?.method).toBe("POST"));
  });
});

describe("audit trail", () => {
  it("lists events and syncs promoted overrides", async () => {
    const { user } = await openCase(addressConflict, {
      "POST /api/evals/export-overrides": {
        exported: ["a_KYB_003.json"],
        skipped: [
          { case_id: "b", rule_id: "KYB_002_COMPANY_NAME", reason: "Corrected fields are missing." },
        ],
      },
    });
    await user.click(screen.getByRole("button", { name: "Audit trail" }));
    const drawer = within(screen.getByRole("dialog"));
    expect(drawer.getByText("Case created")).toBeInTheDocument();
    expect(drawer.getAllByText(/added/)).toHaveLength(3);
    await user.click(drawer.getByRole("button", { name: "Sync overrides to eval suite" }));
    expect(await drawer.findByText(/1 override exported/)).toBeInTheDocument();
    expect(drawer.getByText(/Corrected fields are missing/)).toBeInTheDocument();
  });
});

describe("follow-up email", () => {
  it("is drafted and copied", async () => {
    const { user } = await openCase(missingDocument, {
      "POST CASE/draft-email": { subject: "Your application", body: "Hello,\n\nPlease send it." },
    });
    await user.click(screen.getByRole("button", { name: "Generate follow-up email" }));
    const dialog = within(screen.getByRole("dialog"));
    expect(await dialog.findByText(/Please send it/)).toBeInTheDocument();
    await user.click(dialog.getByRole("button", { name: "Copy email" }));
    expect(await dialog.findByText("Copied")).toBeInTheDocument();
    expect(await navigator.clipboard.readText()).toBe("Hello,\n\nPlease send it.");
  });

  it("is not offered when nothing failed", async () => {
    await openCase(addressConflict);
    expect(screen.getByRole("button", { name: "Generate follow-up email" })).toBeDisabled();
    expect(screen.getByText(/Nothing has failed/)).toBeInTheDocument();
  });
});
