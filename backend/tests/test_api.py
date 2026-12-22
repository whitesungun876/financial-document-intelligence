import logging
from datetime import date

import pymupdf
import pytest
from fastapi.testclient import TestClient
from scans import mock_vision, printed_lines, scan

from backend.api.main import create_app
from backend.core.case_manager import CaseManager, ConflictError, Upload
from backend.core.llm.client import LLMError
from backend.core.schemas import RuleOverride
from backend.domains.kyb.pack import KYB_PACK
from evals import sync_overrides

CLEAN = "case_02_clean_two_owners"
STALE_BANK = "case_06_expired_bank_statement"
WRONG_ADDRESS = "case_09_address_house_number"
MISSING_BANK = "case_11_missing_bank_statement"
CASE_NUMBERS = range(1, 16)


@pytest.fixture
def make_manager(tmp_path):
    def make(llm=None, vision=None):
        url = f"sqlite:///{tmp_path / 'test.db'}"
        return CaseManager(url, {"kyb": KYB_PACK}, llm=llm, vision=vision)

    return make


@pytest.fixture
def client(make_manager):
    with TestClient(create_app(make_manager())) as test_client:
        yield test_client


def pdf_files(folder, names=None):
    paths = sorted(folder.glob("*.pdf"))
    return [
        ("files", (path.name, path.read_bytes(), "application/pdf"))
        for path in paths
        if names is None or path.stem in names
    ]


def new_case(client):
    response = client.post("/api/cases", json={"domain": "kyb"})
    assert response.status_code == 201
    return response.json()["case_id"]


def upload(client, case_id, files, **form):
    return client.post(f"/api/cases/{case_id}/documents", files=files, data=form)


def run_case(client, folder, reference_date="2026-06-30"):
    case_id = new_case(client)
    assert upload(client, case_id, pdf_files(folder)).status_code == 201
    response = client.post(f"/api/cases/{case_id}/run", json={"reference_date": reference_date})
    assert response.status_code == 200, response.text
    return response.json()


def statuses(state):
    return {result["rule_id"]: result["status"] for result in state["rule_results"]}


def actions(state):
    return [event["action"] for event in state["audit_log"]]


def override(client, case_id, rule_id, **changes):
    body = {
        "status": "PASS",
        "category": "FALSE_POSITIVE_RULE",
        "reason": "Checked by phone",
        "reviewer": "reviewer-1",
        **changes,
    }
    return client.post(f"/api/cases/{case_id}/rules/{rule_id}/override", json=body)


# --- Whole pipeline ------------------------------------------------------------------


@pytest.mark.parametrize("number", CASE_NUMBERS)
def test_pipeline_reaches_the_golden_verdict_from_the_pdfs(client, dataset, load_golden, number):
    folder = next(dataset.glob(f"case_{number:02d}_*"))
    golden = load_golden(folder.name)
    state = run_case(client, folder, golden["reference_date"])
    assert statuses(state) == golden["expected_rules"]
    assert state["decision"] == golden["expected_decision"]
    tiers = [tier for d in state["documents"] for tier in d["parser_tier_used"].values()]
    assert set(tiers) == {"digital_fast"}


def test_case_state_holds_documents_fields_evidence_and_audit_log(client, dataset):
    case_id = run_case(client, dataset / CLEAN)["case_id"]
    state = client.get(f"/api/cases/{case_id}").json()
    assert state["domain"] == "kyb"
    assert state["run"] == 1
    assert state["reference_date"] == "2026-06-30"
    documents = {document["doc_type"]: document for document in state["documents"]}
    assert set(documents) == {"company_registry", "ubo_declaration", "bank_statement"}
    bank = documents["bank_statement"]
    iban = next(field for field in bank["fields"] if field["field_name"] == "iban")
    assert iban["evidence"]["document_id"] == bank["document_id"]
    assert iban["confidence_signals"]["grounding_match"] is True
    assert actions(state) == ["case_created", *["document_uploaded"] * 3, "run_completed"]
    assert state["audit_log"][-1]["details"]["extractor"] == "mock"


def test_new_case_has_no_decision(client):
    state = client.get(f"/api/cases/{new_case(client)}").json()
    assert (state["decision"], state["run"], state["rule_results"]) == (None, None, [])


def test_run_without_documents_is_rejected_for_missing_documents(client):
    state = client.post(f"/api/cases/{new_case(client)}/run").json()
    assert statuses(state)["KYB_001_MISSING_DOCS"] == "FAIL"
    assert state["decision"] == "REJECTED"


def test_run_uses_today_when_no_reference_date_is_given(client, dataset):
    case_id = new_case(client)
    upload(client, case_id, pdf_files(dataset / CLEAN))
    before = date.today()
    used = date.fromisoformat(client.post(f"/api/cases/{case_id}/run").json()["reference_date"])
    assert abs((used - before).days) <= 1


def test_cases_survive_a_restart(make_manager, dataset):
    with TestClient(create_app(make_manager())) as client:
        state = run_case(client, dataset / CLEAN)
    with TestClient(create_app(make_manager())) as client:
        assert client.get(f"/api/cases/{state['case_id']}").json() == state


# --- Upload --------------------------------------------------------------------------


def test_explicit_doc_type_is_used_as_given(client, dataset):
    case_id = new_case(client)
    files = pdf_files(dataset / CLEAN, {"bank_statement"})
    response = upload(client, case_id, files, doc_type="company_registry")
    assert response.json()["documents"][0]["doc_type"] == "company_registry"


def test_doc_type_for_several_files_is_rejected(client, dataset):
    response = upload(
        client, new_case(client), pdf_files(dataset / CLEAN), doc_type="bank_statement"
    )
    assert response.status_code == 422


def letter_pdf(text):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), text)
        return pdf.tobytes()


@pytest.mark.parametrize(
    ("data", "form"),
    [
        (b"not a pdf", {}),
        (letter_pdf("A letter about nothing"), {}),
        (letter_pdf("IBAN, statement date, beneficial owner and shareholder"), {}),
        (letter_pdf("A letter about nothing"), {"doc_type": "passport"}),
    ],
    ids=["not-pdf", "matches-no-type", "matches-two-types", "unknown-type"],
)
def test_bad_upload_is_rejected_and_stores_nothing(client, dataset, data, form):
    case_id = new_case(client)
    files = [("files", ("x.pdf", data, "application/pdf"))]
    if not form:
        files += pdf_files(dataset / CLEAN, {"company_registry"})
    assert upload(client, case_id, files, **form).status_code == 422
    assert client.get(f"/api/cases/{case_id}").json()["documents"] == []


def test_two_files_of_one_type_in_one_upload_are_rejected(client, dataset):
    files = pdf_files(dataset / CLEAN, {"bank_statement"}) * 2
    assert upload(client, new_case(client), files).status_code == 422


def test_oversized_upload_is_rejected(client, monkeypatch, dataset):
    monkeypatch.setattr("backend.api.main.MAX_UPLOAD_BYTES", 100)
    response = upload(client, new_case(client), pdf_files(dataset / CLEAN, {"bank_statement"}))
    assert response.status_code == 413


def test_new_version_replaces_the_document_and_withdraws_the_old_decision(client, dataset):
    case_id = run_case(client, dataset / STALE_BANK)["case_id"]
    state = upload(client, case_id, pdf_files(dataset / CLEAN, {"bank_statement"})).json()
    assert len(state["documents"]) == 3
    assert (state["decision"], state["rule_results"]) == (None, [])
    assert state["audit_log"][-1]["details"]["supersedes"]

    rerun = client.post(f"/api/cases/{case_id}/run", json={"reference_date": "2026-06-30"}).json()
    assert rerun["run"] == 2
    assert statuses(rerun)["KYB_006_BANK_FRESHNESS"] == "PASS"
    assert actions(rerun).count("run_completed") == 2


def test_stored_pdf_is_served_unchanged(client, dataset):
    state = run_case(client, dataset / CLEAN)
    document = next(d for d in state["documents"] if d["doc_type"] == "bank_statement")
    url = f"/api/cases/{state['case_id']}/documents/{document['document_id']}/file"
    response = client.get(url)
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == (dataset / CLEAN / "bank_statement.pdf").read_bytes()
    assert client.get(url.replace(state["case_id"], new_case(client))).status_code == 404


# --- Override ------------------------------------------------------------------------


def test_override_changes_the_decision_but_keeps_the_machine_verdict(client, dataset):
    case_id = run_case(client, dataset / STALE_BANK)["case_id"]
    state = override(client, case_id, "KYB_006_BANK_FRESHNESS").json()
    assert state["decision"] == "APPROVED"
    result = next(r for r in state["rule_results"] if r["rule_id"] == "KYB_006_BANK_FRESHNESS")
    assert result["status"] == "FAIL"
    assert result["human_override"].pop("timestamp")
    assert result["human_override"] == {
        "status": "PASS",
        "category": "FALSE_POSITIVE_RULE",
        "reason": "Checked by phone",
        "reviewer": "reviewer-1",
        "corrected_fields": {},
        "promote_to_eval": False,
    }
    event = state["audit_log"][-1]
    assert (event["action"], event["actor"]) == ("rule_overridden", "reviewer-1")
    assert event["details"]["category"] == "FALSE_POSITIVE_RULE"


def test_human_can_reject_a_case_that_needed_review(client, dataset):
    case_id = run_case(client, dataset / WRONG_ADDRESS)["case_id"]
    state = override(client, case_id, "KYB_003_ADDRESS_MATCH", status="FAIL").json()
    assert state["decision"] == "REJECTED"


def test_new_run_drops_overrides_because_the_facts_may_have_changed(client, dataset):
    case_id = run_case(client, dataset / STALE_BANK)["case_id"]
    override(client, case_id, "KYB_006_BANK_FRESHNESS")
    body = {"reference_date": "2026-06-30"}
    state = client.post(f"/api/cases/{case_id}/run", json=body).json()
    assert state["decision"] == "REJECTED"
    assert all(result["human_override"] is None for result in state["rule_results"])
    assert "rule_overridden" in actions(state)


@pytest.mark.parametrize(
    "changes",
    [
        {"reason": " "},
        {"reviewer": ""},
        {"status": "APPROVED"},
        {"category": None},
        {"category": "TYPO"},
        {"corrected_fields": {"ibam": "DK50"}},
        {"corrected_fields": {"company_name": "Nordic Tech ApS"}},
        {"corrected_fields": {"bank_statement.dob": "1980-01-01"}},
        {"category": "POLICY_EXCEPTION", "promote_to_eval": True},
        {"comment": "a field the API does not know"},
    ],
    ids=[
        "blank-reason",
        "no-reviewer",
        "unknown-status",
        "no-category",
        "unknown-category",
        "unknown-field",
        "field-in-two-documents",
        "field-of-another-document",
        "promoted-policy-exception",
        "extra-key",
    ],
)
def test_incomplete_override_is_rejected(client, dataset, changes):
    case_id = run_case(client, dataset / STALE_BANK)["case_id"]
    assert override(client, case_id, "KYB_006_BANK_FRESHNESS", **changes).status_code == 422


def test_override_needs_an_existing_rule_and_a_completed_run(client, dataset):
    assert override(client, new_case(client), "KYB_006_BANK_FRESHNESS").status_code == 409
    case_id = run_case(client, dataset / STALE_BANK)["case_id"]
    assert override(client, case_id, "KYB_999").status_code == 404


def test_human_can_send_a_passed_rule_to_review(client, dataset):
    case_id = run_case(client, dataset / CLEAN)["case_id"]
    state = override(client, case_id, "KYB_008_IBAN_VALIDITY", status="REVIEW_NEEDED").json()
    assert state["decision"] == "MANUAL_REVIEW"


@pytest.mark.parametrize(
    "name",
    ["billing_address", "bank_statement.billing_address", "ubo_declaration.shareholders[7].dob"],
)
def test_corrected_values_are_kept_with_the_verdict_but_not_in_the_audit_log(client, dataset, name):
    case_id = run_case(client, dataset / WRONG_ADDRESS)["case_id"]
    changes = {"category": "EXTRACTION_ERROR", "corrected_fields": {name: "SECRET value"}}
    state = override(client, case_id, "KYB_003_ADDRESS_MATCH", **changes).json()
    result = next(r for r in state["rule_results"] if r["human_override"])
    assert result["human_override"]["corrected_fields"] == {name: "SECRET value"}
    assert state["audit_log"][-1]["details"]["corrected_fields"] == [name]
    assert "SECRET" not in str(state["audit_log"])
    # The extracted facts still show what the machine read.
    assert "SECRET" not in str(state["documents"])


# --- Eval candidates -----------------------------------------------------------------


def rule_override(**changes):
    values = {
        "status": "PASS",
        "category": "FALSE_POSITIVE_RULE",
        "reason": "Checked",
        "reviewer": "reviewer-1",
        "promote_to_eval": True,
        **changes,
    }
    return RuleOverride(**values)


@pytest.fixture
def reviewed_case(make_manager, dataset):
    manager = make_manager()
    case_id = manager.create_case("kyb").case_id
    uploads = [
        Upload(path.name, path.read_bytes(), None) for path in (dataset / STALE_BANK).glob("*.pdf")
    ]
    manager.add_documents(case_id, uploads)
    manager.run(case_id, date(2026, 6, 30))
    return manager, case_id


@pytest.mark.parametrize(
    "category", ["EXTRACTION_ERROR", "FALSE_POSITIVE_RULE", "DOCUMENT_QUALITY"]
)
def test_promoted_override_becomes_an_eval_candidate(reviewed_case, category):
    manager, case_id = reviewed_case
    override = rule_override(category=category)
    state = manager.override_rule(case_id, "KYB_006_BANK_FRESHNESS", override)
    assert state.audit_log[-1].details["promote_to_eval"] is True
    (candidate,) = manager.eval_candidates()
    assert (candidate.case_id, candidate.run) == (case_id, 1)
    assert candidate.domain == "kyb"
    assert candidate.reference_date == date(2026, 6, 30)
    assert candidate.result.rule_id == "KYB_006_BANK_FRESHNESS"
    assert candidate.result.human_override["category"] == category
    assert len(candidate.documents) == 3


def test_only_the_latest_promoted_override_of_a_rule_counts(reviewed_case):
    manager, case_id = reviewed_case
    assert manager.eval_candidates() == []
    manager.override_rule(case_id, "KYB_006_BANK_FRESHNESS", rule_override())
    exception = rule_override(category="POLICY_EXCEPTION", promote_to_eval=False)
    manager.override_rule(case_id, "KYB_006_BANK_FRESHNESS", exception)
    assert manager.eval_candidates() == []


def test_eval_candidate_survives_a_later_run(reviewed_case):
    manager, case_id = reviewed_case
    manager.override_rule(case_id, "KYB_006_BANK_FRESHNESS", rule_override())
    manager.run(case_id, date(2026, 6, 30))
    assert [candidate.run for candidate in manager.eval_candidates()] == [1]


def test_export_writes_only_promoted_overrides(make_manager, dataset, tmp_path):
    directory = tmp_path / "feedback"
    with TestClient(create_app(make_manager(), feedback_dir=directory)) as client:
        assert client.post("/api/evals/export-overrides").json() == {"exported": [], "skipped": []}
        case_id = run_case(client, dataset / WRONG_ADDRESS)["case_id"]
        rule_id = "KYB_003_ADDRESS_MATCH"
        exception = {"category": "POLICY_EXCEPTION", "reason": "Known client"}
        assert override(client, case_id, rule_id, **exception).status_code == 200
        assert client.post("/api/evals/export-overrides").json()["exported"] == []
        assert override(client, case_id, rule_id, promote_to_eval=True).status_code == 200
        response = client.post("/api/evals/export-overrides")
    assert response.status_code == 200
    assert response.json() == {"exported": [f"{case_id}_{rule_id}.json"], "skipped": []}
    assert [path.name for path in directory.iterdir()] == response.json()["exported"]


def test_sync_script_exports_from_the_case_database(reviewed_case, tmp_path, capsys):
    manager, case_id = reviewed_case
    manager.override_rule(case_id, "KYB_006_BANK_FRESHNESS", rule_override())
    unusable = rule_override(category="EXTRACTION_ERROR")
    manager.override_rule(case_id, "KYB_008_IBAN_VALIDITY", unusable)
    arguments = ["--database-url", f"sqlite:///{tmp_path / 'test.db'}"]
    sync_overrides.main([*arguments, "--output-dir", str(tmp_path / "out")])
    assert [path.name for path in (tmp_path / "out").iterdir()] == [
        f"{case_id}_KYB_006_BANK_FRESHNESS.json"
    ]
    output = capsys.readouterr().out
    assert "Exported 1" in output and "KYB_008_IBAN_VALIDITY: " in output


def test_sync_script_does_not_create_a_missing_database(tmp_path):
    path = tmp_path / "typo.db"
    with pytest.raises(SystemExit, match="typo.db"):
        sync_overrides.main(["--database-url", f"sqlite:///{path}"])
    assert not path.exists()


# --- Scans ---------------------------------------------------------------------------


def scanned_case(dataset, case_id=CLEAN):
    """A case whose bank statement is a scan, and the lines printed on its pages."""
    files = {path.stem: path.read_bytes() for path in (dataset / case_id).glob("*.pdf")}
    lines = printed_lines(files["bank_statement"])
    files["bank_statement"] = scan(files["bank_statement"])
    return [("files", (f"{name}.pdf", data)) for name, data in files.items()], lines


def test_unreadable_scan_is_never_approved(client, dataset):
    files, _ = scanned_case(dataset)
    bank = [file for file in files if "bank" in file[1][0]]
    case_id = new_case(client)
    assert upload(client, case_id, files).status_code == 422  # Nobody can tell what it is
    assert upload(client, case_id, bank, doc_type="bank_statement").status_code == 201
    others = [file for file in files if file not in bank]
    assert upload(client, case_id, others).status_code == 201
    body = {"reference_date": "2026-06-30"}
    state = client.post(f"/api/cases/{case_id}/run", json=body).json()
    assert state["decision"] == "MANUAL_REVIEW"
    documents = {document["doc_type"]: document for document in state["documents"]}
    assert documents["bank_statement"]["parser_tier_used"] == {"1": "vlm_vision"}
    assert documents["bank_statement"]["routing_reasons"]["1"]
    assert documents["bank_statement"]["unreadable_pages"] == [1]
    assert documents["ubo_declaration"]["parser_tier_used"] == {"1": "digital_fast"}


def test_scan_read_by_vision_alone_is_classified_but_needs_review(make_manager, dataset):
    files, lines = scanned_case(dataset)
    bank = next(data for _, (name, data) in files if "bank" in name)
    manager = make_manager(vision=mock_vision(bank, *lines))
    with TestClient(create_app(manager)) as client:
        case_id = new_case(client)
        assert upload(client, case_id, files).status_code == 201
        body = {"reference_date": "2026-06-30"}
        state = client.post(f"/api/cases/{case_id}/run", json=body).json()
    assert state["decision"] == "MANUAL_REVIEW"
    results = statuses(state)
    assert results.pop("KYB_009_LOW_CONFIDENCE") == "REVIEW_NEEDED"
    assert set(results.values()) == {"PASS"}
    details = state["audit_log"][-1]["details"]
    assert details["parser_tiers"]["bank_statement"] == {"1": "vlm_vision"}
    assert details["vision"] == "mock_vision"


def test_only_a_person_can_reject_a_case_over_unverified_vision_text(make_manager, dataset):
    files, lines = scanned_case(dataset, "case_10_invalid_iban")
    bank = next(data for _, (name, data) in files if "bank" in name)
    with TestClient(create_app(make_manager(vision=mock_vision(bank, *lines)))) as client:
        case_id = new_case(client)
        upload(client, case_id, files)
        body = {"reference_date": "2026-06-30"}
        state = client.post(f"/api/cases/{case_id}/run", json=body).json()
        assert statuses(state)["KYB_008_IBAN_VALIDITY"] == "REVIEW_NEEDED"
        assert state["decision"] == "MANUAL_REVIEW"
        assert draft(client, case_id).status_code == 409  # Do not bother the client yet
        state = override(client, case_id, "KYB_008_IBAN_VALIDITY", status="FAIL").json()
        assert state["decision"] == "REJECTED"


# --- Follow-up email -----------------------------------------------------------------


def draft(client, case_id):
    return client.post(f"/api/cases/{case_id}/draft-email")


def test_email_asks_only_for_failed_items(client, dataset):
    case_id = run_case(client, dataset / MISSING_BANK)["case_id"]
    body = draft(client, case_id).json()["body"]
    assert "bank statement" in body
    assert body.count("\n- ") == 1  # The dependent REVIEW_NEEDED rules are not the client's concern


def test_email_skips_failures_a_human_has_cleared(client, dataset):
    case_id = run_case(client, dataset / STALE_BANK)["case_id"]
    assert "95 days" in draft(client, case_id).json()["body"]
    override(client, case_id, "KYB_006_BANK_FRESHNESS")
    assert draft(client, case_id).status_code == 409


def test_email_never_quotes_the_internal_override_reason(client, dataset):
    case_id = run_case(client, dataset / WRONG_ADDRESS)["case_id"]
    override(client, case_id, "KYB_003_ADDRESS_MATCH", status="FAIL", reason="Looks like fraud")
    body = draft(client, case_id).json()["body"]
    assert "address" in body
    assert "fraud" not in body


def test_email_does_not_quote_a_machine_verdict_that_a_human_overruled(client, dataset):
    case_id = run_case(client, dataset / CLEAN)["case_id"]
    override(client, case_id, "KYB_008_IBAN_VALIDITY", status="FAIL")
    body = draft(client, case_id).json()["body"]
    assert "correct IBAN" in body
    assert "is valid" not in body


def test_email_before_a_run_is_refused(client):
    assert draft(client, new_case(client)).status_code == 409


def test_every_rule_has_a_client_request():
    assert set(KYB_PACK.client_requests) == {rule.rule_id for rule in KYB_PACK.rule_engine.rules}


# --- Errors, concurrency and privacy -------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/cases/nope"),
        ("POST", "/api/cases/nope/run"),
        ("POST", "/api/cases/nope/draft-email"),
        ("GET", "/api/cases/nope/documents/d/file"),
    ],
)
def test_unknown_case_is_not_found(client, method, path):
    assert client.request(method, path).status_code == 404


def test_unknown_domain_is_rejected(client):
    assert client.post("/api/cases", json={"domain": "insurance"}).status_code == 422


class FailingLLM:
    name = "failing"

    def generate(self, *, system, prompt, response_model):
        raise LLMError("The LLM request failed.")


def test_llm_failure_is_reported_audited_and_leaves_no_decision(make_manager, dataset):
    with TestClient(create_app(make_manager(FailingLLM()))) as client:
        case_id = new_case(client)
        upload(client, case_id, pdf_files(dataset / CLEAN))
        assert client.post(f"/api/cases/{case_id}/run").status_code == 502
        state = client.get(f"/api/cases/{case_id}").json()
    assert state["decision"] is None
    assert actions(state)[-1] == "run_failed"


def test_run_is_discarded_if_a_document_changes_while_it_is_extracting(make_manager, dataset):
    bank_pdf = (dataset / CLEAN / "bank_statement.pdf").read_bytes()

    class UploadingLLM:
        name = "uploading"

        def generate(self, *, system, prompt, response_model):
            manager.add_documents(case_id, [Upload("new.pdf", bank_pdf, "bank_statement")])
            return response_model(fields=[])

    manager = make_manager(UploadingLLM())
    case_id = manager.create_case("kyb").case_id
    manager.add_documents(case_id, [Upload("old.pdf", bank_pdf, "bank_statement")])
    with pytest.raises(ConflictError):
        manager.run(case_id, date(2026, 6, 30))
    assert manager.get_case(case_id).decision is None


def test_logs_and_audit_log_hold_no_iban_or_date_of_birth(make_manager, dataset, caplog):
    # Set before the database engine exists, so that its SQL logging is on as well.
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="sqlalchemy.engine")
    with TestClient(create_app(make_manager())) as client:
        state = run_case(client, dataset / "case_10_invalid_iban")
    values = {
        field["value"]
        for document in state["documents"]
        for field in document["fields"]
        if field["field_name"] == "iban" or field["field_name"].endswith(".dob")
    }
    assert len(values) == 3
    assert "run_completed" in caplog.text and "INSERT INTO runs" in caplog.text
    exposed = caplog.text + str(state["audit_log"])
    assert not [value for value in values if value in exposed]


def test_sql_logs_do_not_show_stored_values(make_manager, dataset, caplog):
    caplog.set_level(logging.DEBUG, logger="sqlalchemy.engine")
    manager = make_manager()
    case_id = manager.create_case("kyb").case_id
    pdf = (dataset / CLEAN / "bank_statement.pdf").read_bytes()
    manager.add_documents(case_id, [Upload("anna-testesen.pdf", pdf, "bank_statement")])
    assert "INSERT INTO documents" in caplog.text
    assert "anna-testesen" not in caplog.text


# --- Case list and frontend ----------------------------------------------------------


def test_cases_are_listed_with_company_name_and_latest_change_first(client, dataset):
    assert client.get("/api/cases").json() == []
    empty = new_case(client)
    checked = run_case(client, dataset / CLEAN)
    first, second = client.get("/api/cases").json()
    registry = next(d for d in checked["documents"] if d["doc_type"] == "company_registry")
    name = next(f["value"] for f in registry["fields"] if f["field_name"] == "company_name")
    assert (first["case_id"], first["title"]) == (checked["case_id"], name)
    assert (first["decision"], first["document_count"]) == ("APPROVED", 3)
    assert (second["case_id"], second["title"], second["decision"]) == (empty, None, None)
    assert second["document_count"] == 0

    upload(client, empty, pdf_files(dataset / CLEAN, ["bank_statement"]))
    assert client.get("/api/cases").json()[0]["case_id"] == empty


def test_listed_name_comes_from_another_document_without_a_registry(client, dataset):
    case_id = new_case(client)
    upload(client, case_id, pdf_files(dataset / CLEAN, ["bank_statement"]))
    state = client.post(f"/api/cases/{case_id}/run", json={"reference_date": "2026-06-30"}).json()
    fields = {f["field_name"]: f["value"] for f in state["documents"][0]["fields"]}
    assert client.get("/api/cases").json()[0]["title"] == fields["account_holder_name"]


def test_frontend_is_served_next_to_the_api(make_manager, tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<title>Review</title>")
    with TestClient(create_app(make_manager(), frontend_dir=site)) as client:
        page = client.get("/")
        assert (page.status_code, page.text) == (200, "<title>Review</title>")
        # Without this, browsers may keep an old page that points to files of a removed build.
        assert page.headers["cache-control"] == "no-cache"
        assert client.get("/api/cases").json() == []
        assert client.get("/api/unknown").status_code == 404


def test_api_works_without_a_built_frontend(make_manager, tmp_path):
    with TestClient(create_app(make_manager(), frontend_dir=tmp_path / "missing")) as client:
        assert client.get("/api/cases").status_code == 200
        assert client.get("/").status_code == 404


def test_only_an_unclear_document_type_asks_for_the_type(client):
    case_id = new_case(client)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "A letter about something else entirely.")
        letter = pdf.tobytes()
    unclear = upload(client, case_id, [("files", ("letter.pdf", letter, "application/pdf"))])
    assert (unclear.status_code, unclear.json()["code"]) == (422, "unclear_doc_type")
    broken = upload(client, case_id, [("files", ("notes.pdf", b"not a pdf", "application/pdf"))])
    assert broken.status_code == 422
    assert "code" not in broken.json()
