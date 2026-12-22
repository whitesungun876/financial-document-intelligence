"""Stores cases, runs the pipeline and keeps the audit log.

A run is a numbered snapshot. Uploading a document withdraws the current decision, because it
no longer describes the documents on file; earlier runs and all audit events are kept.

Logs and audit details hold ids and statuses only, never extracted values.
"""

import hashlib
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from typing import Any, NamedTuple
from uuid import uuid4

from pydantic import BaseModel, TypeAdapter
from sqlalchemy import JSON, ForeignKey, LargeBinary, UniqueConstraint, create_engine, select
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    defer,
    mapped_column,
    sessionmaker,
)
from sqlalchemy.orm.attributes import flag_modified
from sqlalchemy.orm.exc import StaleDataError

from backend.core.document_reader import DocumentReader
from backend.core.domain import DomainPack
from backend.core.email_drafter import EmailDraft, draft_email
from backend.core.extractor import Extractor
from backend.core.llm.client import LLMError, StructuredLLM
from backend.core.llm.vision import VisionModel
from backend.core.parser import OcrEngine, ParsedDocument, parse_pdf
from backend.core.rule_engine import Decision, decide, effective_status
from backend.core.schemas import (
    Case,
    Document,
    ExtractedField,
    ParserTier,
    RuleOverride,
    RuleResult,
)

logger = logging.getLogger(__name__)


def _is_not_row_dump(record: logging.LogRecord) -> bool:
    return record.levelno > logging.DEBUG


# At DEBUG level SQLAlchemy logs every fetched row, which would expose extracted values.
logging.getLogger("sqlalchemy.engine.Engine").addFilter(_is_not_row_dump)

MAX_LISTED_CASES = 200
SYSTEM_ACTOR = "system"
DEFAULT_DATABASE_URL = "sqlite:///kyb.db"
_RESULTS = TypeAdapter(list[RuleResult])
_DOCUMENTS = TypeAdapter(list[Document])


class NotFoundError(LookupError):
    """The case, document or rule does not exist."""


class ConflictError(RuntimeError):
    """The request does not fit the current state of the case."""


class InvalidInputError(ValueError):
    """The request itself is wrong."""


# --- What callers see ----------------------------------------------------------------


class UnclearDocumentTypeError(InvalidInputError):
    """Can be solved by uploading the same file with a doc_type."""

    code = "unclear_doc_type"


class Upload(NamedTuple):
    filename: str
    data: bytes
    doc_type: str | None  # None asks for automatic classification


class DocumentState(BaseModel):
    document_id: str
    doc_type: str
    filename: str
    uploaded_at: str
    # Everything below is empty until the case has been run.
    fields: list[ExtractedField] = []
    parser_tier_used: dict[int, ParserTier] = {}
    routing_reasons: dict[int, list[str]] = {}
    unreadable_pages: list[int] = []


class AuditEvent(BaseModel):
    timestamp: str
    actor: str
    action: str
    details: dict[str, Any]


class CaseState(BaseModel):
    case_id: str
    domain: str
    created_at: str
    run: int | None  # Number of the run that the results below belong to
    reference_date: date | None
    decision: Decision | None
    documents: list[DocumentState]
    rule_results: list[RuleResult]
    audit_log: list[AuditEvent]


class CaseSummary(BaseModel):
    case_id: str
    domain: str
    title: str | None  # Name found in the documents of the current run
    decision: Decision | None
    document_count: int
    updated_at: str


class EvalCandidate(BaseModel):
    """A promoted override with everything needed to replay the rule. Not yet free of PII."""

    case_id: str
    domain: str
    run: int
    reference_date: date
    documents: list[Document]
    result: RuleResult


# --- Tables --------------------------------------------------------------------------


class _Base(DeclarativeBase):
    pass


class _CaseRow(_Base):
    __tablename__ = "cases"

    id: Mapped[str] = mapped_column(primary_key=True)
    domain: Mapped[str]
    created_at: Mapped[str]
    updated_at: Mapped[str]
    current_run: Mapped[int | None]
    # Counts every change, so two concurrent changes cannot overwrite each other.
    revision: Mapped[int] = mapped_column()

    __mapper_args__ = {"version_id_col": revision}


class _DocumentRow(_Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), index=True)
    doc_type: Mapped[str]
    filename: Mapped[str]
    sha256: Mapped[str]
    content: Mapped[bytes] = mapped_column(LargeBinary)
    uploaded_at: Mapped[str]
    superseded_at: Mapped[str | None]


class _RunRow(_Base):
    __tablename__ = "runs"
    __table_args__ = (UniqueConstraint("case_id", "number"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), index=True)
    number: Mapped[int]
    created_at: Mapped[str]
    reference_date: Mapped[str]
    extractor: Mapped[str]
    decision: Mapped[str]
    documents: Mapped[list[Any]] = mapped_column(JSON)
    results: Mapped[list[Any]] = mapped_column(JSON)


class _AuditRow(_Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    case_id: Mapped[str] = mapped_column(ForeignKey("cases.id"), index=True)
    timestamp: Mapped[str]
    actor: Mapped[str]
    action: Mapped[str]
    details: Mapped[dict[str, Any]] = mapped_column(JSON)


# --- Case manager --------------------------------------------------------------------


class CaseManager:
    def __init__(
        self,
        database_url: str,
        packs: Mapping[str, DomainPack],
        llm: StructuredLLM | None = None,
        ocr: OcrEngine | None = None,
        vision: VisionModel | None = None,
    ):
        # Keeps stored values out of SQL statement logs and database errors.
        engine = create_engine(database_url, hide_parameters=True)
        _Base.metadata.create_all(engine)
        self._sessions = sessionmaker(engine)
        self._packs = packs
        self._llm = llm
        self._reader = DocumentReader(Extractor(llm), ocr, vision)

    def create_case(self, domain: str) -> CaseState:
        if domain not in self._packs:
            raise InvalidInputError(f"Unknown domain: {domain}")
        now = _now()
        case = _CaseRow(id=uuid4().hex, domain=domain, created_at=now, updated_at=now)
        with self._sessions.begin() as session:
            session.add(case)
            session.flush()
            _audit(session, case.id, "case_created", {"domain": domain})
            return _state(session, case)

    def list_cases(self) -> list[CaseSummary]:
        """The most recently changed cases, latest first."""
        with self._sessions() as session:
            cases = session.scalars(
                select(_CaseRow).order_by(_CaseRow.updated_at.desc()).limit(MAX_LISTED_CASES)
            )
            return [self._summary(session, case) for case in cases]

    def _summary(self, session: Session, case: _CaseRow) -> CaseSummary:
        run = _current_run(session, case)
        return CaseSummary(
            case_id=case.id,
            domain=case.domain,
            title=_title(self._packs[case.domain], run) if run else None,
            decision=run.decision if run else None,
            document_count=len(_documents(session, case.id)),
            updated_at=case.updated_at,
        )

    def get_case(self, case_id: str) -> CaseState:
        with self._sessions() as session:
            return _state(session, _load_case(session, case_id))

    def get_document_file(self, case_id: str, document_id: str) -> bytes:
        with self._sessions() as session:
            document = session.get(_DocumentRow, document_id)
            if document is None or document.case_id != case_id:
                raise NotFoundError("Document not found.")
            return document.content

    def add_documents(self, case_id: str, uploads: Sequence[Upload]) -> CaseState:
        """Store all files or none. A new file replaces the current one of the same type."""
        pack = self._pack_of(case_id)
        checked = [self._check_upload(pack, upload) for upload in uploads]
        doc_types = [doc_type for _, doc_type in checked]
        if len(doc_types) != len(set(doc_types)):
            raise InvalidInputError("Upload only one file per document type.")

        with self._changing(case_id) as (session, case):
            current = {document.doc_type: document for document in _documents(session, case_id)}
            for upload, doc_type in checked:
                now = _now()
                replaced = current.get(doc_type)
                if replaced:
                    replaced.superseded_at = now
                document = _DocumentRow(
                    id=uuid4().hex,
                    case_id=case_id,
                    doc_type=doc_type,
                    filename=upload.filename,
                    sha256=hashlib.sha256(upload.data).hexdigest(),
                    content=upload.data,
                    uploaded_at=now,
                )
                session.add(document)
                details = {
                    "document_id": document.id,
                    "doc_type": doc_type,
                    "doc_type_source": "given" if upload.doc_type else "classified",
                    "sha256": document.sha256,
                    "supersedes": replaced.id if replaced else None,
                }
                _audit(session, case_id, "document_uploaded", details)
            case.current_run = None
        return self.get_case(case_id)

    def run(self, case_id: str, reference_date: date) -> CaseState:
        """Parse, extract and check all current documents, then store the result as a new run."""
        with self._sessions() as session:
            case_row = _load_case(session, case_id)
            revision, pack = case_row.revision, self._packs[case_row.domain]
            stored = [
                (document.id, document.doc_type, document.content)
                for document in _documents(session, case_id, with_content=True)
            ]

        # Extraction can take a while, so no transaction is open here.
        try:
            documents = [
                self._reader.read(content, pack.document_specs[doc_type], document_id, doc_type)
                for document_id, doc_type, content in stored
            ]
        except LLMError as error:
            with self._sessions.begin() as session:
                details = {**self._engines(), "error": str(error)}
                _audit(session, case_id, "run_failed", details)
            raise

        case = Case(case_id=case_id, domain=pack.name, documents=documents)
        results = pack.rule_engine.run(case, reference_date)
        decision = decide(results)

        with self._changing(case_id) as (session, case_row):
            if case_row.revision != revision:
                raise ConflictError("The case changed during the run. Run it again.")
            last = session.scalar(
                select(_RunRow.number)
                .where(_RunRow.case_id == case_id)
                .order_by(_RunRow.number.desc())
                .limit(1)
            )
            number = (last or 0) + 1
            session.add(
                _RunRow(
                    case_id=case_id,
                    number=number,
                    created_at=_now(),
                    reference_date=reference_date.isoformat(),
                    extractor=self._reader.extractor_name,
                    decision=decision,
                    documents=_DOCUMENTS.dump_python(documents, mode="json"),
                    results=_RESULTS.dump_python(results, mode="json"),
                )
            )
            case_row.current_run = number
            details = {
                "run": number,
                "reference_date": reference_date.isoformat(),
                **self._engines(),
                "parser_tiers": {
                    document.doc_type: {str(k): v for k, v in document.parser_tier_used.items()}
                    for document in documents
                },
                "decision": decision,
                "statuses": {result.rule_id: result.status for result in results},
            }
            _audit(session, case_id, "run_completed", details)
        return self.get_case(case_id)

    def override_rule(self, case_id: str, rule_id: str, override: RuleOverride) -> CaseState:
        """Record a human verdict next to the machine's and decide the case again.

        Corrected fields are stored with the override. The extracted facts stay as they were read.
        """
        _check_field_names(self._pack_of(case_id), override.corrected_fields)
        with self._changing(case_id) as (session, case):
            run = _current_run(session, case)
            if run is None:
                raise ConflictError("Run the case before overriding a rule.")
            results = _RESULTS.validate_python(run.results)
            result = next((result for result in results if result.rule_id == rule_id), None)
            if result is None:
                raise NotFoundError("Rule not found.")
            previous = effective_status(result)
            result.human_override = {**override.model_dump(), "timestamp": _now()}
            run.results = _RESULTS.dump_python(results, mode="json")
            run.decision = decide(results)
            details = {
                "run": run.number,
                "rule_id": rule_id,
                "from": previous,
                "to": override.status,
                "category": override.category,
                "reason": override.reason,
                "corrected_fields": sorted(override.corrected_fields),  # Names only
                "promote_to_eval": override.promote_to_eval,
                "decision": run.decision,
            }
            _audit(session, case_id, "rule_overridden", details, actor=override.reviewer)
        return self.get_case(case_id)

    def eval_candidates(self) -> list[EvalCandidate]:
        """Overrides that reviewers promoted to regression tests, oldest run first.

        They hold real extracted values, so they must be sanitized before they leave the database.
        """
        with self._sessions() as session:
            rows = session.execute(
                select(_RunRow, _CaseRow.domain)
                .join(_CaseRow, _CaseRow.id == _RunRow.case_id)
                .order_by(_RunRow.id)
            )
            return [
                EvalCandidate(
                    case_id=run.case_id,
                    domain=domain,
                    run=run.number,
                    reference_date=date.fromisoformat(run.reference_date),
                    documents=_DOCUMENTS.validate_python(run.documents),
                    result=result,
                )
                for run, domain in rows
                for result in _RESULTS.validate_python(run.results)
                if result.human_override and result.human_override.get("promote_to_eval")
            ]

    def draft_email(self, case_id: str) -> EmailDraft:
        state = self.get_case(case_id)
        if state.run is None:
            raise ConflictError("Run the case before drafting an email.")
        draft = draft_email(state.rule_results, self._packs[state.domain], self._llm)
        if draft is None:
            raise ConflictError("No failed items to ask the client about.")
        with self._sessions.begin() as session:
            _audit(session, case_id, "email_drafted", {"run": state.run})
        return draft

    def _pack_of(self, case_id: str) -> DomainPack:
        with self._sessions() as session:
            return self._packs[_load_case(session, case_id).domain]

    def _engines(self) -> dict[str, str]:
        return {"extractor": self._reader.extractor_name, "vision": self._reader.vision_name}

    def _check_upload(self, pack: DomainPack, upload: Upload) -> tuple[Upload, str]:
        parsed = parse_pdf(upload.data, detect_tables=False)  # Digital text only, which is free
        doc_type = upload.doc_type or _classify(pack, parsed)
        if doc_type is None and parsed.unreadable_pages:
            doc_type = _classify(pack, self._reader.parse(upload.data))
        if doc_type is None:
            raise UnclearDocumentTypeError(
                "The document type is unclear. Choose it and upload the file again."
            )
        if doc_type not in pack.document_specs:
            raise InvalidInputError(f"Unknown document type: {doc_type}")
        return upload, doc_type

    @contextmanager
    def _changing(self, case_id: str) -> Iterator[tuple[Session, _CaseRow]]:
        """A transaction on one case. It fails if another request changed the case meanwhile."""
        try:
            with self._sessions.begin() as session:
                case = _load_case(session, case_id)
                yield session, case
                case.updated_at = _now()
                # Forces an UPDATE of the case row, which is what checks its revision.
                flag_modified(case, "updated_at")
        except StaleDataError as error:
            raise ConflictError("The case was changed by another request.") from error


# --- Helpers -------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _load_case(session: Session, case_id: str) -> _CaseRow:
    case = session.get(_CaseRow, case_id)
    if case is None:
        raise NotFoundError("Case not found.")
    return case


def _documents(session: Session, case_id: str, with_content: bool = False) -> list[_DocumentRow]:
    """The current documents of a case, leaving out superseded versions."""
    query = (
        select(_DocumentRow)
        .where(_DocumentRow.case_id == case_id, _DocumentRow.superseded_at.is_(None))
        .order_by(_DocumentRow.doc_type)
    )
    if not with_content:
        query = query.options(defer(_DocumentRow.content))
    return list(session.scalars(query))


def _current_run(session: Session, case: _CaseRow) -> _RunRow | None:
    if case.current_run is None:
        return None
    return session.scalars(
        select(_RunRow).where(_RunRow.case_id == case.id, _RunRow.number == case.current_run)
    ).one()


def _title(pack: DomainPack, run: _RunRow) -> str | None:
    values = {
        f"{document.doc_type}.{field.field_name}": field.value
        for document in _DOCUMENTS.validate_python(run.documents)
        for field in document.fields
    }
    return next((str(values[name]) for name in pack.title_fields if values.get(name)), None)


def _classify(pack: DomainPack, parsed: ParsedDocument) -> str | None:
    text = parsed.text.casefold()
    matches = [
        doc_type
        for doc_type, spec in pack.document_specs.items()
        if all(keyword in text for keyword in spec.classify_keywords)
    ]
    return matches[0] if len(matches) == 1 else None


def _check_field_names(pack: DomainPack, names: Iterable[str]) -> None:
    """A typo here would otherwise end up in a regression test."""
    for name in names:
        try:
            pack.resolve_field(name)
        except ValueError as error:
            raise InvalidInputError(str(error)) from None


def _audit(
    session: Session,
    case_id: str,
    action: str,
    details: dict[str, Any],
    actor: str = SYSTEM_ACTOR,
) -> None:
    session.add(
        _AuditRow(case_id=case_id, timestamp=_now(), actor=actor, action=action, details=details)
    )
    logger.info("%s case=%s", action, case_id)


def _state(session: Session, case: _CaseRow) -> CaseState:
    run = _current_run(session, case)
    extracted = {
        document.document_id: document
        for document in (_DOCUMENTS.validate_python(run.documents) if run else [])
    }
    events = session.scalars(
        select(_AuditRow).where(_AuditRow.case_id == case.id).order_by(_AuditRow.id)
    )
    return CaseState(
        case_id=case.id,
        domain=case.domain,
        created_at=case.created_at,
        run=run.number if run else None,
        reference_date=date.fromisoformat(run.reference_date) if run else None,
        decision=run.decision if run else None,
        documents=[
            DocumentState(
                document_id=row.id,
                doc_type=row.doc_type,
                filename=row.filename,
                uploaded_at=row.uploaded_at,
                **(
                    extracted[row.id].model_dump(exclude={"document_id", "doc_type"})
                    if row.id in extracted
                    else {}
                ),
            )
            for row in _documents(session, case.id)
        ],
        rule_results=_RESULTS.validate_python(run.results) if run else [],
        audit_log=[
            AuditEvent(
                timestamp=event.timestamp,
                actor=event.actor,
                action=event.action,
                details=event.details,
            )
            for event in events
        ],
    )
