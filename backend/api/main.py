"""FastAPI routes for the verification pipeline.

Run locally: uvicorn backend.api.main:app --reload

Settings (environment variables):
- DATABASE_URL: defaults to a SQLite file, kyb.db, in the working directory.
- LLM_PROVIDER: mock (default, offline), anthropic, bedrock or openai.
- LLM_MODEL: model id; required for bedrock and openai.
- VISION_PROVIDER and VISION_MODEL: the same for pages that need a vision model.
- VISION_BASE_URL and VISION_API_KEY: another OpenAI-compatible service for provider openai.

Layout OCR is used if Docling is installed. The web interface is served at / once it has been
built in frontend/dist.
"""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.core.case_manager import (
    DEFAULT_DATABASE_URL,
    CaseManager,
    CaseState,
    CaseSummary,
    ConflictError,
    InvalidInputError,
    NotFoundError,
    UnclearDocumentTypeError,
    Upload,
)
from backend.core.docling_ocr import create_ocr
from backend.core.email_drafter import EmailDraft
from backend.core.feedback import DEFAULT_FEEDBACK_DIR, ExportReport, export_overrides
from backend.core.llm.client import LLMError, create_llm
from backend.core.llm.vision import create_vision
from backend.core.parser import ParseError
from backend.core.schemas import RuleOverride
from backend.domains.kyb.pack import KYB_PACK
from backend.domains.registry import PACKS

DEFAULT_FRONTEND_DIR = Path(__file__).parents[2] / "frontend" / "dist"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

ERROR_STATUS: dict[type[Exception], int] = {
    NotFoundError: 404,
    ConflictError: 409,
    InvalidInputError: 422,
    ParseError: 422,
    LLMError: 502,
}


class CreateCaseRequest(BaseModel):
    domain: str = KYB_PACK.name


class RunRequest(BaseModel):
    # Freshness rules count back from this date; recorded with the run. Defaults to today (UTC).
    reference_date: date | None = None


def _manager_from_environment() -> CaseManager:
    env = os.environ.get
    return CaseManager(
        env("DATABASE_URL", DEFAULT_DATABASE_URL),
        PACKS,
        llm=create_llm(env("LLM_PROVIDER", "mock"), env("LLM_MODEL")),
        ocr=create_ocr(),
        vision=create_vision(
            env("VISION_PROVIDER", "mock"),
            env("VISION_MODEL"),
            env("VISION_BASE_URL"),
            env("VISION_API_KEY"),
        ),
    )


def _get_manager(request: Request) -> CaseManager:
    return request.app.state.manager


Manager = Annotated[CaseManager, Depends(_get_manager)]


def create_app(
    manager: CaseManager | None = None,
    feedback_dir: Path = DEFAULT_FEEDBACK_DIR,
    frontend_dir: Path = DEFAULT_FRONTEND_DIR,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.manager = manager or _manager_from_environment()
        yield

    app = FastAPI(title="Financial Document Intelligence Platform", lifespan=lifespan)
    for error_type in ERROR_STATUS:
        app.add_exception_handler(error_type, _handle_error)

    # The handlers are plain functions, so FastAPI runs this blocking work in a thread pool.

    @app.post("/api/cases", status_code=201)
    def create_case(manager: Manager, body: CreateCaseRequest | None = None) -> CaseState:
        return manager.create_case((body or CreateCaseRequest()).domain)

    @app.get("/api/cases")
    def list_cases(manager: Manager) -> list[CaseSummary]:
        return manager.list_cases()

    @app.get("/api/cases/{case_id}")
    def get_case(case_id: str, manager: Manager) -> CaseState:
        return manager.get_case(case_id)

    @app.post("/api/cases/{case_id}/documents", status_code=201)
    def upload_documents(
        case_id: str,
        manager: Manager,
        files: list[UploadFile],
        doc_type: Annotated[str | None, Form()] = None,
    ) -> CaseState:
        if doc_type and len(files) > 1:
            raise InvalidInputError("A doc_type can only be given for a single file.")
        uploads = [Upload(file.filename or "", _read(file), doc_type) for file in files]
        return manager.add_documents(case_id, uploads)

    @app.post("/api/cases/{case_id}/run")
    def run_case(case_id: str, manager: Manager, body: RunRequest | None = None) -> CaseState:
        given = body.reference_date if body else None
        return manager.run(case_id, given or datetime.now(UTC).date())

    @app.post("/api/cases/{case_id}/rules/{rule_id}/override")
    def override_rule(
        case_id: str, rule_id: str, body: RuleOverride, manager: Manager
    ) -> CaseState:
        return manager.override_rule(case_id, rule_id, body)

    @app.post("/api/cases/{case_id}/draft-email")
    def draft_email(case_id: str, manager: Manager) -> EmailDraft:
        return manager.draft_email(case_id)

    @app.get("/api/cases/{case_id}/documents/{doc_id}/file")
    def get_document_file(case_id: str, doc_id: str, manager: Manager) -> Response:
        return Response(
            manager.get_document_file(case_id, doc_id),
            media_type="application/pdf",
            headers={"X-Content-Type-Options": "nosniff"},
        )

    @app.post("/api/evals/export-overrides")
    def export_promoted_overrides(manager: Manager) -> ExportReport:
        return export_overrides(manager.eval_candidates(), PACKS, feedback_dir)

    # Last, because it answers every path that no route above has claimed.
    if frontend_dir.is_dir():
        app.mount("/", _Frontend(directory=frontend_dir, html=True))
    return app


class _Frontend(StaticFiles):
    """Lets browsers keep files, but makes them ask whether a newer build exists."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _read(file: UploadFile) -> bytes:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Files may be at most {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
    return data


def _handle_error(request: Request, error: Exception) -> JSONResponse:
    status = next(code for kind, code in ERROR_STATUS.items() if isinstance(error, kind))
    content = {"detail": str(error)}
    if isinstance(error, UnclearDocumentTypeError):
        content["code"] = error.code
    return JSONResponse(content, status_code=status)


app = create_app()
