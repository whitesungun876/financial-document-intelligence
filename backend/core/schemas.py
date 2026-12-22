"""Domain-agnostic data structures that every domain pack maps into."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

RuleStatus = Literal["PASS", "FAIL", "REVIEW_NEEDED"]
Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
UnitInterval = Annotated[float, Field(ge=0.0, le=1.0)]
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# exact_bbox: the PDF's own text. ocr_snapped_bbox: a box measured by OCR or a scan's text layer.
# page_only: a vision model read the text, but nothing confirms where on the page it is.
ProvenanceMode = Literal["exact_bbox", "ocr_snapped_bbox", "page_only"]
FULL_PAGE = (0.0, 0.0, 1.0, 1.0)

ParserTier = Literal["digital_fast", "layout_ocr", "vlm_vision"]
OverrideCategory = Literal[
    "EXTRACTION_ERROR", "FALSE_POSITIVE_RULE", "POLICY_EXCEPTION", "DOCUMENT_QUALITY"
]


class EvidenceSpan(BaseModel):
    """Where a value was read from. The bbox origin is the top-left corner of the page."""

    document_id: str
    doc_type: str
    page: int = Field(ge=1)  # 1-indexed
    bbox: list[UnitInterval] = Field(min_length=4, max_length=4)  # [x0, y0, x1, y1]
    quote: str  # Exact text inside the bbox
    provenance_mode: ProvenanceMode = "exact_bbox"

    @model_validator(mode="after")
    def _bbox_encloses_an_area(self) -> "EvidenceSpan":
        x0, y0, x1, y1 = self.bbox
        if x0 >= x1 or y0 >= y1:
            raise ValueError("bbox must satisfy x0 < x1 and y0 < y1")
        if self.provenance_mode == "page_only" and tuple(self.bbox) != FULL_PAGE:
            raise ValueError("page_only evidence must span the full page")
        return self


class ExtractedField(BaseModel):
    field_name: str
    value: Any = None  # Explicit null if missing
    confidence: UnitInterval
    # Hard signals behind the confidence: grounding_match, ocr_conf, format_valid
    confidence_signals: dict[str, Any] = Field(default_factory=dict)
    evidence: EvidenceSpan | None = None


class Document(BaseModel):
    """One document of a case.

    List items are stored as indexed fields, e.g. ``shareholders[0].dob``, so that every
    leaf value keeps its own confidence and evidence.
    """

    document_id: str
    doc_type: str
    fields: list[ExtractedField] = Field(default_factory=list)
    # How each page was read and why, by page number
    parser_tier_used: dict[int, ParserTier] = Field(default_factory=dict)
    routing_reasons: dict[int, list[str]] = Field(default_factory=dict)
    unreadable_pages: list[int] = Field(default_factory=list)  # No engine could read these

    @model_validator(mode="after")
    def _field_names_are_unique(self) -> "Document":
        names = [field.field_name for field in self.fields]
        if len(names) != len(set(names)):
            raise ValueError("field names must be unique within a document")
        return self

    def field(self, name: str) -> ExtractedField | None:
        return next((field for field in self.fields if field.field_name == name), None)


class Case(BaseModel):
    case_id: str
    domain: str
    documents: list[Document] = Field(default_factory=list)

    def documents_of_type(self, doc_type: str) -> list[Document]:
        return [document for document in self.documents if document.doc_type == doc_type]


class RuleDefinition(BaseModel):
    """One entry of a domain pack's ruleset.json."""

    rule_id: str
    rule_name: str
    type: str
    severity: Severity
    evaluator: str  # Name of the domain function that decides the rule
    params: dict[str, Any] = Field(default_factory=dict)


class RuleResult(BaseModel):
    rule_id: str
    rule_name: str
    status: RuleStatus
    severity: Severity
    message: str
    evidences: list[EvidenceSpan] = Field(default_factory=list)  # 2+ spans for conflicts
    human_override: dict[str, Any] | None = None  # A RuleOverride plus its timestamp


class RuleOverride(BaseModel):
    """A reviewer's structured verdict on one rule."""

    model_config = ConfigDict(extra="forbid")

    status: RuleStatus
    category: OverrideCategory
    reason: NonBlank
    reviewer: NonBlank
    # By field name, or by "doc_type.field_name" where several documents have that field
    corrected_fields: dict[str, str | float | None] = Field(default_factory=dict)
    promote_to_eval: bool = False

    @model_validator(mode="after")
    def _exceptions_are_never_promoted(self) -> "RuleOverride":
        if self.promote_to_eval and self.category == "POLICY_EXCEPTION":
            raise ValueError("a POLICY_EXCEPTION applies to one case and cannot be promoted")
        return self
