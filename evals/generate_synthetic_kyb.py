"""Generate 17 synthetic KYB cases: PDFs plus a golden.json with the ground truth.

All companies, people and account numbers are invented. Output is reproducible byte for
byte, because document dates are counted back from a fixed reference date and the noise on the
two degraded scans comes from a fixed seed.

The golden file of a scan also holds ``mock_transcript``: what a vision model might return for
its pages, so that the pipeline can be evaluated offline.

Usage: python evals/generate_synthetic_kyb.py [--output-dir evals/dataset]
"""

import argparse
import io
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import pymupdf
from PIL import Image, ImageChops, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import getAscentDescent, stringWidth
from reportlab.pdfgen.canvas import Canvas

from backend.core.extractor import PAGE_ONLY_CONFIDENCE_CAP
from backend.core.llm.vision import VisionLine, VisionPage
from backend.core.schemas import FULL_PAGE, Document, EvidenceSpan, ExtractedField
from backend.domains.kyb.schemas import BankStatement, CompanyRegistry, Shareholder, UboDeclaration
from backend.domains.kyb.validators import load_ruleset

REFERENCE_DATE = date(2026, 6, 30)
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "dataset"
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 60
NOTICE = "SYNTHETIC TEST DOCUMENT - NOT A REAL RECORD"
SCAN_DPI = 150


@dataclass(frozen=True)
class ScanStyle:
    """How one document is degraded, and how well the mock vision model reads the result."""

    vision_confidence: float
    noise: float  # Standard deviation in grey levels (0-255)
    rotation: float = 0.0  # Degrees, counter-clockwise
    blur: float = 0.0  # Radius in pixels
    grey_range: tuple[int, int] = (0, 255)  # What black and white turn into
    stamp: str | None = None
    misreadings: dict[str, str] = field(default_factory=dict)  # Printed text -> transcribed text


@dataclass(frozen=True)
class Scenario:
    case_id: str
    description: str
    registry: CompanyRegistry
    ubo: UboDeclaration
    bank: BankStatement | None
    # Every rule that should not pass, with its expected status.
    findings: dict[str, str] = field(default_factory=dict)
    scans: dict[str, ScanStyle] = field(default_factory=dict)  # By doc_type

    @property
    def expected_decision(self) -> str:
        if "FAIL" in self.findings.values():
            return "REJECTED"
        return "MANUAL_REVIEW" if self.findings else "APPROVED"


# --- Scenario data -------------------------------------------------------------------


def _days_before(days: int) -> date:
    return REFERENCE_DATE - timedelta(days=days)


def _danish_iban(bban: str) -> str:
    """Return a grouped IBAN with correct check digits for a 14-digit account number."""
    check = 98 - int(f"{bban}132000") % 97  # "DK00" moved to the end: D=13, K=20
    compact = f"DK{check:02d}{bban}"
    return " ".join(compact[start : start + 4] for start in range(0, len(compact), 4))


def _with_wrong_last_digit(iban: str) -> str:
    return iban[:-1] + str((int(iban[-1]) + 1) % 10)


def _owner(name: str, pct: float, dob: date | None, nationality: str = "Danish") -> Shareholder:
    return Shareholder(full_name=name, ownership_pct=pct, dob=dob, nationality=nationality)


ANNA = _owner("Anna Testesen", 60.0, date(1980, 2, 14))
BO = _owner("Bo Prøvemand", 40.0, date(1975, 9, 3), "Swedish")


def _scenario(
    number: int,
    slug: str,
    description: str,
    company: str,
    address: str,
    *,
    owners: Sequence[Shareholder] = (ANNA, BO),
    bank_name: str | None = None,
    bank_address: str | None = None,
    statement_age: int = 20,
    registry_age: int = 45,
    valid_iban: bool = True,
    with_bank: bool = True,
    findings: dict[str, str] | None = None,
    scans: dict[str, ScanStyle] | None = None,
) -> Scenario:
    """Build a consistent case; keyword arguments inject one deviation each."""
    iban = _danish_iban(f"9999{number:010d}")
    bank = BankStatement(
        account_holder_name=bank_name or company,
        iban=iban if valid_iban else _with_wrong_last_digit(iban),
        billing_address=bank_address or address,
        statement_date=_days_before(statement_age),
        currency="DKK",
    )
    return Scenario(
        case_id=f"case_{number:02d}_{slug}",
        description=description,
        registry=CompanyRegistry(
            company_name=company,
            registration_number=f"{99000000 + number}",
            registered_address=address,
            incorporation_date=date(2009 + number, 3, 15),
            issue_date=_days_before(registry_age),
            directors=["Anna Testesen", "Carla Eksempel"],
        ),
        ubo=UboDeclaration(
            company_name=company, declaration_date=_days_before(30), shareholders=list(owners)
        ),
        bank=bank if with_bank else None,
        findings=findings or {},
        scans=scans or {},
    )


def build_scenarios() -> list[Scenario]:
    anna_dob, bo_dob = ANNA.dob, BO.dob
    return [
        # Clean cases. 03 to 05 sit just inside a rule's limit to catch false alarms.
        _scenario(
            1,
            "clean_single_owner",
            "One owner holds 100%.",
            "Fjordlys Analyse ApS",
            "Prøvevej 4, 8000 Aarhus C",
            owners=[_owner("Anna Testesen", 100.0, anna_dob)],
        ),
        _scenario(
            2,
            "clean_two_owners",
            "Two fully identified owners.",
            "Blåbær Logistik A/S",
            "Eksempelgade 12, 5000 Odense C",
        ),
        _scenario(
            3,
            "clean_oldest_allowed_documents",
            "Bank statement is exactly 90 days old and registry extract exactly 180.",
            "Klitrose Consulting ApS",
            "Testalle 7, 9000 Aalborg",
            statement_age=90,
            registry_age=180,
        ),
        _scenario(
            4,
            "clean_rounded_thirds",
            "Three owners with rounded thirds that still sum to 100%.",
            "Trekant Design Ltd",
            "Prøvevej 33, 6000 Kolding",
            owners=[
                _owner("Anna Testesen", 33.33, anna_dob),
                _owner("Bo Prøvemand", 33.33, bo_dob, "Swedish"),
                _owner("Dina Mønster", 33.34, date(1990, 12, 1), "Norwegian"),
            ],
        ),
        _scenario(
            5,
            "clean_minor_owner_without_dob",
            "An owner below 25% has no date of birth, which is allowed.",
            "Solsort Software Inc",
            "Eksempelgade 5, 2300 København S",
            owners=[
                _owner("Anna Testesen", 75.01, anna_dob),
                _owner("Bo Prøvemand", 24.99, None, "Swedish"),
            ],
        ),
        # Adversarial cases, one trap each.
        _scenario(
            6,
            "expired_bank_statement",
            "Bank statement is 95 days old.",
            "Vestenvind Energi ApS",
            "Testalle 21, 6700 Esbjerg",
            statement_age=95,
            findings={"KYB_006_BANK_FRESHNESS": "FAIL"},
        ),
        _scenario(
            7,
            "ubo_sum_98_5",
            "Ownership sums to 98.5%.",
            "Halvmåne Invest A/S",
            "Prøvevej 98, 4000 Roskilde",
            owners=[
                _owner("Anna Testesen", 58.5, anna_dob),
                _owner("Bo Prøvemand", 40.0, bo_dob, "Swedish"),
            ],
            findings={"KYB_004_UBO_SUM": "FAIL"},
        ),
        _scenario(
            8,
            "missing_dob_30pct_owner",
            "A 30% owner has no date of birth.",
            "Rav & Sand ApS",
            "Eksempelgade 30, 7100 Vejle",
            owners=[
                _owner("Anna Testesen", 70.0, anna_dob),
                _owner("Bo Prøvemand", 30.0, None, "Swedish"),
            ],
            findings={"KYB_005_UBO_THRESHOLD": "FAIL"},
        ),
        _scenario(
            9,
            "address_house_number",
            "House number differs between registry (16) and bank (18).",
            "Havblik Rådgivning ApS",
            "Havnevej 16, 2100 København Ø",
            bank_address="Havnevej 18, 2100 København Ø",
            findings={"KYB_003_ADDRESS_MATCH": "REVIEW_NEEDED"},
        ),
        _scenario(
            10,
            "invalid_iban",
            "The last IBAN digit is wrong, so the checksum fails.",
            "Kompas Handel Ltd",
            "Testalle 10, 8700 Horsens",
            valid_iban=False,
            findings={"KYB_008_IBAN_VALIDITY": "FAIL"},
        ),
        _scenario(
            11,
            "missing_bank_statement",
            "No bank statement was supplied, so rules that need it cannot be evaluated.",
            "Tomrum Studio ApS",
            "Prøvevej 11, 9900 Frederikshavn",
            with_bank=False,
            findings={
                "KYB_001_MISSING_DOCS": "FAIL",
                "KYB_002_COMPANY_NAME": "REVIEW_NEEDED",
                "KYB_003_ADDRESS_MATCH": "REVIEW_NEEDED",
                "KYB_006_BANK_FRESHNESS": "REVIEW_NEEDED",
                "KYB_008_IBAN_VALIDITY": "REVIEW_NEEDED",
            },
        ),
        _scenario(
            12,
            "company_suffix_variation",
            "Bank writes the name in capitals without its suffix. This must not raise an alarm.",
            "Nordic Tech ApS",
            "Eksempelgade 42, 2200 København N",
            bank_name="NORDIC TECH",
        ),
        _scenario(
            13,
            "stale_registry_extract",
            "Registry extract is 181 days old, one day over the limit.",
            "Gammel Dansk Data A/S",
            "Testalle 181, 3000 Helsingør",
            registry_age=181,
            findings={"KYB_007_REGISTRY_FRESHNESS": "FAIL"},
        ),
        _scenario(
            14,
            "different_company",
            "The bank account belongs to a different company.",
            "Polarstjerne Shipping ApS",
            "Prøvevej 14, 7400 Herning",
            bank_name="Grønne Marker Holding ApS",
            findings={"KYB_002_COMPANY_NAME": "FAIL"},
        ),
        _scenario(
            15,
            "conflicting_legal_form",
            "Bank names an A/S while the other documents name an ApS: possibly another entity.",
            "Nordic Tech ApS",
            "Eksempelgade 15, 8800 Viborg",
            bank_name="Nordic Tech A/S",
            findings={"KYB_002_COMPANY_NAME": "REVIEW_NEEDED"},
        ),
        # Degraded scans. The facts are clean, but nothing confirms what a vision model reads.
        _scenario(
            16,
            "scanned_bank_statement",
            "Bank statement is a rotated, noisy scan with a stamp across it.",
            "Skovbryn Teknik ApS",
            "Testalle 16, 4600 Køge",
            findings={"KYB_009_LOW_CONFIDENCE": "REVIEW_NEEDED"},
            scans={
                "bank_statement": ScanStyle(
                    vision_confidence=0.95, noise=10, rotation=2.5, stamp="CONFIDENTIAL"
                )
            },
        ),
        _scenario(
            17,
            "blurry_ubo_table",
            "Ownership table is a blurry, low-contrast scan. The mock vision model misreads 40%.",
            "Tågebanke Data ApS",
            "Prøvevej 17, 4800 Nykøbing F",
            findings={"KYB_009_LOW_CONFIDENCE": "REVIEW_NEEDED"},
            scans={
                "ubo_declaration": ScanStyle(
                    vision_confidence=0.55,
                    noise=14,
                    blur=1.6,
                    grey_range=(135, 215),
                    misreadings={"40.0%": "10.0%"},
                )
            },
        ),
    ]


# --- PDF drawing ---------------------------------------------------------------------


class _PdfWriter:
    """Draws text and records where each ground-truth value was placed.

    ``y`` is the text baseline in points from the top of the page.
    """

    def __init__(self, document_id: str, doc_type: str, title: str):
        self._buffer = io.BytesIO()
        self._canvas = _new_canvas(self._buffer, title)
        self._page = 1
        self._document_id = document_id
        self._doc_type = doc_type
        self.fields: list[ExtractedField] = []
        self._printed: list[tuple[int, float, float, str]] = []  # page, y, x, text
        self._stamps: list[tuple[int, str]] = []
        self._draw_notice()

    def _draw_notice(self) -> None:
        self.text(MARGIN, PAGE_HEIGHT - 30, NOTICE, size=8)

    def text(self, x: float, y: float, text: str, *, size: float = 10, bold: bool = False) -> None:
        self._canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        self._canvas.drawString(x, PAGE_HEIGHT - y, text)
        self._printed.append((self._page, y, x, text))

    def stamp(self, text: str) -> None:
        """Print large slanted text across the upper half of the current page."""
        self._canvas.saveState()
        self._canvas.translate(110, PAGE_HEIGHT - 270)
        self._canvas.rotate(25)
        self._canvas.setFont("Helvetica-Bold", 46)
        self._canvas.setFillGray(0.35, alpha=0.4)
        self._canvas.drawString(0, 0, text)
        self._canvas.restoreState()
        self._stamps.append((self._page, text))

    def rule(self, y: float) -> None:
        self._canvas.line(MARGIN, PAGE_HEIGHT - y, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - y)

    def value(
        self, x: float, y: float, name: str, value: Any, *, suffix: str = "", size: float = 10
    ) -> None:
        """Draw a ground-truth value, or a placeholder with no evidence if it is None."""
        if value is None:
            self.text(x, y, "Not provided", size=size)
            self.fields.append(ExtractedField(field_name=name, value=None, confidence=1.0))
            return
        quote = f"{value}{suffix}"
        self.text(x, y, quote, size=size)
        ascent, descent = getAscentDescent("Helvetica", size)
        evidence = EvidenceSpan(
            document_id=self._document_id,
            doc_type=self._doc_type,
            page=self._page,
            bbox=[
                round(x / PAGE_WIDTH, 6),
                round((y - ascent) / PAGE_HEIGHT, 6),
                round((x + stringWidth(quote, "Helvetica", size)) / PAGE_WIDTH, 6),
                round((y - descent) / PAGE_HEIGHT, 6),
            ],
            quote=quote,
        )
        stored = value.isoformat() if isinstance(value, date) else value
        self.fields.append(
            ExtractedField(field_name=name, value=stored, confidence=1.0, evidence=evidence)
        )

    def next_page(self) -> None:
        self._canvas.showPage()
        self._page += 1
        self._draw_notice()

    def save(self) -> bytes:
        self._canvas.save()
        return self._buffer.getvalue()

    def transcript(self, style: ScanStyle) -> list[VisionPage]:
        """What the mock vision model returns: every page from top to bottom, stamps last."""
        printed = [(page, text) for page, _, _, text in sorted(self._printed)] + self._stamps
        return [
            VisionPage(
                lines=[
                    VisionLine(
                        text=style.misreadings.get(text, text), confidence=style.vision_confidence
                    )
                    for page, text in printed
                    if page == number
                ]
            )
            for number in range(1, self._page + 1)
        ]


def _new_canvas(buffer: io.BytesIO, title: str) -> Canvas:
    canvas = Canvas(buffer, pagesize=A4, invariant=1)
    canvas.setTitle(title)
    canvas.setSubject(NOTICE)
    return canvas


def _as_scan(pdf: bytes, title: str, style: ScanStyle) -> bytes:
    """Replace every page by a degraded picture of itself, so that no text is left."""
    buffer = io.BytesIO()
    canvas = _new_canvas(buffer, title)
    with pymupdf.open(stream=pdf, filetype="pdf") as source:
        for page in source:
            pixels = page.get_pixmap(dpi=SCAN_DPI, colorspace=pymupdf.csGRAY)
            image = Image.frombytes("L", (pixels.width, pixels.height), pixels.samples)
            jpeg = io.BytesIO()
            _degrade(image, style, seed=page.number).save(jpeg, "JPEG", quality=60)
            jpeg.seek(0)
            canvas.drawImage(ImageReader(jpeg), 0, 0, PAGE_WIDTH, PAGE_HEIGHT)
            canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def _degrade(image: Image.Image, style: ScanStyle, seed: int) -> Image.Image:
    image = image.rotate(style.rotation, resample=Image.Resampling.BICUBIC, fillcolor=255)
    image = image.filter(ImageFilter.GaussianBlur(style.blur))
    black, white = style.grey_range
    image = image.point([round(black + (white - black) * level / 255) for level in range(256)])

    # Turns uniform random bytes into Gaussian noise around 128, which is then subtracted again.
    gaussian = NormalDist(128, style.noise)
    levels = [min(max(round(gaussian.inv_cdf((n + 0.5) / 256)), 0), 255) for n in range(256)]
    random_bytes = random.Random(seed).randbytes(image.width * image.height)
    noise = Image.frombytes("L", image.size, random_bytes).point(levels)
    return ImageChops.add(image, noise, scale=1, offset=-128)


def _draw_registry(pdf: _PdfWriter, facts: CompanyRegistry) -> None:
    pdf.text(MARGIN, 80, "Central Business Register (Test)", size=18, bold=True)
    pdf.text(MARGIN, 102, "Company registry extract", size=12)
    pdf.rule(115)
    rows = [
        ("Company name", "company_name", facts.company_name),
        ("Registration number", "registration_number", facts.registration_number),
        ("Registered address", "registered_address", facts.registered_address),
        ("Date of incorporation", "incorporation_date", facts.incorporation_date),
        ("Extract issued on", "issue_date", facts.issue_date),
    ]
    for index, (label, name, value) in enumerate(rows):
        y = 150 + index * 28
        pdf.text(MARGIN, y, label, bold=True)
        pdf.value(230, y, name, value)
    pdf.text(MARGIN, 320, "Continued on page 2: management.")

    pdf.next_page()
    pdf.text(MARGIN, 80, "Management", size=14, bold=True)
    pdf.rule(92)
    for index, director in enumerate(facts.directors):
        y = 120 + index * 24
        pdf.text(MARGIN, y, "Director")
        pdf.value(230, y, f"directors[{index}]", director)


def _draw_ubo(pdf: _PdfWriter, facts: UboDeclaration) -> None:
    pdf.text(MARGIN, 80, "Declaration of beneficial ownership", size=16, bold=True)
    pdf.text(MARGIN, 120, "The undersigned declares the following shareholders of:")
    pdf.value(MARGIN, 142, "company_name", facts.company_name, size=13)

    columns = {"full_name": 60, "ownership_pct": 220, "dob": 310, "nationality": 420}
    headers = ["Full name", "Ownership", "Date of birth", "Nationality"]
    for x, header in zip(columns.values(), headers, strict=True):
        pdf.text(x, 190, header, bold=True)
    pdf.rule(198)
    for index, holder in enumerate(facts.shareholders):
        y = 220 + index * 24
        for name, x in columns.items():
            suffix = "%" if name == "ownership_pct" else ""
            field_name = f"shareholders[{index}].{name}"
            pdf.value(x, y, field_name, getattr(holder, name), suffix=suffix)

    y = 260 + len(facts.shareholders) * 24
    pdf.text(MARGIN, y, "Declared on")
    pdf.value(140, y, "declaration_date", facts.declaration_date)
    pdf.text(MARGIN, y + 60, "Signature: ______________________")


def _draw_bank_statement(pdf: _PdfWriter, facts: BankStatement) -> None:
    # The bank's own address and the transaction dates are decoys for the extractor.
    pdf.text(MARGIN, 70, "TESTBANKEN", size=20, bold=True)
    pdf.text(MARGIN, 86, "Bankgade 1, 1000 København K", size=8)
    pdf.value(MARGIN, 130, "account_holder_name", facts.account_holder_name)
    pdf.value(MARGIN, 146, "billing_address", facts.billing_address)

    pdf.text(340, 130, "Statement date", bold=True)
    pdf.value(430, 130, "statement_date", facts.statement_date)
    pdf.text(340, 146, "Currency", bold=True)
    pdf.value(430, 146, "currency", facts.currency)
    pdf.text(MARGIN, 190, "IBAN", bold=True)
    pdf.value(100, 190, "iban", facts.iban)

    for x, header in ((60, "Date"), (160, "Description"), (430, "Amount")):
        pdf.text(x, 230, header, bold=True)
    pdf.rule(238)
    transactions = [
        (12, "Customer payment", "18,500.00"),
        (8, "Office rent", "-7,200.00"),
        (3, "Card fee", "-45.00"),
    ]
    for index, (days, description, amount) in enumerate(transactions):
        y = 258 + index * 20
        if facts.statement_date:
            pdf.text(60, y, (facts.statement_date - timedelta(days=days)).isoformat())
        pdf.text(160, y, description)
        pdf.text(430, y, amount)


# --- Dataset -------------------------------------------------------------------------


def _write_document(
    case_dir: Path, case_id: str, doc_type: str, facts: Any, style: ScanStyle | None
) -> dict[str, Any]:
    title, draw = {
        "company_registry": ("Company registry extract", _draw_registry),
        "ubo_declaration": ("Beneficial ownership declaration", _draw_ubo),
        "bank_statement": ("Bank statement", _draw_bank_statement),
    }[doc_type]
    document_id = f"{case_id}_{doc_type}"
    filename = f"{doc_type}.pdf"
    pdf = _PdfWriter(document_id, doc_type, title)
    draw(pdf, facts)
    if style and style.stamp:
        pdf.stamp(style.stamp)
    data = pdf.save()
    fields, extra = pdf.fields, {}
    if style:
        data = _as_scan(data, title, style)
        fields = [_without_position(field) for field in fields]
        extra = {"mock_transcript": [page.model_dump() for page in pdf.transcript(style)]}
    (case_dir / filename).write_bytes(data)
    document = Document(document_id=document_id, doc_type=doc_type, fields=fields)
    return {"filename": filename, **document.model_dump(mode="json"), **extra}


def _without_position(field: ExtractedField) -> ExtractedField:
    """The best that can be expected from a scan: the right value, for a person to confirm."""
    if field.evidence is None:
        return field
    evidence = field.evidence.model_copy(
        update={"bbox": list(FULL_PAGE), "provenance_mode": "page_only"}
    )
    return field.model_copy(update={"evidence": evidence, "confidence": PAGE_ONLY_CONFIDENCE_CAP})


def write_case(scenario: Scenario, output_dir: Path) -> Path:
    case_dir = output_dir / scenario.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    facts_by_type = {
        "company_registry": scenario.registry,
        "ubo_declaration": scenario.ubo,
        "bank_statement": scenario.bank,
    }
    golden = {
        "case_id": scenario.case_id,
        "domain": "kyb",
        "description": scenario.description,
        "reference_date": REFERENCE_DATE.isoformat(),
        "expected_decision": scenario.expected_decision,
        "expected_rules": {rule.rule_id: "PASS" for rule in load_ruleset()} | scenario.findings,
        "documents": [
            _write_document(
                case_dir, scenario.case_id, doc_type, facts, scenario.scans.get(doc_type)
            )
            for doc_type, facts in facts_by_type.items()
            if facts is not None
        ],
    }
    text = json.dumps(golden, indent=2, ensure_ascii=False) + "\n"
    (case_dir / "golden.json").write_text(text, encoding="utf-8")
    return case_dir


def generate_dataset(output_dir: Path) -> list[Path]:
    return [write_case(scenario, output_dir) for scenario in build_scenarios()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic KYB dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    output_dir = parser.parse_args(argv).output_dir
    case_dirs = generate_dataset(output_dir)
    pdf_count = sum(len(list(case_dir.glob("*.pdf"))) for case_dir in case_dirs)
    print(f"Wrote {len(case_dirs)} cases ({pdf_count} PDFs) to {output_dir}")


if __name__ == "__main__":
    main()
