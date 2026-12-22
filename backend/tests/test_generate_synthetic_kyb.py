from datetime import date

import pymupdf
import pytest
from PIL import Image, ImageChops, ImageStat

from backend.core.parser import parse_pdf
from backend.core.schemas import Case
from backend.domains.kyb.validators import EVALUATORS, load_ruleset
from evals.generate_synthetic_kyb import ScanStyle, _degrade, generate_dataset, main

# Every expected non-PASS verdict, written out by hand from SPEC.md.
EXPECTED_FINDINGS = {
    "case_01_clean_single_owner": {},
    "case_02_clean_two_owners": {},
    "case_03_clean_oldest_allowed_documents": {},
    "case_04_clean_rounded_thirds": {},
    "case_05_clean_minor_owner_without_dob": {},
    "case_06_expired_bank_statement": {"KYB_006_BANK_FRESHNESS": "FAIL"},
    "case_07_ubo_sum_98_5": {"KYB_004_UBO_SUM": "FAIL"},
    "case_08_missing_dob_30pct_owner": {"KYB_005_UBO_THRESHOLD": "FAIL"},
    "case_09_address_house_number": {"KYB_003_ADDRESS_MATCH": "REVIEW_NEEDED"},
    "case_10_invalid_iban": {"KYB_008_IBAN_VALIDITY": "FAIL"},
    "case_11_missing_bank_statement": {
        "KYB_001_MISSING_DOCS": "FAIL",
        "KYB_002_COMPANY_NAME": "REVIEW_NEEDED",
        "KYB_003_ADDRESS_MATCH": "REVIEW_NEEDED",
        "KYB_006_BANK_FRESHNESS": "REVIEW_NEEDED",
        "KYB_008_IBAN_VALIDITY": "REVIEW_NEEDED",
    },
    "case_12_company_suffix_variation": {},
    "case_13_stale_registry_extract": {"KYB_007_REGISTRY_FRESHNESS": "FAIL"},
    "case_14_different_company": {"KYB_002_COMPANY_NAME": "FAIL"},
    "case_15_conflicting_legal_form": {"KYB_002_COMPANY_NAME": "REVIEW_NEEDED"},
    "case_16_scanned_bank_statement": {"KYB_009_LOW_CONFIDENCE": "REVIEW_NEEDED"},
    "case_17_blurry_ubo_table": {"KYB_009_LOW_CONFIDENCE": "REVIEW_NEEDED"},
}
CASE_IDS = list(EXPECTED_FINDINGS)
SCANS = {
    "case_16_scanned_bank_statement": "bank_statement",
    "case_17_blurry_ubo_table": "ubo_declaration",
}
RULES = load_ruleset()


def test_dataset_holds_seventeen_cases_with_one_pdf_deliberately_missing(dataset):
    assert sorted(path.name for path in dataset.iterdir()) == CASE_IDS
    assert len(list(dataset.glob("*/*.pdf"))) == 17 * 3 - 1
    assert not (dataset / "case_11_missing_bank_statement" / "bank_statement.pdf").exists()


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_golden_verdicts_match_the_spec_and_the_validators(load_golden, case_id):
    golden = load_golden(case_id)
    expected = {rule.rule_id: "PASS" for rule in RULES} | EXPECTED_FINDINGS[case_id]
    assert golden["expected_rules"] == expected

    case = Case.model_validate(golden)
    reference_date = date.fromisoformat(golden["reference_date"])
    actual = {
        rule.rule_id: EVALUATORS[rule.evaluator](case, rule, reference_date).status
        for rule in RULES
    }
    assert actual == expected


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_golden_decision_follows_the_worst_verdict(load_golden, case_id):
    findings = set(EXPECTED_FINDINGS[case_id].values())
    expected = "APPROVED"
    if findings:
        expected = "REJECTED" if "FAIL" in findings else "MANUAL_REVIEW"
    assert load_golden(case_id)["expected_decision"] == expected


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_golden_evidence_boxes_contain_exactly_the_quoted_text(dataset, load_golden, case_id):
    checked = 0
    for document in load_golden(case_id)["documents"]:
        if document["doc_type"] == SCANS.get(case_id):
            continue  # Has no text to look up
        with pymupdf.open(dataset / case_id / document["filename"]) as pdf:
            for field in document["fields"]:
                evidence = field["evidence"]
                if field["value"] is None:
                    assert evidence is None
                    continue
                page = pdf[evidence["page"] - 1]
                x0, y0, x1, y1 = evidence["bbox"]
                width, height = page.rect.width, page.rect.height
                box = pymupdf.Rect(x0 * width, y0 * height, x1 * width, y1 * height)
                assert page.get_textbox(box).strip() == evidence["quote"]
                assert str(field["value"]) in evidence["quote"]
                assert evidence["document_id"] == document["document_id"]
                checked += 1
    assert checked > 0


def test_golden_lists_every_expected_field(load_golden):
    documents = load_golden("case_02_clean_two_owners")["documents"]
    names = {doc["doc_type"]: {field["field_name"] for field in doc["fields"]} for doc in documents}
    assert names == {
        "company_registry": {
            "company_name",
            "registration_number",
            "registered_address",
            "incorporation_date",
            "issue_date",
            "directors[0]",
            "directors[1]",
        },
        "ubo_declaration": {
            "company_name",
            "declaration_date",
            *(
                f"shareholders[{index}].{name}"
                for index in range(2)
                for name in ("full_name", "ownership_pct", "dob", "nationality")
            ),
        },
        "bank_statement": {
            "account_holder_name",
            "iban",
            "billing_address",
            "statement_date",
            "currency",
        },
    }


def test_missing_dob_is_an_explicit_null_in_the_golden_file(load_golden):
    documents = load_golden("case_08_missing_dob_30pct_owner")["documents"]
    fields = {field["field_name"]: field["value"] for doc in documents for field in doc["fields"]}
    assert fields["shareholders[1].ownership_pct"] == 30.0
    assert fields["shareholders[1].dob"] is None


def test_every_pdf_is_marked_synthetic(dataset):
    scans = {dataset / case_id / f"{doc_type}.pdf" for case_id, doc_type in SCANS.items()}
    for path in dataset.glob("*/*.pdf"):
        with pymupdf.open(path) as pdf:
            assert "SYNTHETIC TEST DOCUMENT" in pdf.metadata["subject"]
            if path not in scans:  # Their notice is part of the image
                assert all("SYNTHETIC TEST DOCUMENT" in page.get_text() for page in pdf)


@pytest.mark.parametrize(("case_id", "doc_type"), SCANS.items())
def test_scan_is_an_image_without_text_that_leaves_the_fast_tier(dataset, case_id, doc_type):
    data = (dataset / case_id / f"{doc_type}.pdf").read_bytes()
    with pymupdf.open(stream=data) as pdf:
        assert [page.get_text().strip() for page in pdf] == [""]
        ((_, _, width, *_),) = pdf[0].get_images()
        assert width == pytest.approx(pdf[0].rect.width / 72 * 150, abs=1)  # 150 DPI
    parsed = parse_pdf(data)
    assert parsed.parser_tier_used == {1: "vlm_vision"}
    assert "only 0 characters of text" in parsed.routing_reasons[1]


@pytest.mark.parametrize(("case_id", "doc_type"), SCANS.items())
def test_golden_scan_has_unlocated_evidence_and_a_transcript(load_golden, case_id, doc_type):
    documents = {doc["doc_type"]: doc for doc in load_golden(case_id)["documents"]}
    scan = documents.pop(doc_type)
    values = [field for field in scan["fields"] if field["value"] is not None]
    assert values
    for field in values:
        assert field["evidence"]["provenance_mode"] == "page_only"
        assert field["confidence"] == 0.75
    (page,) = scan["mock_transcript"]
    text = [line["text"] for line in page["lines"]]
    assert "SYNTHETIC TEST DOCUMENT - NOT A REAL RECORD" in text
    assert all("mock_transcript" not in document for document in documents.values())


def _spread(image):
    """Standard deviation of the grey level in an area that was plain white."""
    return ImageStat.Stat(image.crop((0, 200, 400, 400))).stddev[0]


@pytest.fixture
def card():
    """A white page with a black square in the top right corner."""
    image = Image.new("L", (400, 400), 255)
    image.paste(0, (300, 60, 340, 100))
    return image


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        # Counter-clockwise by 2.5 degrees, a point 120 pixels right of the centre moves up by 5.
        ({"rotation": 2.5}, lambda scan: scan.getpixel((315, 57)) < 50),
        ({"blur": 3}, lambda scan: 20 < scan.getpixel((302, 80)) < 235),
        ({"grey_range": (135, 215)}, lambda scan: scan.getextrema() == (135, 215)),
        ({"noise": 10}, lambda scan: 4 < _spread(scan) < 12),
    ],
    ids=["rotation", "blur", "contrast", "noise"],
)
def test_each_kind_of_degradation_changes_the_picture(card, changes, expected):
    clean = {"vision_confidence": 1, "noise": 0.001}
    unchanged = _degrade(card, ScanStyle(**clean), seed=0)
    assert not ImageChops.difference(unchanged, card).getbbox()
    assert expected(_degrade(card, ScanStyle(**{**clean, **changes}), seed=0))


def test_stamped_scan_is_transcribed_completely(load_golden):
    documents = load_golden("case_16_scanned_bank_statement")["documents"]
    bank = next(doc for doc in documents if doc["doc_type"] == "bank_statement")
    lines = [line["text"] for line in bank["mock_transcript"][0]["lines"]]
    assert "CONFIDENTIAL" in lines
    assert {field["evidence"]["quote"] for field in bank["fields"]} <= set(lines)


def test_blurry_table_is_transcribed_with_a_misread_share_and_low_confidence(load_golden):
    documents = load_golden("case_17_blurry_ubo_table")["documents"]
    ubo = next(doc for doc in documents if doc["doc_type"] == "ubo_declaration")
    lines = ubo["mock_transcript"][0]["lines"]
    shares = [line["text"] for line in lines if line["text"].endswith("%")]
    assert shares == ["60.0%", "10.0%"]  # Printed: 60.0% and 40.0%
    assert all(line["confidence"] < 0.75 for line in lines)


def test_generation_is_reproducible_byte_for_byte(dataset, tmp_path):
    generate_dataset(tmp_path)
    first = {p.relative_to(dataset): p.read_bytes() for p in dataset.glob("*/*")}
    second = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.glob("*/*")}
    assert first == second


def test_command_line_writes_to_the_requested_directory(tmp_path, capsys):
    main(["--output-dir", str(tmp_path / "out")])
    assert len(list((tmp_path / "out").iterdir())) == 17
    assert "17 cases" in capsys.readouterr().out
