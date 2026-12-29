"""Local OCR + PDF + Clinical Regex Parser for Anemia (CBC) and Jaundice (LFT) Lab Reports."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
from pypdf import PdfReader


_OCR_ENGINE = None


def get_ocr_engine():
    """Lazily initialize RapidOCR (ONNXRuntime) so app startup stays fast."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


@dataclass
class ParsedLabValues:
    age: float | None = None
    gender: str | None = None  # "Male" | "Female"
    hemoglobin: float | None = None  # g/dL
    mch: float | None = None  # pg
    mchc: float | None = None  # g/dL
    mcv: float | None = None  # fL
    rbc: float | None = None  # million/uL
    hct: float | None = None  # %
    total_bilirubin: float | None = None  # mg/dL
    direct_bilirubin: float | None = None  # mg/dL
    indirect_bilirubin: float | None = None  # mg/dL
    alkaline_phosphatase: float | None = None  # U/L
    sgpt_alt: float | None = None  # U/L
    sgot_ast: float | None = None  # U/L
    total_proteins: float | None = None  # g/dL
    albumin: float | None = None  # g/dL
    ag_ratio: float | None = None
    raw_text: str = ""
    extraction_method: str = "text"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_text_from_image_bytes(image_bytes: bytes) -> str:
    """Extract ordered text lines from a lab report image using RapidOCR."""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    if min(image.size) < 900:
        scale = 2 if min(image.size) < 500 else 1.5
        image = image.resize(
            (int(image.width * scale), int(image.height * scale)),
            Image.Resampling.BICUBIC,
        )
    img_np = np.array(image)
    ocr = get_ocr_engine()
    result, _ = ocr(img_np)
    if not result:
        return ""
    # Sort top-to-bottom, then left-to-right based on bounding box top-left corner
    lines_with_pos = []
    for item in result:
        box, text, _score = item
        y_top = min(pt[1] for pt in box)
        x_left = min(pt[0] for pt in box)
        lines_with_pos.append((round(y_top / 14), x_left, text))
    lines_with_pos.sort(key=lambda t: (t[0], t[1]))

    grouped_lines: list[str] = []
    current_row = None
    current_parts: list[str] = []
    for row_bucket, _x, text in lines_with_pos:
        if current_row is None or row_bucket != current_row:
            if current_parts:
                grouped_lines.append(" ".join(current_parts))
            current_row = row_bucket
            current_parts = [text]
        else:
            current_parts.append(text)
    if current_parts:
        grouped_lines.append(" ".join(current_parts))
    return "\n".join(grouped_lines)


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> tuple[str, str]:
    """Extract text from PDF; falls back to OCR on embedded page images if scanned."""
    reader = PdfReader(BytesIO(pdf_bytes))
    text_parts: list[str] = []
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            text_parts.append(page_text)
    combined = "\n".join(text_parts).strip()
    if len(combined) >= 25:
        return combined, "pdf_text"

    # Scanned PDF fallback: OCR embedded images inside pages
    ocr_parts: list[str] = []
    for page in reader.pages:
        for img_file in getattr(page, "images", []):
            try:
                txt = extract_text_from_image_bytes(img_file.data)
                if txt:
                    ocr_parts.append(txt)
            except Exception:
                continue
    return "\n".join(ocr_parts).strip(), "pdf_ocr"


def _search_number_with_unit(
    text: str, patterns: list[str], min_val: float, max_val: float
) -> tuple[float | None, str]:
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE | re.MULTILINE):
            val_str = m.group(1).replace(",", ".").strip()
            try:
                val = float(val_str)
            except ValueError:
                continue
            if min_val <= val <= max_val:
                unit_window = text[m.end() : m.end() + 24]
                return val, unit_window
    return None, ""


def _search_number(text: str, patterns: list[str], min_val: float, max_val: float) -> float | None:
    val, _ = _search_number_with_unit(text, patterns, min_val, max_val)
    return val


def parse_lab_report_text(text: str, method: str = "text") -> ParsedLabValues:
    """Parse CBC (Anemia) and LFT (Jaundice) biomarkers from raw lab report text."""
    normalized = re.sub(r"[ \t]+", " ", text)

    parsed = ParsedLabValues(raw_text=text, extraction_method=method)

    # Gender
    gender_match = re.search(
        r"(?:sex|gender)\s*[:/\-]?\s*\b(male|female|m|f)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    if gender_match:
        token = gender_match.group(1).lower()
        parsed.gender = "Male" if token in ("male", "m") else "Female"

    # Age
    parsed.age = _search_number(
        normalized,
        [
            r"(?:age)\s*[:/\-]?\s*(\d{1,3})\s*(?:yrs?|years?|y\b)?",
            r"(\d{1,3})\s*(?:yrs?|years?)\s*/\s*(?:m|f|male|female)",
        ],
        min_val=0.1,
        max_val=115.0,
    )

    # Hemoglobin (allow g/dL or g/L conversion, tolerating OCR intra-word spaces)
    hb, hb_unit = _search_number_with_unit(
        normalized,
        [
            r"(?:h\s*a?e\s*m\s*o\s*g\s*l\s*o\s*b\s*i\s*n|\bhgb\b|\bhb\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,3}(?:[.,]\d{1,2})?)",
        ],
        min_val=2.0,
        max_val=240.0,
    )
    if hb is not None:
        if hb > 30.0 or re.search(r"\bg\s*/\s*l\b", hb_unit, re.IGNORECASE):
            hb = round(hb / 10.0, 2)
        parsed.hemoglobin = hb

    parsed.mch = _search_number(
        normalized,
        [r"(?:mean\s+corpuscular\s+h(?:a)?emoglobin(?!\s+conc)|\bmch\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,3}(?:[.,]\d{1,2})?)"],
        min_val=10.0,
        max_val=60.0,
    )
    parsed.mchc = _search_number(
        normalized,
        [r"(?:mean\s+corpuscular\s+h(?:a)?emoglobin\s+conc\w*|\bmchc\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,3}(?:[.,]\d{1,2})?)"],
        min_val=15.0,
        max_val=50.0,
    )
    parsed.mcv = _search_number(
        normalized,
        [r"(?:mean\s+corpuscular\s+volume|\bmcv\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{2,3}(?:[.,]\d{1,2})?)"],
        min_val=40.0,
        max_val=150.0,
    )
    parsed.rbc = _search_number(
        normalized,
        [r"(?:red\s+blood\s+cell(?:\s+count)?|\brbc\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,2}(?:[.,]\d{1,2})?)"],
        min_val=1.0,
        max_val=10.0,
    )
    parsed.hct = _search_number(
        normalized,
        [r"(?:h(?:a)?ematocrit|\bhct\b|\bpcv\b|packed\s+cell\s+volume)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{2}(?:[.,]\d{1,2})?)"],
        min_val=10.0,
        max_val=75.0,
    )

    # Bilirubin & LFTs
    tbil, tbil_unit = _search_number_with_unit(
        normalized,
        [
            r"(?:total\s+b\s*i\s*l\s*i\s*r\s*u\s*b\s*i\s*n|b\s*i\s*l\s*i\s*r\s*u\s*b\s*i\s*n\s*[,:\-]?\s*total|\bt\.?\s*bilirubin|\btbil\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,3}(?:[.,]\d{1,2})?)",
        ],
        min_val=0.05,
        max_val=600.0,
    )
    if tbil is not None:
        if re.search(r"umol|µmol", tbil_unit, re.IGNORECASE) or (
            tbil > 10.0 and re.search(r"umol|µmol", normalized, re.IGNORECASE)
        ):
            tbil = round(tbil / 17.1, 2)
        parsed.total_bilirubin = tbil

    dbil, dbil_unit = _search_number_with_unit(
        normalized,
        [
            r"(?:direct\s+b\s*i\s*l\s*i\s*r\s*u\s*b\s*i\s*n|b\s*i\s*l\s*i\s*r\s*u\s*b\s*i\s*n\s*[,:\-]?\s*direct|conjugated\s+bilirubin|\bd\.?\s*bilirubin|\bdbil\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,3}(?:[.,]\d{1,2})?)",
        ],
        min_val=0.01,
        max_val=400.0,
    )
    if dbil is not None:
        if re.search(r"umol|µmol", dbil_unit, re.IGNORECASE) or (
            dbil > 10.0 and re.search(r"umol|µmol", normalized, re.IGNORECASE)
        ):
            dbil = round(dbil / 17.1, 2)
        parsed.direct_bilirubin = dbil

    ibil, ibil_unit = _search_number_with_unit(
        normalized,
        [
            r"(?:indirect\s+b\s*i\s*l\s*i\s*r\s*u\s*b\s*i\s*n|b\s*i\s*l\s*i\s*r\s*u\s*b\s*i\s*n\s*[,:\-]?\s*indirect|unconjugated\s+bilirubin|\bibil\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,3}(?:[.,]\d{1,2})?)",
        ],
        min_val=0.01,
        max_val=400.0,
    )
    if ibil is not None:
        if re.search(r"umol|µmol", ibil_unit, re.IGNORECASE) or (
            ibil > 10.0 and re.search(r"umol|µmol", normalized, re.IGNORECASE)
        ):
            ibil = round(ibil / 17.1, 2)
        parsed.indirect_bilirubin = ibil
    elif parsed.total_bilirubin is not None and parsed.direct_bilirubin is not None:
        parsed.indirect_bilirubin = round(max(0.0, parsed.total_bilirubin - parsed.direct_bilirubin), 2)

    parsed.alkaline_phosphatase = _search_number(
        normalized,
        [r"(?:alkaline\s+phosph[ao]tase|\balk\.?\s*phos\w*|\balp\b)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{2,4}(?:[.,]\d{1,2})?)"],
        min_val=10.0,
        max_val=3000.0,
    )
    parsed.sgpt_alt = _search_number(
        normalized,
        [r"(?:\bsgpt\b|\balt\b|alan?ine\s+aminotransferase(?:\s*\(?(?:sgpt|alt)\)?)?)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,4}(?:[.,]\d{1,2})?)"],
        min_val=1.0,
        max_val=5000.0,
    )
    parsed.sgot_ast = _search_number(
        normalized,
        [r"(?:\bsgot\b|\bast\b|aspartate\s+aminotransferase(?:\s*\(?(?:sgot|ast)\)?)?)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,4}(?:[.,]\d{1,2})?)"],
        min_val=1.0,
        max_val=5000.0,
    )
    parsed.total_proteins = _search_number(
        normalized,
        [r"(?:total\s+proteins?|serum\s+proteins?)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,2}(?:[.,]\d{1,2})?)"],
        min_val=1.0,
        max_val=15.0,
    )
    parsed.albumin = _search_number(
        normalized,
        [r"(?:serum\s+albumin|\balbumin\b(?!\s*/?\s*globulin|\s+ratio))\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,2}(?:[.,]\d{1,2})?)"],
        min_val=0.5,
        max_val=8.0,
    )
    parsed.ag_ratio = _search_number(
        normalized,
        [r"(?:a\s*/\s*g\s*ratio|albumin\s*(?:and|/)\s*globulin\s*ratio)\s*(?:\([^\)]*\))?\s*[:=\-]?\s*(\d{1,2}(?:[.,]\d{1,2})?)"],
        min_val=0.1,
        max_val=5.0,
    )

    return parsed


def parse_lab_report_file(filename: str, file_bytes: bytes) -> ParsedLabValues:
    """Parse an uploaded PDF, image, or text lab report into structured biomarkers."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        text, method = extract_text_from_pdf_bytes(file_bytes)
        return parse_lab_report_text(text, method=method)
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        text = extract_text_from_image_bytes(file_bytes)
        return parse_lab_report_text(text, method="image_ocr")
    text = file_bytes.decode("utf-8", errors="ignore")
    return parse_lab_report_text(text, method="text")
