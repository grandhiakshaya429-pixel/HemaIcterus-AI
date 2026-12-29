"""Unified inference engine for Eye Image and Lab Report Anemia & Jaundice detection."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd

from eye_features import (
    TARGET_SIZE,
    _extract_conjunctiva_roi_mask,
    _extract_sclera_roi_mask,
    extract_eye_feature_vector_and_diagnostics,
    load_eye_image_rgb,
)
from lab_parser import ParsedLabValues, parse_lab_report_file, parse_lab_report_text


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"

_CACHE: dict[str, Any] = {}


def _load_bundle(name: str) -> dict[str, Any]:
    if name not in _CACHE:
        path = MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {path}. Run `python src/train_models.py` first."
            )
        _CACHE[name] = joblib.load(path)
    return _CACHE[name]


def get_system_metadata() -> dict[str, Any]:
    """Return dataset manifest and real training/test evaluation metrics."""
    manifest_path = DATA_DIR / "dataset_manifest.json"
    metrics_path = MODELS_DIR / "training_metrics.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    return {"datasets": manifest, "metrics": metrics}


def _risk_band(prob: float) -> str:
    if prob >= 0.62:
        return "High"
    if prob >= 0.38:
        return "Moderate"
    return "Low"


def _build_roi_overlay_base64(image_bytes: bytes) -> str:
    """Create a side-by-side visual overlay showing Conjunctiva (red) & Sclera (yellow) ROIs."""
    rgb = cv2.resize(load_eye_image_rgb(image_bytes), TARGET_SIZE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    conj_mask = _extract_conjunctiva_roi_mask(rgb, lab)
    sclera_mask = _extract_sclera_roi_mask(rgb, lab, hsv)

    overlay = rgb.copy().astype(np.float32)
    # Tint conjunctiva vascular ROI subtly crimson and sclera ROI subtly amber-cyan
    overlay[conj_mask] = 0.68 * overlay[conj_mask] + 0.32 * np.array([235, 55, 85], dtype=np.float32)
    overlay[sclera_mask] = 0.68 * overlay[sclera_mask] + 0.32 * np.array([250, 210, 45], dtype=np.float32)
    overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    bgr = cv2.cvtColor(overlay_u8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def predict_eye_image(image_bytes: bytes, filename: str = "eye_image.jpg") -> dict[str, Any]:
    """Run both Eye Anemia (conjunctival pallor) and Eye Jaundice (scleral icterus) models."""
    vec, diagnostics = extract_eye_feature_vector_and_diagnostics(image_bytes)
    X = vec.reshape(1, -1)

    anemia_bundle = _load_bundle("eye_anemia_model")
    jaundice_bundle = _load_bundle("eye_jaundice_model")

    anemia_prob = float(anemia_bundle["pipeline"].predict_proba(X)[0, 1])
    jaundice_prob = float(jaundice_bundle["pipeline"].predict_proba(X)[0, 1])

    anemia_risk = _risk_band(anemia_prob)
    jaundice_risk = _risk_band(jaundice_prob)

    findings: list[str] = []
    if diagnostics["conjunctiva_redness_a_star"] < 14.0:
        findings.append(
            f"Reduced conjunctival redness (CIELAB a* = {diagnostics['conjunctiva_redness_a_star']}) suggests potential mucosal pallor."
        )
    else:
        findings.append(
            f"Healthy vascular redness observed in conjunctival ROI (CIELAB a* = {diagnostics['conjunctiva_redness_a_star']})."
        )

    if diagnostics["sclera_yellowness_b_star"] > 10.0 or diagnostics["sclera_yellow_pixel_pct"] > 15.0:
        findings.append(
            f"Elevated scleral yellow shift (CIELAB b* = {diagnostics['sclera_yellowness_b_star']}, "
            f"{diagnostics['sclera_yellow_pixel_pct']}% yellow-hue pixels) consistent with icterus markers."
        )
    else:
        findings.append(
            f"Low scleral yellowness (CIELAB b* = {diagnostics['sclera_yellowness_b_star']}, "
            f"{diagnostics['sclera_yellow_pixel_pct']}% yellow-hue pixels)."
        )

    return {
        "input_type": "eye_image",
        "filename": filename,
        "anemia": {
            "detected": anemia_prob >= 0.5,
            "probability": round(anemia_prob, 4),
            "risk_level": anemia_risk,
            "model": "Eye Conjunctiva Ensemble (trained on Eyes-Defy-Anemia)",
        },
        "jaundice": {
            "detected": jaundice_prob >= 0.5,
            "probability": round(jaundice_prob, 4),
            "risk_level": jaundice_risk,
            "model": "Eye Sclera Ensemble (trained on Diverse Jaundice Eye Dataset)",
        },
        "visual_diagnostics": diagnostics,
        "roi_overlay_data_url": _build_roi_overlay_base64(image_bytes),
        "clinical_findings": findings,
        "disclaimer": (
            "AI screening tool only — lighting, camera white balance, and angle affect eye colorimetry. "
            "Confirm with a laboratory CBC (Hemoglobin) and Serum Bilirubin test."
        ),
    }


def _biomarker_status(name: str, value: float | None, gender: str | None) -> dict[str, Any]:
    ref_map = {
        "hemoglobin": (13.0 if gender == "Male" else 12.0, 17.5 if gender == "Male" else 15.5, "g/dL"),
        "mcv": (80.0, 100.0, "fL"),
        "mch": (27.0, 33.0, "pg"),
        "mchc": (32.0, 36.0, "g/dL"),
        "rbc": (4.5 if gender == "Male" else 4.0, 5.9 if gender == "Male" else 5.2, "M/µL"),
        "hct": (40.0 if gender == "Male" else 36.0, 52.0 if gender == "Male" else 48.0, "%"),
        "total_bilirubin": (0.2, 1.2, "mg/dL"),
        "direct_bilirubin": (0.0, 0.3, "mg/dL"),
        "indirect_bilirubin": (0.1, 0.9, "mg/dL"),
        "alkaline_phosphatase": (44.0, 147.0, "U/L"),
        "sgpt_alt": (7.0, 56.0, "U/L"),
        "sgot_ast": (10.0, 40.0, "U/L"),
        "total_proteins": (6.0, 8.3, "g/dL"),
        "albumin": (3.5, 5.0, "g/dL"),
        "ag_ratio": (1.1, 2.2, "ratio"),
    }
    low, high, unit = ref_map[name]
    if value is None:
        return {"value": None, "unit": unit, "reference": f"{low}–{high}", "status": "Missing"}
    if value < low:
        status = "Low"
    elif value > high:
        status = "High"
    else:
        status = "Normal"
    return {"value": value, "unit": unit, "reference": f"{low}–{high}", "status": status}


def predict_from_parsed_lab(parsed: ParsedLabValues) -> dict[str, Any]:
    """Assess Anemia (CBC) and Jaundice (Bilirubin / LFT) from parsed lab biomarkers."""
    anemia_bundle = _load_bundle("lab_anemia_model")
    jaundice_bundle = _load_bundle("lab_jaundice_model")

    gender_num = 1.0 if parsed.gender == "Male" else (0.0 if parsed.gender == "Female" else np.nan)

    # 1. Anemia prediction (CBC)
    cbc_present = any(
        v is not None for v in (parsed.hemoglobin, parsed.mch, parsed.mchc, parsed.mcv, parsed.rbc, parsed.hct)
    )
    anemia_result: dict[str, Any]
    if cbc_present:
        row_a = pd.DataFrame(
            [
                {
                    "Gender": 0.0 if parsed.gender == "Male" else (1.0 if parsed.gender == "Female" else np.nan),
                    "Hemoglobin": parsed.hemoglobin if parsed.hemoglobin is not None else np.nan,
                    "MCH": parsed.mch if parsed.mch is not None else np.nan,
                    "MCHC": parsed.mchc if parsed.mchc is not None else np.nan,
                    "MCV": parsed.mcv if parsed.mcv is not None else np.nan,
                }
            ]
        )
        ml_prob = float(anemia_bundle["pipeline"].predict_proba(row_a)[0, 1])

        # Incorporate WHO clinical Hb threshold & morphology insight
        hb = parsed.hemoglobin
        severity_note = "CBC parameters evaluated"
        if hb is not None:
            hb_thresh = 13.0 if parsed.gender == "Male" else 12.0
            if hb < 8.0:
                clinical_prob = 0.98
                severity_note = f"Severe anemia range (Hb {hb} g/dL < 8.0 g/dL)"
            elif hb < 11.0:
                clinical_prob = 0.90
                severity_note = f"Moderate anemia range (Hb {hb} g/dL)"
            elif hb < hb_thresh:
                clinical_prob = 0.78
                severity_note = f"Mild anemia range (Hb {hb} g/dL < {hb_thresh} g/dL)"
            else:
                clinical_prob = 0.08
                severity_note = f"Hemoglobin within normal reference range ({hb} g/dL)"
            anemia_prob = round(0.65 * ml_prob + 0.35 * clinical_prob, 4)
        else:
            anemia_prob = round(ml_prob, 4)

        morphology = None
        if parsed.mcv is not None:
            if parsed.mcv < 80.0:
                morphology = f"Microcytic pattern (MCV {parsed.mcv} fL < 80 fL)"
            elif parsed.mcv > 100.0:
                morphology = f"Macrocytic pattern (MCV {parsed.mcv} fL > 100 fL)"
            else:
                morphology = f"Normocytic pattern (MCV {parsed.mcv} fL)"

        anemia_result = {
            "evaluated": True,
            "detected": anemia_prob >= 0.5,
            "probability": anemia_prob,
            "ml_model_probability": round(ml_prob, 4),
            "risk_level": _risk_band(anemia_prob),
            "severity_note": severity_note,
            "morphology": morphology,
            "model": "Lab CBC Ensemble (trained on Kaggle Anemia CBC dataset, 1,421 records)",
        }
    else:
        anemia_result = {
            "evaluated": False,
            "detected": False,
            "probability": None,
            "risk_level": "Not Evaluated",
            "severity_note": "No CBC biomarkers (Hemoglobin, MCV, MCH, MCHC) found in report.",
            "morphology": None,
            "model": "Lab CBC Ensemble",
        }

    # 2. Jaundice prediction (Bilirubin / LFT)
    lft_present = any(
        v is not None
        for v in (
            parsed.total_bilirubin,
            parsed.direct_bilirubin,
            parsed.alkaline_phosphatase,
            parsed.sgpt_alt,
            parsed.sgot_ast,
            parsed.total_proteins,
            parsed.albumin,
        )
    )
    jaundice_result: dict[str, Any]
    if lft_present:
        row_j = pd.DataFrame(
            [
                {
                    "Age": parsed.age if parsed.age is not None else np.nan,
                    "Gender_Num": gender_num,
                    "Total_Bilirubin": parsed.total_bilirubin if parsed.total_bilirubin is not None else np.nan,
                    "Direct_Bilirubin": parsed.direct_bilirubin if parsed.direct_bilirubin is not None else np.nan,
                    "Alkaline_Phosphotase": parsed.alkaline_phosphatase if parsed.alkaline_phosphatase is not None else np.nan,
                    "Alamine_Aminotransferase": parsed.sgpt_alt if parsed.sgpt_alt is not None else np.nan,
                    "Aspartate_Aminotransferase": parsed.sgot_ast if parsed.sgot_ast is not None else np.nan,
                    "Total_Protiens": parsed.total_proteins if parsed.total_proteins is not None else np.nan,
                    "Albumin": parsed.albumin if parsed.albumin is not None else np.nan,
                    "Albumin_and_Globulin_Ratio": parsed.ag_ratio if parsed.ag_ratio is not None else np.nan,
                }
            ]
        )
        ml_prob_j = float(jaundice_bundle["pipeline"].predict_proba(row_j)[0, 1])

        tb = parsed.total_bilirubin
        db = parsed.direct_bilirubin
        bili_note = "Liver panel biomarkers evaluated"
        pattern = None
        if tb is not None:
            if tb >= 2.5:
                clinical_j = 0.96
                bili_note = f"Clinical hyperbilirubinemia / jaundice threshold met (Total Bilirubin {tb} mg/dL >= 2.5 mg/dL)"
            elif tb > 1.2:
                clinical_j = 0.72
                bili_note = f"Mild/subclinical hyperbilirubinemia (Total Bilirubin {tb} mg/dL > 1.2 mg/dL)"
            else:
                clinical_j = 0.12
                bili_note = f"Total Bilirubin within normal reference range ({tb} mg/dL)"
            jaundice_prob = round(0.45 * ml_prob_j + 0.55 * clinical_j, 4)

            if db is not None and tb > 1.2:
                ratio = db / max(tb, 0.01)
                if ratio >= 0.5:
                    pattern = f"Predominantly conjugated (direct) hyperbilirubinemia (Direct/Total = {ratio:.0%})"
                elif ratio <= 0.2:
                    pattern = f"Predominantly unconjugated (indirect) hyperbilirubinemia (Direct/Total = {ratio:.0%})"
                else:
                    pattern = f"Mixed conjugated/unconjugated hyperbilirubinemia (Direct/Total = {ratio:.0%})"
        else:
            jaundice_prob = round(ml_prob_j, 4)

        jaundice_result = {
            "evaluated": True,
            "detected": jaundice_prob >= 0.5,
            "probability": jaundice_prob,
            "ml_model_probability": round(ml_prob_j, 4),
            "risk_level": _risk_band(jaundice_prob),
            "severity_note": bili_note,
            "bilirubin_pattern": pattern,
            "model": "Lab LFT Ensemble (trained on UCI Indian Liver Patient Dataset, 583 records)",
        }
    else:
        jaundice_result = {
            "evaluated": False,
            "detected": False,
            "probability": None,
            "risk_level": "Not Evaluated",
            "severity_note": "No Liver Function / Bilirubin biomarkers found in report.",
            "bilirubin_pattern": None,
            "model": "Lab LFT Ensemble",
        }

    biomarker_table = {
        "Hemoglobin": _biomarker_status("hemoglobin", parsed.hemoglobin, parsed.gender),
        "MCV": _biomarker_status("mcv", parsed.mcv, parsed.gender),
        "MCH": _biomarker_status("mch", parsed.mch, parsed.gender),
        "MCHC": _biomarker_status("mchc", parsed.mchc, parsed.gender),
        "RBC": _biomarker_status("rbc", parsed.rbc, parsed.gender),
        "HCT / PCV": _biomarker_status("hct", parsed.hct, parsed.gender),
        "Total Bilirubin": _biomarker_status("total_bilirubin", parsed.total_bilirubin, parsed.gender),
        "Direct Bilirubin": _biomarker_status("direct_bilirubin", parsed.direct_bilirubin, parsed.gender),
        "Indirect Bilirubin": _biomarker_status("indirect_bilirubin", parsed.indirect_bilirubin, parsed.gender),
        "Alkaline Phosphatase": _biomarker_status("alkaline_phosphatase", parsed.alkaline_phosphatase, parsed.gender),
        "SGPT (ALT)": _biomarker_status("sgpt_alt", parsed.sgpt_alt, parsed.gender),
        "SGOT (AST)": _biomarker_status("sgot_ast", parsed.sgot_ast, parsed.gender),
        "Total Proteins": _biomarker_status("total_proteins", parsed.total_proteins, parsed.gender),
        "Albumin": _biomarker_status("albumin", parsed.albumin, parsed.gender),
        "A/G Ratio": _biomarker_status("ag_ratio", parsed.ag_ratio, parsed.gender),
    }

    return {
        "input_type": "lab_report",
        "extraction_method": parsed.extraction_method,
        "demographics": {"age": parsed.age, "gender": parsed.gender},
        "anemia": anemia_result,
        "jaundice": jaundice_result,
        "biomarkers": biomarker_table,
        "extracted_text_preview": parsed.raw_text[:1500],
        "disclaimer": (
            "AI-assisted clinical decision support only. Always interpret CBC and LFT results "
            "with a licensed physician alongside patient history and reference intervals."
        ),
    }


def predict_lab_report_file(filename: str, file_bytes: bytes) -> dict[str, Any]:
    parsed = parse_lab_report_file(filename, file_bytes)
    res = predict_from_parsed_lab(parsed)
    res["filename"] = filename
    return res


def predict_lab_report_text(text: str) -> dict[str, Any]:
    parsed = parse_lab_report_text(text, method="pasted_text")
    return predict_from_parsed_lab(parsed)
