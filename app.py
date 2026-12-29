"""FastAPI web application for AI-based Anemia & Jaundice detection from Eye Images and Lab Reports."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from lab_parser import ParsedLabValues
from predictor import (
    get_system_metadata,
    predict_eye_image,
    predict_from_parsed_lab,
    predict_lab_report_file,
    predict_lab_report_text,
)

app = FastAPI(
    title="HemaIcterus AI — Anemia & Jaundice Detection",
    description="Multimodal clinical screening using Eye Images (Conjunctiva/Sclera) and Lab Reports (CBC/LFT).",
    version="1.0.0",
)

STATIC_DIR = ROOT_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ManualLabInput(BaseModel):
    age: Optional[float] = None
    gender: Optional[str] = None
    hemoglobin: Optional[float] = None
    mch: Optional[float] = None
    mchc: Optional[float] = None
    mcv: Optional[float] = None
    rbc: Optional[float] = None
    hct: Optional[float] = None
    total_bilirubin: Optional[float] = None
    direct_bilirubin: Optional[float] = None
    indirect_bilirubin: Optional[float] = None
    alkaline_phosphatase: Optional[float] = None
    sgpt_alt: Optional[float] = None
    sgot_ast: Optional[float] = None
    total_proteins: Optional[float] = None
    albumin: Optional[float] = None
    ag_ratio: Optional[float] = None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metadata")
def metadata() -> JSONResponse:
    return JSONResponse(get_system_metadata())


@app.post("/api/predict/eye")
async def api_predict_eye(file: UploadFile = File(...)) -> JSONResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded eye image is empty.")
    try:
        result = predict_eye_image(data, filename=file.filename or "eye_image.jpg")
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process eye image: {exc}") from exc


@app.post("/api/predict/lab-file")
async def api_predict_lab_file(file: UploadFile = File(...)) -> JSONResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded lab report file is empty.")
    try:
        result = predict_lab_report_file(file.filename or "report.txt", data)
        return JSONResponse(result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process lab report: {exc}") from exc


@app.post("/api/predict/lab-text")
async def api_predict_lab_text(report_text: str = Form(...)) -> JSONResponse:
    if not report_text.strip():
        raise HTTPException(status_code=400, detail="Lab report text is empty.")
    return JSONResponse(predict_lab_report_text(report_text))


@app.post("/api/predict/lab-manual")
async def api_predict_lab_manual(payload: ManualLabInput) -> JSONResponse:
    parsed = ParsedLabValues(
        age=payload.age,
        gender=payload.gender,
        hemoglobin=payload.hemoglobin,
        mch=payload.mch,
        mchc=payload.mchc,
        mcv=payload.mcv,
        rbc=payload.rbc,
        hct=payload.hct,
        total_bilirubin=payload.total_bilirubin,
        direct_bilirubin=payload.direct_bilirubin,
        indirect_bilirubin=payload.indirect_bilirubin,
        alkaline_phosphatase=payload.alkaline_phosphatase,
        sgpt_alt=payload.sgpt_alt,
        sgot_ast=payload.sgot_ast,
        total_proteins=payload.total_proteins,
        albumin=payload.albumin,
        ag_ratio=payload.ag_ratio,
        raw_text="Manual clinical biomarker entry",
        extraction_method="manual_form",
    )
    return JSONResponse(predict_from_parsed_lab(parsed))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
