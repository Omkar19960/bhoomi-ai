from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy import select

from backend.database import SessionLocal
from backend.models import ReportRecord
from backend.schemas import (
    ReportGenerateRequest,
    ReportGenerateResponse,
    ReportRecordResponse,
)
from deep_learning.prediction import PREDICTION_CACHE
from genai.advisory import generate_advisory
from reports.report_service import generate_report

router = APIRouter(prefix="/api/v1/reports", tags=["reports"])


def _record_response(record: ReportRecord) -> ReportRecordResponse:
    return ReportRecordResponse(
        id=record.id,
        created_at=record.created_at.isoformat(timespec="seconds"),
        crop=record.crop,
        predicted_disease=record.predicted_disease,
        model=record.model,
        confidence=record.confidence,
        pdf_available=bool(record.pdf_path and Path(record.pdf_path).is_file()),
        csv_available=bool(record.csv_path and Path(record.csv_path).is_file()),
    )


@router.get("")
def list_reports() -> dict:
    with SessionLocal() as db:
        records = db.scalars(select(ReportRecord).order_by(ReportRecord.created_at.desc())).all()
    return {
        "total": len(records),
        "reports": [_record_response(record).model_dump() for record in records],
    }


@router.post("/generate", response_model=ReportGenerateResponse)
def create_report(request: ReportGenerateRequest) -> ReportGenerateResponse:
    prediction = PREDICTION_CACHE.get(request.prediction_id)
    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found. Generate a Crop Health prediction first.",
        )
    try:
        advisory = generate_advisory(prediction)
        generated = generate_report(
            prediction,
            advisory,
            original_image_base64=request.original_image_base64,
            gradcam_base64=request.gradcam_base64,
            include_pdf=request.include_pdf,
            include_csv=request.include_csv,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Report generation failed.",
        ) from exc

    record = ReportRecord(
        id=generated["report_id"],
        created_at=generated["created_at"],
        crop=str(prediction["crop"]),
        predicted_disease=str(prediction["disease"]),
        model=str(prediction["model"]),
        confidence=float(prediction["confidence"]),
        pdf_path=generated["pdf_path"],
        csv_path=generated["csv_path"],
    )
    with SessionLocal() as db:
        db.add(record)
        db.commit()

    return ReportGenerateResponse(
        report_id=record.id,
        pdf_download_url=f"/api/v1/reports/{record.id}/download/pdf" if record.pdf_path else None,
        csv_download_url=f"/api/v1/reports/{record.id}/download/csv" if record.csv_path else None,
    )


@router.get("/{report_id}")
def get_report(report_id: str) -> ReportRecordResponse:
    with SessionLocal() as db:
        record = db.get(ReportRecord, report_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
        return _record_response(record)


@router.get("/{report_id}/download/{format}")
def download_report(report_id: str, format: str):
    if format not in {"pdf", "csv"}:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unsupported report format.")
    with SessionLocal() as db:
        record = db.get(ReportRecord, report_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
        file_path = record.pdf_path if format == "pdf" else record.csv_path
    if not file_path or not Path(file_path).is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report file is missing.")
    media_type = "application/pdf" if format == "pdf" else "text/csv"
    return FileResponse(
        file_path,
        media_type=media_type,
        filename=f"bhoomi-ai-report-{report_id}.{format}",
    )
