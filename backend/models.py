from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from datetime import datetime


class Base(DeclarativeBase):
    """Base class for application ORM models."""


class ReportRecord(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    crop: Mapped[str] = mapped_column(String(200))
    predicted_disease: Mapped[str] = mapped_column(String(300))
    model: Mapped[str] = mapped_column(String(100))
    confidence: Mapped[float] = mapped_column(Float)
    pdf_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    csv_path: Mapped[str | None] = mapped_column(String(500), nullable=True)