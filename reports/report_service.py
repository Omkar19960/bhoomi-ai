import csv
import io
import re
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from PIL import Image


REPORT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_pdf_text(value: str) -> str:
    text = re.sub(r"[^\x20-\x7E]", " ", str(value))
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_bytes(lines: list[str], image_base64: str | None = None) -> bytes:
    import base64

    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[4] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    content_lines = ["BT", "/F1 11 Tf", "50 790 Td", "18 TL"]
    for index, line in enumerate(lines[:48]):
        safe = _safe_pdf_text(line)
        if index == 0:
            content_lines.append(f"({safe}) Tj")
        else:
            content_lines.append("T*")
            content_lines.append(f"({safe}) Tj")
    content_lines.append("ET")
    content = ("\n".join(content_lines)).encode("ascii", errors="replace")

    image_obj_number = None
    if image_base64:
        try:
            image_bytes = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            jpeg = io.BytesIO()
            image.thumbnail((360, 220))
            image.save(jpeg, format="JPEG", quality=82)
            jpeg_bytes = jpeg.getvalue()
            image_obj_number = 6
            objects[image_obj_number] = (
                f"<< /Type /XObject /Subtype /Image /Width {image.width} /Height {image.height} "
                "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
                f"/Length {len(jpeg_bytes)} >>\nstream\n".encode("ascii")
                + jpeg_bytes
                + b"\nendstream"
            )
            content_lines.append("q")
            content_lines.append(f"360 0 0 {image.height * 360 // image.width} 50 520 cm")
            content_lines.append("/Im0 Do")
            content_lines.append("Q")
            content = ("\n".join(content_lines)).encode("ascii", errors="replace")
        except Exception:
            image_obj_number = None

    objects[5] = b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content + b"\nendstream"
    objects[3] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
    objects[3] += b"/Resources << /Font << /F1 4 0 R >>"
    if image_obj_number:
        objects[3] += b" /XObject << /Im0 6 0 R >>"
    objects[3] += b" >> /Contents 5 0 R >>"
    objects[2] = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = {0: 0}
    for number in range(1, 7):
        if number not in objects:
            continue
        offsets[number] = len(pdf)
        pdf.extend(f"{number} 0 obj\n".encode("ascii"))
        pdf.extend(objects[number])
        pdf.extend(b"\nendobj\n")

    xref = len(pdf)
    pdf.extend(f"xref\n0 {max(offsets) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for number in range(1, max(offsets) + 1):
        if number in offsets:
            pdf.extend(f"{offsets[number]:010d} 00000 n \n".encode("ascii"))
        else:
            pdf.extend(b"0000000000 00000 f \n")
    pdf.extend(
        f"trailer\n<< /Size {max(offsets)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def generate_report(
    prediction: dict[str, Any],
    advisory: dict[str, Any],
    original_image_base64: str | None = None,
    gradcam_base64: str | None = None,
    include_pdf: bool = True,
    include_csv: bool = True,
) -> dict[str, Any]:
    report_id = str(uuid.uuid4())
    created = datetime.now(timezone.utc).replace(tzinfo=None)

    pdf_path = REPORT_DIR / f"{report_id}.pdf"
    csv_path = REPORT_DIR / f"{report_id}.csv"

    top_predictions = prediction.get("top_predictions", [])[:3]
    if include_pdf:
        lines = [
            "BHOOMI AI - Crop Health Report",
            f"Report ID: {report_id}",
            f"Generated: {created.isoformat(timespec='seconds')} UTC",
            f"Crop: {prediction.get('crop', 'Unknown')}",
            f"Predicted disease: {prediction.get('disease', 'Unknown')}",
            f"Model: {prediction.get('model', 'Unknown')}",
            f"Confidence: {float(prediction.get('confidence', 0.0)) * 100:.2f}%",
            "",
            "Top-3 predictions:",
        ]
        for index, item in enumerate(top_predictions, start=1):
            lines.append(
                f"{index}. {item.get('disease', 'Unknown')} - "
                f"{float(item.get('probability', 0.0)) * 100:.2f}%"
            )
        lines.extend([
            "",
            f"Overview: {advisory.get('overview', '')}",
            f"Prevention: {'; '.join(advisory.get('prevention', []))}",
            f"Management: {'; '.join(advisory.get('management', []))}",
            f"Monitoring: {'; '.join(advisory.get('monitoring', []))}",
            f"Expert assistance: {advisory.get('expert_help', '')}",
            "",
            "Limitation: This is model-based screening information, not a laboratory diagnosis.",
            "Before disease-specific chemical treatment, consult a qualified agricultural expert.",
        ])
        pdf_path.write_bytes(_pdf_bytes(lines, original_image_base64 or gradcam_base64))

    if include_csv:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["report_id", "created_at", "crop", "predicted_disease", "model", "confidence"])
            writer.writerow([
                report_id,
                created.isoformat(timespec="seconds"),
                prediction.get("crop", ""),
                prediction.get("disease", ""),
                prediction.get("model", ""),
                f"{float(prediction.get('confidence', 0.0)):.6f}",
            ])
            writer.writerow([])
            writer.writerow(["rank", "class", "probability"])
            for index, item in enumerate(top_predictions, start=1):
                writer.writerow([
                    index,
                    item.get("disease", ""),
                    f"{float(item.get('probability', 0.0)):.6f}",
                ])

    return {
        "report_id": report_id,
        "created_at": created,
        "pdf_path": str(pdf_path) if include_pdf else None,
        "csv_path": str(csv_path) if include_csv else None,
    }
