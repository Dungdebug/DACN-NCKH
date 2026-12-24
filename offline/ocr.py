"""Fallback for Word documents consisting mostly of scanned images."""

import io, zipfile
from PIL import Image
import pytesseract


def read_scans(raw, report):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = [
            n
            for n in archive.namelist()
            if n.startswith("word/media/")
            and n.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))
        ]
        if not names:
            return
        if len(report.text.strip()) >= 100:
            report.warnings.append(
                "DOCX có ảnh. Chỉ lập chỉ mục lớp văn bản và bảng. Để đọc ảnh, xuất các trang ảnh thành PDF."
            )
            return
        ok = 0
        for name in names:
            try:
                with Image.open(io.BytesIO(archive.read(name))) as image:
                    if image.width * image.height > 24000000:
                        raise ValueError("Ảnh lớn")
                    text = pytesseract.image_to_string(
                        image, lang="vie+eng", timeout=40
                    ).strip()
                if text:
                    report.text += "\n\n## OCR " + name + "\n\n" + text
                    ok += 1
            except (OSError, RuntimeError, ValueError, Image.DecompressionBombError):
                pass
        report.warnings.append(
            f"OCR đọc được {ok}/{len(names)} ảnh nhúng. Thứ tự ảnh theo kho lưu trữ Word."
        )
        report.status = "ready" if ok == len(names) else "partial"
        if ok:
            report.processed_pages = 1
            report.extractor = "docx+ocr"
