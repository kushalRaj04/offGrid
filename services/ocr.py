from __future__ import annotations

import io
import os
import re
import shutil
from typing import Any

import pymupdf  # PyMuPDF
from PIL import Image, ImageOps
from pypdf import PdfReader
import pytesseract

# Prevent Tesseract OpenMP from oversubscribing CPU alongside local LLM inference
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

DEFAULT_MIN_PAGE_CHARS = int(os.environ.get("OCR_MIN_PAGE_CHARS", "30"))
DEFAULT_OCR_DPI = int(os.environ.get("OCR_DPI", "200"))
DEFAULT_OCR_MAX_DIM = int(os.environ.get("OCR_MAX_DIM", "2400"))
DEFAULT_OCR_TIMEOUT = int(os.environ.get("OCR_TIMEOUT_SECONDS", "30"))

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
_COMMON_TESSERACT_PATHS = (
    "/usr/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/opt/homebrew/bin/tesseract",
)
_CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")


def _clean_text(raw: str) -> str:
    cleaned = re.sub(r"[ \t]+", " ", raw or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _looks_garbled_text(text: str) -> bool:
    """Detect broken PDF font encodings (CID glyphs / replacement characters) that need OCR."""
    if not text:
        return False
    if len(_CID_ARTIFACT_RE.findall(text)) >= 3:
        return True
    non_ws = sum(1 for ch in text if not ch.isspace())
    if non_ws == 0:
        return False
    bad_chars = text.count("\ufffd")
    return (bad_chars / non_ws) > 0.1


def _resolve_tesseract_cmd() -> str | None:
    configured = (os.environ.get("TESSERACT_CMD") or "").strip()
    if configured:
        resolved = shutil.which(configured)
        if resolved:
            pytesseract.pytesseract.tesseract_cmd = resolved
            return resolved
        if os.path.isfile(configured) and os.access(configured, os.X_OK):
            pytesseract.pytesseract.tesseract_cmd = configured
            return configured
    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return found
    for candidate in _COMMON_TESSERACT_PATHS:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return candidate
    return None


def get_ocr_status() -> dict[str, Any]:
    """Report availability of Tesseract OCR and PyMuPDF."""
    cmd = _resolve_tesseract_cmd()
    version = None
    if cmd:
        try:
            version = str(pytesseract.get_tesseract_version())
        except Exception:
            version = None
    return {
        "available": cmd is not None,
        "tesseract_cmd": cmd,
        "tesseract_version": version,
        "pymupdf_version": getattr(pymupdf, "VersionBind", None),
        "supported_image_extensions": sorted(SUPPORTED_IMAGE_EXTENSIONS),
    }


def _prepare_image_for_ocr(image: Image.Image) -> Image.Image:
    """Composite alpha onto white, normalize resolution, convert to grayscale, and autocontrast."""
    working = image
    if working.mode in ("RGBA", "LA") or (
        working.mode == "P" and "transparency" in working.info
    ):
        rgba = working.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        working = bg

    gray = working.convert("L")
    w, h = gray.size
    max_side = max(w, h)
    if max_side > DEFAULT_OCR_MAX_DIM:
        scale = DEFAULT_OCR_MAX_DIM / float(max_side)
        gray = gray.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.LANCZOS,
        )
    elif 0 < max_side < 400:
        gray = gray.resize((w * 2, h * 2), Image.Resampling.LANCZOS)

    return ImageOps.autocontrast(gray, cutoff=1)


def _ocr_pil_image(image: Image.Image) -> str:
    if not _resolve_tesseract_cmd():
        raise pytesseract.TesseractNotFoundError()
    prepared = _prepare_image_for_ocr(image)
    raw_text = pytesseract.image_to_string(
        prepared,
        config="--oem 3 --psm 3",
        timeout=DEFAULT_OCR_TIMEOUT,
    )
    return _clean_text(raw_text)


def extract_image_with_ocr(image_bytes: bytes) -> dict[str, Any]:
    """Extract text from an uploaded image using Tesseract OCR."""
    if not _resolve_tesseract_cmd():
        raise RuntimeError(
            "Tesseract OCR is not installed. Run: sudo apt-get update && sudo apt-get install -y tesseract-ocr"
        )
    with Image.open(io.BytesIO(image_bytes)) as img:
        text = _ocr_pil_image(img)

    pages = [{"page_number": 1, "text": text, "source_type": "ocr"}] if text else []
    return {
        "pages": pages,
        "page_count": 1,
        "text_pages": 0,
        "ocr_pages": 1 if text else 0,
        "extraction_method": "ocr",
        "ocr_warning": None,
    }


def _page_needs_ocr(
    fitz_page: pymupdf.Page,
    selectable_text: str,
    min_page_chars: int,
) -> bool:
    """Decide whether a PDF page needs OCR (empty, garbled, or image-dominated)."""
    if len(selectable_text) < min_page_chars or _looks_garbled_text(selectable_text):
        return True
    if len(selectable_text) >= 250:
        return False
    images = fitz_page.get_images(full=False)
    if not images:
        return False
    page_area = max(1.0, float(fitz_page.rect.width * fitz_page.rect.height))
    try:
        infos = fitz_page.get_image_info(xrefs=False)
        for info in infos:
            bbox = info.get("bbox")
            if bbox and len(bbox) == 4:
                img_area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                if (img_area / page_area) >= 0.25:
                    return True
        return False
    except Exception:
        return True


def _extract_pdf_pypdf_fallback(pdf_bytes: bytes) -> dict[str, Any]:
    """Fallback text extraction if PyMuPDF cannot open a malformed PDF."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = _clean_text(page.extract_text() or "")
        if txt:
            pages.append({"page_number": idx, "text": txt, "source_type": "text"})
    return {
        "pages": pages,
        "page_count": len(reader.pages),
        "text_pages": len(pages),
        "ocr_pages": 0,
        "extraction_method": "pypdf",
        "ocr_warning": None,
    }


def extract_pdf_with_ocr(
    pdf_bytes: bytes,
    min_page_chars: int = DEFAULT_MIN_PAGE_CHARS,
    dpi: int = DEFAULT_OCR_DPI,
) -> dict[str, Any]:
    """Extract text page-by-page using PyMuPDF first, falling back to Tesseract OCR for scanned/image pages."""
    try:
        fitz_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        return _extract_pdf_pypdf_fallback(pdf_bytes)

    total_pages = len(fitz_doc)
    pages: list[dict[str, Any]] = []
    text_pages = 0
    ocr_pages = 0
    ocr_missing_for_scanned = False
    base_zoom = max(1.0, float(dpi) / 72.0)

    try:
        for idx in range(total_pages):
            fitz_page = fitz_doc.load_page(idx)
            selectable_text = _clean_text(fitz_page.get_text("text") or "")
            is_garbled = _looks_garbled_text(selectable_text)

            if not _page_needs_ocr(fitz_page, selectable_text, min_page_chars):
                pages.append(
                    {
                        "page_number": idx + 1,
                        "text": selectable_text,
                        "source_type": "text",
                    }
                )
                text_pages += 1
                continue

            # Page looks scanned, garbled, or image-dominated -> render safely and OCR
            ocr_text = ""
            try:
                max_page_dim = max(1.0, float(fitz_page.rect.width), float(fitz_page.rect.height))
                zoom = min(base_zoom, float(DEFAULT_OCR_MAX_DIM) / max_page_dim)
                zoom = max(1.0, zoom)
                pix = fitz_page.get_pixmap(
                    matrix=pymupdf.Matrix(zoom, zoom),
                    colorspace=pymupdf.csGRAY,
                    alpha=False,
                )
                img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
                ocr_text = _ocr_pil_image(img)
            except pytesseract.TesseractNotFoundError:
                ocr_missing_for_scanned = True
            except Exception:
                ocr_text = ""

            if ocr_text and (is_garbled or len(ocr_text) > len(selectable_text)):
                if (
                    not is_garbled
                    and len(selectable_text) >= min_page_chars
                    and selectable_text.lower() not in ocr_text.lower()
                ):
                    combined_text = f"{selectable_text}\n\n{ocr_text}"
                else:
                    combined_text = ocr_text
                pages.append(
                    {
                        "page_number": idx + 1,
                        "text": combined_text,
                        "source_type": "ocr",
                    }
                )
                ocr_pages += 1
            elif selectable_text and not is_garbled:
                pages.append(
                    {
                        "page_number": idx + 1,
                        "text": selectable_text,
                        "source_type": "text",
                    }
                )
                text_pages += 1
    finally:
        fitz_doc.close()

    if not pages and ocr_missing_for_scanned:
        raise RuntimeError(
            "No selectable text found and Tesseract OCR binary is missing. "
            "Install it with: sudo apt-get update && sudo apt-get install -y tesseract-ocr"
        )

    ocr_warning = None
    if ocr_missing_for_scanned:
        ocr_warning = (
            "Some scanned/image pages could not be OCR'd because Tesseract OCR is not installed. "
            "Run: sudo apt-get update && sudo apt-get install -y tesseract-ocr"
        )

    if ocr_pages > 0 and text_pages > 0:
        method = "hybrid"
    elif ocr_pages > 0:
        method = "ocr"
    else:
        method = "pypdf"

    return {
        "pages": pages,
        "page_count": total_pages,
        "text_pages": text_pages,
        "ocr_pages": ocr_pages,
        "extraction_method": method,
        "ocr_warning": ocr_warning,
    }
