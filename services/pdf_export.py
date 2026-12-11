from __future__ import annotations

import io
import re
import textwrap
from datetime import datetime
from typing import Any

PAGE_WIDTH = 612
PAGE_HEIGHT = 792
MARGIN_X = 50
MARGIN_TOP = 54
MARGIN_BOTTOM = 54
CONTENT_WIDTH = PAGE_WIDTH - (MARGIN_X * 2)

# WinAnsi-safe replacements for common Unicode / LaTeX symbols so PDF text stays readable
_UNICODE_MAP = {
    "—": "--",
    "–": "-",
    "−": "-",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "•": "*",
    "·": "*",
    "…": "...",
    "×": "x",
    "÷": "/",
    "±": "+/-",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "≈": "~=",
    "→": "->",
    "←": "<-",
    "⇒": "=>",
    "⇔": "<=>",
    "√": "sqrt",
    "π": "pi",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "θ": "theta",
    "λ": "lambda",
    "μ": "mu",
    "σ": "sigma",
    "Δ": "Delta",
    "Σ": "Sigma",
    "Ω": "Omega",
    "∞": "infinity",
    "°": " deg",
    "²": "^2",
    "³": "^3",
    "¹": "^1",
}


def _clean_for_pdf(text: str) -> str:
    """Normalize Markdown/LaTeX/Unicode into clean Latin-1 readable PDF text."""
    s = str(text or "")
    # Tidy LaTeX fractions and roots before stripping delimiters
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]+)\}", r"\1", s)
    s = (
        s.replace("\\times", " x ")
        .replace("\\cdot", " * ")
        .replace("\\div", " / ")
        .replace("\\pm", " +/- ")
        .replace("\\leq", " <= ")
        .replace("\\geq", " >= ")
        .replace("\\neq", " != ")
        .replace("\\approx", " ~= ")
        .replace("\\pi", "pi")
        .replace("\\infty", "infinity")
        .replace("\\left", "")
        .replace("\\right", "")
    )
    s = re.sub(r"\$\$([\s\S]*?)\$\$", r"\1", s)
    s = re.sub(r"(?<!\d)\$([^$\n]+?)\$", r"\1", s)
    s = re.sub(r"\\[\[\]()]", "", s)

    for src, dst in _UNICODE_MAP.items():
        s = s.replace(src, dst)

    return s.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _format_timestamp(iso_str: str | None) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(iso_str)[:16]


def _layout_conversation_lines(conv: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert conversation metadata and messages into styled drawable PDF lines."""
    lines: list[dict[str, Any]] = []

    title = _clean_for_pdf(conv.get("title") or "Untitled Chat")
    updated = _format_timestamp(conv.get("updatedAt") or conv.get("updated_at"))
    messages = conv.get("messages") or []

    # Document Header
    for wrapped in textwrap.wrap(title, width=54) or ["Untitled Chat"]:
        lines.append({"text": wrapped, "font": "F2", "size": 16, "leading": 22, "indent": 0, "color": "0.08 0.12 0.20"})
    meta_line = f"offGrid Local Chat Export  |  Updated: {updated or 'N/A'}  |  Messages: {len(messages)}"
    lines.append({"text": _clean_for_pdf(meta_line), "font": "F1", "size": 9, "leading": 15, "indent": 0, "color": "0.42 0.47 0.55"})
    lines.append({"rule": True, "leading": 14})

    if not messages:
        lines.append({"text": "(No messages in this conversation.)", "font": "F1", "size": 10.5, "leading": 16, "indent": 0, "color": "0.40 0.45 0.52"})
        return lines

    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or "user").lower()
        role_label = "YOU" if role == "user" else "ASSISTANT"
        ts = _format_timestamp(msg.get("timestamp") or msg.get("created_at"))
        header = f"{role_label}" + (f"  ({ts})" if ts else "")
        role_color = "0.14 0.39 0.92" if role == "user" else "0.04 0.55 0.42"

        lines.append({"text": header, "font": "F2", "size": 10.5, "leading": 16, "indent": 0, "color": role_color})

        raw_content = str(msg.get("content") or "")
        # Split fenced code blocks vs regular prose
        parts = re.split(r"(```[\s\S]*?```)", raw_content)
        for part in parts:
            if not part:
                continue
            if part.startswith("```") and part.endswith("```"):
                inner = part[3:-3]
                inner_lines = inner.splitlines()
                if inner_lines and re.match(r"^[a-zA-Z0-9_+-]+$", inner_lines[0].strip()):
                    lang = _clean_for_pdf(inner_lines[0].strip())
                    lines.append({"text": f"[{lang}]", "font": "F2", "size": 8.5, "leading": 13, "indent": 14, "color": "0.40 0.45 0.52"})
                    code_body = inner_lines[1:]
                else:
                    code_body = inner_lines
                for code_ln in code_body:
                    clean_code = _clean_for_pdf(code_ln.rstrip())
                    wrapped_code = textwrap.wrap(clean_code, width=78, replace_whitespace=False, drop_whitespace=False) or [""]
                    for wc in wrapped_code:
                        lines.append({"text": wc, "font": "F3", "size": 9, "leading": 13, "indent": 14, "color": "0.12 0.16 0.24"})
                lines.append({"spacer": 4})
                continue

            # Regular prose: preserve paragraph breaks
            for para in part.splitlines():
                stripped = para.strip()
                if not stripped:
                    lines.append({"spacer": 6})
                    continue
                # Strip inline markdown emphasis markers cleanly
                cleaned_para = re.sub(r"\*\*([^*]+)\*\*", r"\1", stripped)
                cleaned_para = re.sub(r"`([^`]+)`", r"\1", cleaned_para)
                cleaned_para = _clean_for_pdf(cleaned_para)
                for wline in textwrap.wrap(cleaned_para, width=84) or [""]:
                    lines.append({"text": wline, "font": "F1", "size": 10.5, "leading": 15, "indent": 0, "color": "0.10 0.12 0.16"})

        sources = msg.get("sources") or []
        if sources:
            src_names = ", ".join(
                f"{_clean_for_pdf(s.get('filename', 'PDF'))} p.{s.get('page_number', '?')}"
                for s in sources
            )
            for wsrc in textwrap.wrap(f"Sources: {src_names}", width=88):
                lines.append({"text": wsrc, "font": "F1", "size": 8.5, "leading": 12, "indent": 0, "color": "0.42 0.47 0.55"})

        if idx < len(messages) - 1:
            lines.append({"spacer": 4})
            lines.append({"rule": True, "leading": 12})

    return lines


def _paginate_lines(lines: list[dict[str, Any]]) -> list[list[str]]:
    """Paginate styled lines into PDF page content streams."""
    pages_ops: list[list[str]] = [[]]
    y = PAGE_HEIGHT - MARGIN_TOP

    def new_page() -> None:
        nonlocal y
        pages_ops.append([])
        y = PAGE_HEIGHT - MARGIN_TOP

    for item in lines:
        if "spacer" in item:
            y -= item["spacer"]
            if y < MARGIN_BOTTOM:
                new_page()
            continue

        leading = item.get("leading", 15)
        if y - leading < MARGIN_BOTTOM:
            new_page()

        ops = pages_ops[-1]
        if item.get("rule"):
            rule_y = y - 3
            ops.append("0.82 0.85 0.90 RG 0.6 w")
            ops.append(f"{MARGIN_X} {rule_y:.1f} m {PAGE_WIDTH - MARGIN_X} {rule_y:.1f} l S")
            y -= leading
            continue

        font = item.get("font", "F1")
        size = item.get("size", 10.5)
        indent = item.get("indent", 0)
        color = item.get("color", "0.10 0.12 0.16")
        safe_txt = _pdf_escape(item.get("text", ""))
        x = MARGIN_X + indent
        ops.append(f"BT /{font} {size} Tf {color} rg 1 0 0 1 {x} {y:.1f} Tm ({safe_txt}) Tj ET")
        y -= leading

    # Add page footers
    total_pages = len(pages_ops)
    for page_idx, ops in enumerate(pages_ops, start=1):
        footer = f"offGrid Offline AI Assistant  --  Page {page_idx} of {total_pages}"
        ops.append(
            f"BT /F1 8.5 Tf 0.50 0.54 0.62 rg 1 0 0 1 {MARGIN_X} 28 Tm ({_pdf_escape(footer)}) Tj ET"
        )

    return pages_ops


def generate_conversation_pdf(conversation: dict[str, Any]) -> bytes:
    """Render a complete conversation into a clean, multi-page PDF 1.4 byte stream."""
    lines = _layout_conversation_lines(conversation)
    pages_ops = _paginate_lines(lines)

    # Object numbering:
    # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold, 5: F3 Courier
    # Then pairs (PageObj, ContentObj) starting at object 6
    objects: list[bytes] = []
    page_obj_nums: list[int] = []

    first_page_obj = 6
    for i in range(len(pages_ops)):
        page_obj_nums.append(first_page_obj + i * 2)

    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_nums)} >>\nendobj\n".encode("latin-1"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n")
    objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n")
    objects.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>\nendobj\n")

    for i, ops in enumerate(pages_ops):
        page_num = first_page_obj + i * 2
        content_num = page_num + 1
        stream_bytes = "\n".join(ops).encode("latin-1")

        page_obj = (
            f"{page_num} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Contents {content_num} 0 R "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> >>\n"
            f"endobj\n"
        ).encode("latin-1")
        content_obj = (
            f"{content_num} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))

    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()
