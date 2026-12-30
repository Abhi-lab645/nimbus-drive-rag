"""Extract page-aware prose and self-contained table rows for retrieval."""
from __future__ import annotations

import io
import re
import subprocess
import tempfile
import textwrap
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from lxml.etree import XMLSyntaxError


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None = None


class SkipDocument(ValueError):
    """A deterministic exclusion that can be cached until the file changes."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).replace("\x00", "").split())


def _prose(text: str, page: int | None = None) -> list[Chunk]:
    cleaned = _clean(text)
    return [Chunk(piece, page) for piece in textwrap.wrap(cleaned, width=1200)]


def _text_chunks(text: str) -> list[Chunk]:
    chunks = []
    current = ""
    for line in text.splitlines():
        for piece in textwrap.wrap(_clean(line), width=1200) or [""]:
            if len(current) + len(piece) + 1 > 1200:
                if current.strip():
                    chunks.append(Chunk(current.strip()))
                current = ""
            current = f"{current}\n{piece}" if current else piece
    if current.strip():
        chunks.append(Chunk(current.strip()))
    return chunks


def _row(headers: list[str], values: list[str]) -> str:
    return " | ".join(f"{key}: {value}" for key, value in zip(headers, values))


def _docx(data: bytes) -> list[Chunk]:
    try:
        document = Document(io.BytesIO(data))
        chunks = []
        heading = ""
        title = ""
        for item in document.iter_inner_content():
            if isinstance(item, Table):
                rows = [[_clean(cell.text) for cell in row.cells] for row in item.rows]
                if not rows:
                    continue
                labels = rows[0]
                explicit_header = item.rows[0]._tr.find("{*}trPr/{*}tblHeader") is not None
                numeric_columns = any(
                    any(re.search(r"\d", value) for value in row[1:]) for row in rows[1:]
                )
                infer_header = all(labels) and not any(re.search(r"\d", label) for label in labels)
                if len(rows) > 1 and (explicit_header or (infer_header and numeric_columns)):
                    for values in rows[1:]:
                        if len(values) == len(labels):
                            chunks.extend(_prose(f"{title} {_row(labels, values)}"))
                        else:
                            chunks.extend(_prose(" | ".join(values)))
                else:
                    for values in rows:
                        chunks.extend(_prose(" | ".join(values)))
            elif item.text.strip():
                style = item.style.name if item.style else ""
                if style == "Title" or style.startswith("Heading"):
                    heading = _clean(item.text)
                    if not title:
                        title = heading
                    chunks.append(Chunk(heading))
                else:
                    chunks.extend(_prose(f"{heading} {item.text}"))
        return chunks
    except (BadZipFile, PackageNotFoundError, KeyError, ValueError, XMLSyntaxError) as exc:
        raise SkipDocument("corrupt") from exc


def _run(args: list[str]) -> bytes:
    result = subprocess.run(args, capture_output=True, timeout=90)
    if result.returncode:
        error = result.stderr.decode(errors="replace")
        if "password" in error.lower():
            raise SkipDocument("encrypted")
        if args[0] == "pdftotext" and result.returncode == 1:
            raise SkipDocument("corrupt")
        raise RuntimeError(f"{args[0]} failed: {error[:300]}")
    return result.stdout


def _pdf_page(text: str, page: int) -> list[Chunk]:
    if not any(re.search(r"\S\s{2,}\S", line.strip()) for line in text.splitlines()) and len(_clean(text)) <= 1200:
        return _prose(text, page)
    chunks = []
    headers: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        paragraph = []
        for line in block.splitlines():
            cells = re.split(r"\s{2,}", line.strip())
            if len(cells) < 2:
                headers = []
                paragraph.append(line)
                continue
            chunks.extend(_prose(" ".join(paragraph), page))
            paragraph.clear()
            if len(cells) != len(headers):
                headers = cells
                chunks.append(Chunk(" | ".join(headers), page))
            else:
                chunks.append(Chunk(_row(headers, cells), page))
        chunks.extend(_prose(" ".join(paragraph), page))
    return chunks


def _pdf(data: bytes) -> list[Chunk]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "input.pdf"
        path.write_bytes(data)
        text = _run(["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"]).decode()
        pages = text.split("\f")
        if pages[-1] == "":
            pages.pop()
        chunks = []
        for page, content in enumerate(pages, 1):
            if not content.strip():
                image = Path(folder) / "scan"
                _run(["pdftoppm", "-f", str(page), "-l", str(page), "-scale-to", "2500",
                      "-singlefile", "-gray", "-png", str(path), str(image)])
                content = _run(["tesseract", str(image.with_suffix(".png")), "stdout",
                                "-l", "eng"]).decode()
            chunks.extend(_pdf_page(content, page))
        return chunks


def parse(file_name: str, mime_type: str, data: bytes) -> list[Chunk]:
    """Parse a supported source. Google Docs must be exported to DOCX bytes."""
    mime = mime_type.partition(";")[0].lower().strip()
    ext = Path(file_name).suffix.lower()
    if mime in ("", "application/octet-stream"):
        mime = {".pdf": "application/pdf", ".txt": "text/plain",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}.get(ext, "")
    if mime == "text/plain":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        chunks = _text_chunks(text)
    elif mime == "application/pdf":
        chunks = _pdf(data)
    elif mime in ("application/vnd.google-apps.document",
                  "application/vnd.openxmlformats-officedocument.wordprocessingml.document"):
        chunks = _docx(data)
    else:
        raise SkipDocument("unsupported")
    if not chunks:
        raise SkipDocument("empty")
    return chunks
