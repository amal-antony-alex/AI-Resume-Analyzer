"""Isolated child process used to parse one PDF from standard input."""

from __future__ import annotations

import sys
from io import BytesIO

from pdfminer.high_level import extract_text

from resume_parser import MAX_PDF_BYTES, MAX_PDF_PAGES


def main() -> int:
    pdf_bytes = sys.stdin.buffer.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        print("PDF exceeds the 10 MB processing limit.", file=sys.stderr)
        return 2
    try:
        text = extract_text(BytesIO(pdf_bytes), maxpages=MAX_PDF_PAGES).strip()
    except Exception as exc:  # noqa: BLE001 - PDF libraries may raise varied malformed-input errors.
        print(type(exc).__name__, file=sys.stderr)
        return 2
    sys.stdout.buffer.write(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
