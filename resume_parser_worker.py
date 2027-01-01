"""Isolated child process used to parse one PDF from standard input."""

from __future__ import annotations

import sys
from io import BytesIO

from pdfminer.high_level import extract_text_to_fp
from pdfminer.layout import LAParams

from resume_parser import MAX_EXTRACTED_TEXT_BYTES, MAX_PDF_BYTES, MAX_PDF_PAGES


class _OutputLimitExceeded(Exception):
    """Raised when parsed text exceeds the worker's bounded output size."""


class _BoundedBytesIO(BytesIO):
    """Collect parser output while enforcing a strict byte limit."""

    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > MAX_EXTRACTED_TEXT_BYTES:
            raise _OutputLimitExceeded
        return super().write(data)


def main() -> int:
    pdf_bytes = sys.stdin.buffer.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        print("PDF exceeds the 10 MB processing limit.", file=sys.stderr)
        return 2
    try:
        output = _BoundedBytesIO()
        extract_text_to_fp(
            BytesIO(pdf_bytes), output, laparams=LAParams(), maxpages=MAX_PDF_PAGES
        )
        text = output.getvalue().strip()
    except _OutputLimitExceeded:
        print("Extracted PDF text exceeds the 1 MB processing limit.", file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001 - PDF libraries may raise varied malformed-input errors.
        print(type(exc).__name__, file=sys.stderr)
        return 2
    sys.stdout.buffer.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
