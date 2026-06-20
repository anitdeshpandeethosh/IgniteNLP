"""Extract text content from CER documents (PDF, TXT, MD)."""

import os


def parse_cer(file_path: str) -> str:
    """Extract text from a CER file.

    Supports:
        - .txt, .md: Read as UTF-8 text
        - .pdf: Extract text using pdfplumber

    Args:
        file_path: Absolute or relative path to the CER document.

    Returns:
        The full extracted text content.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CER file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    if ext == ".pdf":
        return _extract_pdf(file_path)

    raise ValueError(
        f"Unsupported file format '{ext}'. Supported formats: .txt, .md, .pdf"
    )


def _extract_pdf(file_path: str) -> str:
    """Extract text from a PDF file using pdfplumber."""
    try:
        import pdfplumber
    except ImportError:
        raise ImportError(
            "pdfplumber is required for PDF extraction. Install it: pip install pdfplumber"
        )

    pages_text = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_text.append(f"--- Page {i + 1} ---\n{text}")

            # Also extract tables as text
            tables = page.extract_tables()
            for table in tables:
                if table:
                    table_text = "\n".join(
                        " | ".join(str(cell) if cell else "" for cell in row)
                        for row in table
                    )
                    pages_text.append(f"[Table on Page {i + 1}]\n{table_text}")

    if not pages_text:
        raise ValueError(
            f"No text could be extracted from {file_path}. "
            "The PDF may be scanned/image-only. Convert with OCR first."
        )

    return "\n\n".join(pages_text)
