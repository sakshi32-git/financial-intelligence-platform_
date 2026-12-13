"""
web_pdf_fetcher.py
=================
Utility to download a PDF from a URL, validate it, extract its text using
``pymupdf`` (``fitz``), and return the extracted content along with metadata.
"""

import datetime as dt
from typing import Dict, Any
import urllib.parse

import httpx
import fitz  # pymupdf

# Settings – could be moved to env variables if needed
_MAX_PDF_SIZE = 10 * 1024 * 1024  # 10 MiB
_TIMEOUT = 15.0  # seconds


def _is_valid_url(url: str) -> bool:
    """Very basic URL validation – ensures scheme and netloc are present."""
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def fetch_pdf(url: str) -> Dict[str, Any]:
    """Download a PDF, extract its text and return a dict.

    Returns keys:
        - ``content``: extracted plain text (str)
        - ``source_url``: original URL (str)
        - ``fetched_at``: UTC timestamp (datetime)
    Raises ``ValueError`` for validation or download problems.
    """
    if not _is_valid_url(url):
        raise ValueError(f"Invalid URL: {url}")

    with httpx.Client(timeout=_TIMEOUT) as client:
        resp = client.get(url, follow_redirects=True)
        resp.raise_for_status()
        if int(resp.headers.get("Content-Length", "0")) > _MAX_PDF_SIZE:
            raise ValueError("PDF exceeds maximum allowed size of 10 MiB")
        # Basic check for PDF magic header
        if not resp.content[:4] == b"%PDF":
            raise ValueError("Fetched content is not a valid PDF file")

    # Extract text using pymupdf
    doc = fitz.open(stream=resp.content, filetype="pdf")
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    full_text = "\n".join(text_parts).strip()

    return {
        "content": full_text,
        "source_url": url,
        "fetched_at": dt.datetime.now(dt.timezone.utc),
    }
