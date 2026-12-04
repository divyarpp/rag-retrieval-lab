"""
ingest.py - STEP 2: read every PDF and turn it into clean text + metadata.

Input : data/*.pdf
Output: store/pages.json  ->  [{"source", "page", "tenant", "department", "text"}, ...]

Concept: INGESTION = loading documents into plain text the pipeline can use.
Concept: METADATA  = facts ABOUT the text (which file, which page). We keep it
                     so the final answer can cite "(file, page X)" - and
                     PERMISSION metadata (tenant + department, from
                     acl/documents.json) so we can control who sees it.

Run:  python ingest.py
"""
import json
import unicodedata

import pymupdf

from access import load_document_acl
from config import DATA_DIR, PAGES_FILE, STORE_DIR


def clean_page(page) -> str:
    """Return the page text with one paragraph per block.

    PDFs store text as visual lines, so a single sentence can be broken over
    several lines. We read "blocks" (≈ paragraphs) and join the broken lines
    back together, keeping a blank line between paragraphs.
    """
    paragraphs = []
    for block in page.get_text("blocks"):
        text = block[4]                    # index 4 of a block = its text
        text = unicodedata.normalize("NFKC", text)  # turn PDF ligatures like "ﬁ" back into "fi"
        text = " ".join(text.split())      # join broken lines, remove extra spaces
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


def main():
    STORE_DIR.mkdir(exist_ok=True)
    acl = load_document_acl()
    pages = []

    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        # Permission metadata: who owns this document? Missing -> None -> nobody can read it.
        owner = acl.get(pdf_path.name, {})
        doc = pymupdf.open(pdf_path)
        for page_number, page in enumerate(doc, start=1):   # start=1 -> human page numbers
            text = clean_page(page)
            if len(text) < 50:            # skip blank / almost blank pages
                continue
            pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "tenant": owner.get("tenant"),          # which organisation
                "department": owner.get("department"),  # which department may read it
                "text": text,
            })
        warning = "" if owner else "   <-- WARNING: not in acl/documents.json, nobody can read it"
        print(f"Loaded {pdf_path.name}: {len(doc)} pages, owner={owner or None}{warning}")

    PAGES_FILE.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved {len(pages)} pages to {PAGES_FILE.name}")


if __name__ == "__main__":
    main()
