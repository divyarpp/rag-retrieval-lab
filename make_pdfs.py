"""
make_pdfs.py - turns our fictional Markdown documents into real PDFs.

Why? Real companies keep their knowledge in PDFs, so our RAG pipeline should
read PDFs (with page numbers) just like it would in production.

Run:  python make_pdfs.py
"""
import html

import pymupdf

from config import DATA_DIR, SAMPLE_DOCS_DIR


def markdown_to_html(md_text: str) -> str:
    """A tiny converter for the only Markdown we use: # headings, - bullets, paragraphs."""
    parts, in_list = [], False
    for line in md_text.splitlines():
        line = line.strip()
        if line.startswith("- "):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{html.escape(line[2:])}</li>")
            continue
        if in_list:
            parts.append("</ul>")
            in_list = False
        if line.startswith("## "):
            parts.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            parts.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line:
            parts.append(f"<p>{html.escape(line)}</p>")
    if in_list:
        parts.append("</ul>")
    return "\n".join(parts)


CSS = """
body { font-family: sans-serif; font-size: 11.5pt; }
h1 { font-size: 15pt; } h2 { font-size: 12pt; margin-top: 10px; }
"""


def make_pdf(md_path, pdf_path):
    story = pymupdf.Story(html=markdown_to_html(md_path.read_text(encoding="utf-8")), user_css=CSS)
    writer = pymupdf.DocumentWriter(str(pdf_path))
    page_rect = pymupdf.paper_rect("a5")          # small pages -> documents span several pages
    text_area = page_rect + (40, 40, -40, -40)    # page margins
    more = True
    while more:                                   # keep adding pages until all text is placed
        device = writer.begin_page(page_rect)
        more, _ = story.place(text_area)
        story.draw(device)
        writer.end_page()
    writer.close()


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for md_path in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
        pdf_path = DATA_DIR / (md_path.stem + ".pdf")
        make_pdf(md_path, pdf_path)
        print(f"Created {pdf_path.name} ({len(pymupdf.open(pdf_path))} pages)")
