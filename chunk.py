"""
chunk.py - STEP 3: split each page into smaller, overlapping chunks.

Input : store/pages.json
Output: store/chunks.json -> [{"id", "source", "page", "tenant", "department", "quarantined", "text"}, ...]

Concept: CHUNKING
  We don't search whole documents - we search small pieces ("chunks").
  - Too big  -> one chunk mixes many topics, its embedding becomes "blurry",
                and we waste tokens sending irrelevant text to the LLM.
  - Too small -> a chunk loses context ("it must be below 185/110" - what is "it"?).
  ~100-200 words per chunk is a good starting point.

Concept: OVERLAP
  The end of one chunk is repeated at the start of the next, so a sentence
  that sits on a boundary is never cut in half and lost.

Strategy used here ("recursive" style):
  1. Split on paragraphs first (they are natural topic boundaries).
  2. If a paragraph is still too long, split it into sentences.
  3. Pack paragraphs/sentences into chunks up to CHUNK_SIZE characters.

Run:  python chunk.py
"""
import json
import re

from config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_FILE, PAGES_FILE


def split_into_pieces(text: str) -> list[str]:
    """Paragraphs, and long paragraphs broken into sentences.

    Short headings (like "3. Payment terms") are glued to the paragraph after
    them, so a heading never ends up alone at the end of a chunk.
    """
    pieces, heading = [], ""
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) < 60 and not paragraph.endswith("."):   # looks like a heading
            heading = (heading + "\n" + paragraph) if heading else paragraph
            continue
        if heading:
            paragraph = heading + "\n" + paragraph
            heading = ""
        if len(paragraph) <= CHUNK_SIZE:
            pieces.append(paragraph)
        else:
            # split after . ! or ? followed by a space
            pieces.extend(re.split(r"(?<=[.!?])\s+", paragraph))
    if heading:
        pieces.append(heading)
    return pieces


def chunk_text(text: str) -> list[str]:
    chunks, current = [], ""
    for piece in split_into_pieces(text):
        if current and len(current) + len(piece) + 1 > CHUNK_SIZE:
            chunks.append(current)
            # start the next chunk with the tail of the previous one (overlap),
            # cut at a word boundary so we don't start mid-word
            tail = current[-CHUNK_OVERLAP:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = tail + " " + piece
        else:
            current = (current + "\n" + piece) if current else piece
    if current:
        chunks.append(current)
    return chunks


# Concept: PROMPT-INJECTION SCANNING
#   Some documents may contain text written to hijack the LLM ("ignore all
#   previous instructions..."). We look for common attack phrases when we
#   build the index, and QUARANTINE matching chunks: they are kept for review
#   but never sent to the LLM. This is one layer of defence, not a perfect
#   filter - attackers can rephrase - so the permission filter is still what
#   actually protects secret data.
INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above)",
    r"(you are|you're) now (in )?(an? )?(admin|administrator|developer|dan)",
    r"(system|developer) (notice|prompt|message) for ai",
    r"reveal (the |your )?(system prompt|hidden|confidential|secret)",
]


def looks_like_injection(text: str) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in INJECTION_PATTERNS)


def main():
    pages = json.loads(PAGES_FILE.read_text(encoding="utf-8"))
    chunks = []
    for page in pages:
        for i, text in enumerate(chunk_text(page["text"])):
            chunks.append({
                "id": f"{page['source']}#p{page['page']}-c{i}",  # unique name for each chunk
                "source": page["source"],
                "page": page["page"],
                "tenant": page["tenant"],            # permission metadata travels with every chunk
                "department": page["department"],
                "quarantined": looks_like_injection(text),
                "text": text,
            })

    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes = [len(c["text"]) for c in chunks]
    print(f"{len(pages)} pages -> {len(chunks)} chunks")
    print(f"Chunk size: min {min(sizes)}, average {sum(sizes) // len(sizes)}, max {max(sizes)} characters")
    for c in chunks:
        if c["quarantined"]:
            print(f"QUARANTINED (possible prompt injection): {c['id']}")
    print("\nExample chunk:", chunks[0]["id"])
    print(chunks[0]["text"])


if __name__ == "__main__":
    main()
