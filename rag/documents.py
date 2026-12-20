"""Page-local text segmentation for searchable PDFs."""

import re
from textwrap import wrap


def split_page(text, size=800, overlap=120):
    """Pack sentences together, keeping a short prefix from the preceding chunk."""
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
        for part in wrap(
            " ".join(sentence.split()), width=size, break_on_hyphens=False
        ):
            if len(current) + len(part) + 1 > size and current:
                yield current
                room = min(overlap, size - len(part) - 1)
                current = current[-room:].partition(" ")[2] if room > 0 else ""
            current = f"{current} {part}".strip()
    if current:
        yield current


def chunks(documents):
    import pymupdf

    passages = []
    for name, content in documents:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError(f"{name} is password protected.")
            start = len(passages)
            for page in pdf:
                text = page.get_text(sort=True)
                passages.extend(
                    (name, page.number + 1, part) for part in split_page(text)
                )
            if len(passages) == start:
                raise ValueError(
                    f"No readable text in {name}. Scanned documents require OCR."
                )
    return passages
