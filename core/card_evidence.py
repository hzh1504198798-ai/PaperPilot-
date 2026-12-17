from __future__ import annotations

import unicodedata

from schemas import Chunk


def readable_text(text: str) -> str:
    # Broken PDF font maps often emit control codes inside diagram labels.
    # Reject these passages rather than guessing the original characters.
    if any(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in text):
        return ""
    if "\ufffd" in text:
        return ""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def select_card_chunks(chunks: list[Chunk], limit: int = 10) -> list[Chunk]:
    candidates: list[Chunk] = []
    seen: set[tuple[str, str]] = set()
    for chunk in chunks:
        passages = [(span.text, span.page, span) for span in chunk.spans]
        if not passages:
            passages = [(chunk.text, chunk.pages[0] if chunk.pages else -1, None)]
        for text, page, span in passages:
            text = readable_text(text)
            if len(text) < 30:
                continue
            if len(text) > 650:
                text = text[:650].rsplit(" ", 1)[0] + "..."
            signature = (chunk.doc_id, text.casefold())
            if signature in seen:
                continue
            seen.add(signature)
            candidates.append(chunk.model_copy(update={
                "text": text, "pages": [page] if page >= 0 else [],
                "spans": [span.model_copy(update={"text": text})] if span else [],
            }))

    groups = (
        ("abstract",), ("method", "approach", "reasoning", "acting"),
        ("experiment", "benchmark", "dataset", "evaluation", "task"),
        ("result", "outperform", "success rate", "accuracy"),
        ("limitation", "failure", "fails", "challenge", "however"),
        ("conclusion", "discussion"),
    )
    pools = [sorted(
        [i for i, chunk in enumerate(candidates)
         if any(term in (chunk.section + " " + chunk.text).lower() for term in terms)],
        key=lambda i: (
            -sum(term in candidates[i].section.lower() for term in terms),
            -sum(term in candidates[i].text.lower() for term in terms),
        ),
    ) for terms in groups]
    selected: list[int] = []
    while len(selected) < limit:
        previous_count = len(selected)
        for pool in pools:
            candidate = next((i for i in pool if i not in selected), None)
            if candidate is not None:
                selected.append(candidate)
            if len(selected) == limit:
                break
        if len(selected) == previous_count:
            break
    selected.extend(i for i in range(len(candidates)) if i not in selected)
    return [candidates[i] for i in selected[:limit]]


def card_evidence(chunks: list[Chunk]) -> list[dict]:
    return [{"doc_id": c.doc_id, "title": c.title, "chunk_id": c.chunk_id,
             "page": c.pages[0] if c.pages else -1, "section": c.section, "text": c.text}
            for c in chunks]
