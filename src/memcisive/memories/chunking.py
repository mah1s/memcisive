"""Split a memory's text into chunks for search.

Each chunk is searched (and, from Phase 3, embedded) on its own, so a long
memory can match on the part that is relevant. Most memories are short and
stay one chunk.

Text is split at paragraph breaks first, then at sentence ends, and only as a
last resort between words (or, for a single huge "word", between characters).
Consecutive chunks overlap by up to OVERLAP_CHARS of whole sentences or
paragraphs, so a fact that straddles a boundary is still found.

Sizes are in characters as a stand-in for tokens (~4 characters per English
token); they are tuned to the embedding model in Phase 3. Changing them affects
only memories stored afterwards.
"""

import re

MAX_CHUNK_CHARS = 2000  # ~500 tokens
OVERLAP_CHARS = 200

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# A piece of text plus the separator that goes before it when it is not the
# first piece of a chunk ("\n\n" between paragraphs, " " within one).
type _Unit = tuple[str, str]


def chunk_text(
    text: str, max_chars: int = MAX_CHUNK_CHARS, overlap_chars: int = OVERLAP_CHARS
) -> list[str]:
    """Return the chunks of `text`, each at most `max_chars` long and non-empty."""
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be at least 0 and less than max_chars")
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    return _pack(_units(text, max_chars), max_chars, overlap_chars)


def _units(text: str, max_chars: int) -> list[_Unit]:
    """Paragraphs, with any too long for one chunk broken into sentences or smaller."""
    units: list[_Unit] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces = [paragraph]
        else:
            pieces = [
                piece
                for sentence in _SENTENCE_END.split(paragraph)
                for piece in _split_long(sentence, max_chars)
            ]
        units.extend(("\n\n" if i == 0 else " ", piece) for i, piece in enumerate(pieces))
    return units


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split one sentence that doesn't fit into one chunk: between words, if possible."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for word in text.split():
        while len(word) > max_chars:  # no spaces to split at
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _length(units: list[_Unit]) -> int:
    return sum(len(text) for _, text in units) + sum(len(sep) for sep, _ in units[1:])


def _render(units: list[_Unit]) -> str:
    return units[0][1] + "".join(sep + text for sep, text in units[1:])


def _pack(units: list[_Unit], max_chars: int, overlap_chars: int) -> list[str]:
    """Join consecutive units into chunks of at most max_chars, with overlap."""
    chunks: list[str] = []
    current: list[_Unit] = []
    for unit in units:
        if current and _length([*current, unit]) > max_chars:
            chunks.append(_render(current))
            # Start the next chunk with the previous one's last units, up to overlap_chars.
            carry: list[_Unit] = []
            for previous in reversed(current):
                if _length([previous, *carry]) > overlap_chars:
                    break
                carry.insert(0, previous)
            while carry and _length([*carry, unit]) > max_chars:
                carry.pop(0)
            current = carry
        current.append(unit)
    if current:
        chunks.append(_render(current))
    return chunks
