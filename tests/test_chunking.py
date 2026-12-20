"""Splitting memories into chunks (pure functions, no database)."""

import pytest

from memcisive.memories.chunking import MAX_CHUNK_CHARS, chunk_text


def sentences(n: int, words: int = 8) -> list[str]:
    return [f"Sentence {i} " + " ".join(["word"] * words) + "." for i in range(n)]


def test_short_text_is_one_chunk():
    assert chunk_text("  The user likes tea.\n\nAnd biscuits.  ") == [
        "The user likes tea.\n\nAnd biscuits."
    ]
    assert chunk_text("x" * MAX_CHUNK_CHARS) == ["x" * MAX_CHUNK_CHARS]


def test_blank_text_has_no_chunks():
    assert chunk_text(" \n\n ") == []


def test_paragraphs_are_kept_whole_and_packed():
    paragraphs = [f"Paragraph {i}. " + "a" * 30 for i in range(10)]  # ~44 chars each
    chunks = chunk_text("\n\n".join(paragraphs), max_chars=100, overlap_chars=0)
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0] == "\n\n".join(paragraphs[:2])
    # Every paragraph appears whole, in order.
    assert [p for c in chunks for p in c.split("\n\n")] == paragraphs


def test_long_paragraph_is_split_at_sentences():
    text = " ".join(sentences(20))  # one paragraph, ~900 chars
    chunks = chunk_text(text, max_chars=200, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(c) <= 200 and c.endswith(".") for c in chunks)
    assert " ".join(chunks) == text


def test_long_sentence_is_split_between_words():
    text = " ".join(["memory"] * 100)  # 699 chars, no sentence end
    chunks = chunk_text(text, max_chars=100, overlap_chars=0)
    assert all(len(c) <= 100 for c in chunks)
    assert all(set(c.split()) == {"memory"} for c in chunks)  # no word cut in half
    assert " ".join(chunks) == text


def test_huge_word_is_split_between_characters():
    chunks = chunk_text("y" * 250 + " tail", max_chars=100, overlap_chars=0)
    assert chunks == ["y" * 100, "y" * 100, "y" * 50 + " tail"]


def test_consecutive_chunks_overlap_by_whole_sentences():
    text = " ".join(sentences(20))
    chunks = chunk_text(text, max_chars=200, overlap_chars=60)
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        first_sentence = current.split(". ")[0] + "."
        assert first_sentence in previous  # the next chunk repeats the end of the previous
        assert len(first_sentence) <= 60
    assert all(len(c) <= 200 for c in chunks)
    # Nothing is lost.
    assert all(s in text and any(s in c for c in chunks) for s in sentences(20))


def test_realistic_long_memory_fits_default_size():
    text = "\n\n".join(" ".join(sentences(6, words=20)) for _ in range(12))  # ~10k chars
    chunks = chunk_text(text)
    assert 4 <= len(chunks) <= 8
    assert all(0 < len(c) <= MAX_CHUNK_CHARS for c in chunks)


@pytest.mark.parametrize("max_chars, overlap", [(100, 100), (100, -1)])
def test_invalid_sizes_are_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", max_chars=max_chars, overlap_chars=overlap)
