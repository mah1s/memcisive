"""Test doubles."""

import hashlib
import math
import threading

from mem_ai.embeddings import EMBEDDING_DIMENSIONS, Embedding, EmbeddingError


class FakeEmbedder:
    """Deterministic embeddings without Bedrock. Raises queued errors first, one per call.

    Tokens = number of words, so usage totals are easy to predict.
    """

    model = "fake-titan-v2"

    def __init__(self, *errors: EmbeddingError | Exception) -> None:
        self.calls: list[str] = []
        self._errors = list(errors)
        self._lock = threading.Lock()

    def fail_next(self, *errors: EmbeddingError | Exception) -> None:
        with self._lock:
            self._errors.extend(errors)

    def embed(self, text: str) -> Embedding:
        with self._lock:
            self.calls.append(text)
            error = self._errors.pop(0) if self._errors else None
        if error is not None:
            raise error
        return Embedding(vector_for(text), len(text.split()))


def vector_for(text: str) -> list[float]:
    """A unit vector derived from the text (same text, same vector)."""
    seed = hashlib.sha256(text.encode()).digest()
    raw = [seed[i % 32] - 127.5 + i % 3 for i in range(EMBEDDING_DIMENSIONS)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


def transient(message="ThrottlingException (HTTP 429)") -> EmbeddingError:
    return EmbeddingError("transient", message, 429)


def configuration(message="AccessDeniedException (HTTP 403): key expired") -> EmbeddingError:
    return EmbeddingError("configuration", message, 403)


def rejected(message="ValidationException (HTTP 400): the text was rejected.") -> EmbeddingError:
    return EmbeddingError("input", message, 400)


# Words that mean the same thing to ConceptEmbedder.
CONCEPTS = {
    "beverage": ["tea", "coffee", "drink", "drinks", "beverage", "beverages", "espresso"],
    "sport": ["football", "tennis", "sport", "sports", "running", "hiking", "exercise"],
    "travel": ["travel", "trip", "flight", "holiday", "vacation", "stockholm", "paris"],
    "food": ["pasta", "pizza", "food", "eat", "eats", "meal", "dinner", "vegetarian"],
}


class ConceptEmbedder(FakeEmbedder):
    """Vectors by meaning, crudely: texts sharing a concept (see CONCEPTS) point the
    same way even with no words in common, like real embeddings of paraphrases."""

    def embed(self, text: str) -> Embedding:
        with self._lock:
            self.calls.append(text)
            error = self._errors.pop(0) if self._errors else None
        if error is not None:
            raise error
        words = {w.strip(".,?!'\"").lower() for w in text.split()}
        raw = [v * 0.05 for v in vector_for(text)]  # a little noise, so texts differ
        for i, synonyms in enumerate(CONCEPTS.values()):
            if words & set(synonyms):
                raw[i] += 1.0
        norm = math.sqrt(sum(v * v for v in raw))
        return Embedding([v / norm for v in raw], len(text.split()))
