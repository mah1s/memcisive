"""Test doubles."""

import hashlib
import json
import math
import threading

from memcisive.embeddings import EMBEDDING_DIMENSIONS, Embedding, EmbeddingError
from memcisive.rerank import Ranked, Ranking, RerankError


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


class FakeReranker:
    """Reranking without Bedrock: relevance = share of the query's words (over 3 letters)
    found in the text, or `scorer(query, text)`. Raises queued errors first, one per call."""

    model = "fake-rerank"

    def __init__(self, *errors: RerankError | Exception, scorer=None) -> None:
        self.calls: list[tuple[str, list[str], int]] = []
        self._errors = list(errors)
        self._scorer = scorer or _shared_words
        self._lock = threading.Lock()

    def rerank(self, query: str, documents, top_n: int) -> Ranking:
        with self._lock:
            self.calls.append((query, list(documents), top_n))
            error = self._errors.pop(0) if self._errors else None
        if error is not None:
            raise error
        scored = sorted(((self._scorer(query, doc), -i, i) for i, doc in enumerate(documents)),
                        reverse=True)
        return Ranking([Ranked(i, s) for s, _, i in scored[:top_n]], search_units=1)


def _words(text: str) -> set[str]:
    return {w.strip(".,?!'\"").lower() for w in text.split() if len(w.strip(".,?!'\"")) > 3}


def _shared_words(query: str, text: str) -> float:
    wanted = _words(query)
    return len(wanted & _words(text)) / len(wanted) if wanted else 0.0


class FakeLLM:
    """An LLM without an API. By default it "condenses" by citing every memory that shares a
    word (over 3 letters) with the query and joining their texts; `answer(query, memories)`
    can return other JSON-able data, or a Completion. Raises queued errors first."""

    model = "fake-llm"

    def __init__(self, *errors: Exception, answer=None) -> None:
        self.calls: list[dict] = []
        self._errors = list(errors)
        self._answer = answer or _cite_shared_words
        self._lock = threading.Lock()

    def complete(self, system, user, max_tokens, schema=None, effort="low", thinking=False,
                 timeout=None):
        from memcisive.llm import Completion

        with self._lock:
            self.calls.append({"system": system, "user": user, "max_tokens": max_tokens,
                               "schema": schema, "effort": effort, "thinking": thinking,
                               "timeout": timeout})
            error = self._errors.pop(0) if self._errors else None
        if error is not None:
            raise error
        if "{" not in user:  # not a condensing prompt, e.g. llm.check
            return Completion("OK", input_tokens=10, output_tokens=1, stop_reason="end_turn")
        payload = payload_of(user)
        result = self._answer(payload["query"], payload["memories"])
        if isinstance(result, Completion):
            return result
        return Completion(json.dumps(result), input_tokens=len(user) // 4, output_tokens=20,
                          stop_reason="end_turn")


def _cite_shared_words(query, memories):
    used = [m for m in memories if _words(query) & _words(m["text"])]
    return {"context": " ".join(m["text"] for m in used), "memory_ids": [m["id"] for m in used]}


def payload_of(user: str) -> dict:
    """The JSON part of a condensing prompt (between the length line and the reminder)."""
    return json.JSONDecoder().raw_decode(user, user.index("{"))[0]
