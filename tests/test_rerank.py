"""BedrockReranker (Cohere Rerank 3.5), its settings and `memcisive bedrock check --rerank`.

No request leaves the machine: httpx's MockTransport answers instead of AWS.
"""

import json

import httpx2 as httpx
import pytest

from memcisive import cli, config, rerank
from memcisive.cli import run
from memcisive.main import check_startup
from memcisive.rerank import (
    BedrockReranker,
    Ranked,
    RerankError,
    close_process_rerankers,
    get_process_reranker,
    get_reranker,
)
from memcisive.usage import Usage
from test_embeddings import bedrock_error

API_KEY = "bedrock-api-key-secret"
MODEL = "cohere.rerank-v3-5:0"
DOCS = ["The user has a dog.", "The user drinks tea.", "The user lives in Lisbon."]


def cohere_ok(results=((1, 0.9), (2, 0.1)), units=1):
    body = {"id": "r1", "results": [{"index": i, "relevance_score": s} for i, s in results]}
    if units is not None:
        body["meta"] = {"api_version": {"version": "2"}, "billed_units": {"search_units": units}}
    content = json.dumps(body).encode()  # allows NaN
    return lambda request: httpx.Response(200, content=content,
                                          headers={"Content-Type": "application/json"})


def reranker(handler) -> BedrockReranker:
    return BedrockReranker(API_KEY, "us-east-1", MODEL, transport=httpx.MockTransport(handler))


def recording(handler):
    requests = []

    def record(request):
        requests.append(request)
        return handler(request)

    return requests, record


# ---- requests and responses ---------------------------------------------------------


def test_sends_one_cohere_request_with_the_api_key():
    requests, handler = recording(cohere_ok())
    ranking = reranker(handler).rerank("What does the user drink?", DOCS, top_n=2)

    [request] = requests
    assert str(request.url) == (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.rerank-v3-5%3A0/invoke"
    )
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content) == {
        "query": "What does the user drink?", "documents": DOCS, "top_n": 2, "api_version": 2,
    }
    assert ranking.results == [Ranked(1, 0.9), Ranked(2, 0.1)]
    assert ranking.search_units == 1
    assert ranking.usage(MODEL) == Usage(MODEL, requests=1, input_tokens=0)


def test_results_are_sorted_best_first():
    ranking = reranker(cohere_ok([(0, 0.2), (2, 0.7), (1, 0.5)])).rerank("q", DOCS, 3)
    assert [r.index for r in ranking.results] == [2, 1, 0]


def test_search_units_count_as_requests_and_default_to_one():
    assert reranker(cohere_ok(units=3)).rerank("q", DOCS, 2).usage(MODEL).requests == 3
    assert reranker(cohere_ok(units=None)).rerank("q", DOCS, 2).search_units == 1


def test_top_n_is_kept_within_the_documents():
    requests, handler = recording(cohere_ok([(1, 0.9)]))
    reranker(handler).rerank("q", DOCS, top_n=50)
    reranker(handler).rerank("q", DOCS, top_n=0)
    assert [json.loads(r.content)["top_n"] for r in requests] == [3, 1]


def test_nothing_to_rank_makes_no_call():
    requests, handler = recording(cohere_ok())
    assert reranker(handler).rerank("q", [], 5).results == []
    assert requests == []


@pytest.mark.parametrize(("query", "docs", "message"), [
    ("  ", DOCS, "empty query"),
    ("q", ["x"] * 1001, "more than 1000"),
])
def test_invalid_requests_are_refused_locally(query, docs, message):
    requests, handler = recording(cohere_ok())
    with pytest.raises(RerankError, match=message) as raised:
        reranker(handler).rerank(query, docs, 5)
    assert raised.value.kind == "input" and requests == []


@pytest.mark.parametrize("results", [
    [],  # nothing ranked
    [(3, 0.5)],  # index out of range
    [(-1, 0.5)],
    [(1, 0.5), (1, 0.4)],  # the same text twice
    [(True, 0.5)],
    [(1, float("nan"))],
    [(1, "high")],
    [(0, 0.3), (1, 0.2), (2, 0.1)],  # more than top_n (2)
])
def test_unexpected_responses_are_refused(results):
    with pytest.raises(RerankError, match="unexpected rerank response") as raised:
        reranker(cohere_ok(results)).rerank("q", DOCS, 2)
    assert raised.value.kind == "transient"


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"results": "x"}', b'{"results": [1]}'])
def test_malformed_responses_are_refused(body):
    handler = lambda request: httpx.Response(200, content=body)  # noqa: E731
    with pytest.raises(RerankError, match="unexpected"):
        reranker(handler).rerank("q", DOCS, 2)


# ---- failures -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "error_type", "kind"),
    [(403, "AccessDeniedException", "configuration"), (404, "ResourceNotFoundException",
     "configuration"), (429, "ThrottlingException", "transient"), (500, None, "transient")],
)
def test_bedrock_errors_are_classified(status, error_type, kind):
    with pytest.raises(RerankError) as raised:
        reranker(bedrock_error(status, error_type)).rerank("q", DOCS, 2)
    assert raised.value.kind == kind and raised.value.status == status
    assert API_KEY not in str(raised.value)


def test_rejected_requests_do_not_repeat_bedrocks_message():
    handler = bedrock_error(400, "ValidationException", "Document 2 is: The user's PIN is 1234")
    with pytest.raises(RerankError) as raised:
        reranker(handler).rerank("q", DOCS, 2)
    assert raised.value.kind == "input" and "1234" not in str(raised.value)


def test_timeouts_are_transient():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(RerankError, match="did not answer in time") as raised:
        reranker(handler).rerank("q", DOCS, 2)
    assert raised.value.kind == "transient"


# ---- settings -----------------------------------------------------------------------


def test_defaults_are_cohere_rerank_3_5_in_us_east_1(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", API_KEY)
    with get_reranker() as r:
        assert (r.model, r.region) == ("cohere.rerank-v3-5:0", "us-east-1")


@pytest.mark.parametrize("model", ["amazon.rerank-v1:0", "cohere.rerank-english-v3"])
def test_other_rerank_models_are_refused(monkeypatch, model):
    monkeypatch.setenv("MEMCISIVE_RERANK_MODEL", model)
    with pytest.raises(RuntimeError, match="Cohere Rerank 3.5"):
        config.get_rerank_model()
    with pytest.raises(RuntimeError, match="MEMCISIVE_RERANK_MODEL"):
        check_startup()


def test_one_reranker_per_process(monkeypatch):
    assert get_process_reranker() is None  # no key (development)
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", API_KEY)
    first = get_process_reranker()
    assert first is not None and get_process_reranker() is first
    close_process_rerankers()
    assert get_process_reranker() is not first


# ---- memcisive bedrock check --rerank -----------------------------------------------------


@pytest.fixture
def mock_cohere(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", API_KEY)

    def use(handler):
        monkeypatch.setattr(cli, "get_reranker",
                            lambda: rerank.get_reranker(transport=httpx.MockTransport(handler)))

    return use


def test_bedrock_check_rerank_reports_the_ranking(mock_cohere, capsys):
    mock_cohere(cohere_ok([(1, 0.83), (0, 0.02)]))
    assert run(["bedrock", "check", "--rerank"]) == 0
    out = capsys.readouterr().out
    assert "rerank   cohere.rerank-v3-5:0" in out
    assert "best #2 of 2 (relevance 0.83), 1 search unit(s)" in out
    assert "warning" not in out and "can rerank text" in out and "vector" not in out


def test_bedrock_check_rerank_warns_about_a_wrong_order(mock_cohere, capsys):
    mock_cohere(cohere_ok([(0, 0.6), (1, 0.4)]))
    assert run(["bedrock", "check", "--rerank"]) == 0
    assert "did not rank first" in capsys.readouterr().out


def test_bedrock_check_all_checks_both_and_fails_if_one_fails(mock_cohere, monkeypatch, capsys):
    from test_embeddings import titan_ok
    from memcisive import embeddings

    mock_cohere(bedrock_error(403, "AccessDeniedException", "no access to this model"))
    monkeypatch.setattr(cli, "get_embedder",
                        lambda: embeddings.get_embedder(transport=httpx.MockTransport(titan_ok())))
    assert run(["bedrock", "check", "--all"]) == 1
    captured = capsys.readouterr()
    assert "can embed text" in captured.out and "LLM" not in captured.out
    assert "no access to this model" in captured.err
