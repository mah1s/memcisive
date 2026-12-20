"""BedrockEmbedder, its settings and `memcisive bedrock check`, against a mock Bedrock.

No request leaves the machine: httpx's MockTransport answers instead of AWS.
"""

import json

import httpx2 as httpx
import pytest

from memcisive import cli, config
from memcisive.cli import run
from memcisive.embeddings import EMBEDDING_DIMENSIONS, BedrockEmbedder, EmbeddingError, get_embedder

API_KEY = "bedrock-api-key-secret"
MODEL = "amazon.titan-embed-text-v2:0"
VECTOR = [0.01 * (i % 7) for i in range(EMBEDDING_DIMENSIONS)]


def titan_ok(vector=VECTOR, tokens=9):
    body = json.dumps({"embedding": vector, "inputTextTokenCount": tokens})  # allows NaN
    return lambda request: httpx.Response(
        200, content=body.encode(), headers={"Content-Type": "application/json"}
    )


def bedrock_error(status, error_type=None, message="something went wrong"):
    headers = {"x-amzn-ErrorType": f"{error_type}:http://internal.amazon.com/"} if error_type else {}
    return lambda request: httpx.Response(status, headers=headers, json={"message": message})


def embedder(handler, region="eu-north-1", model=MODEL) -> BedrockEmbedder:
    return BedrockEmbedder(API_KEY, region, model, transport=httpx.MockTransport(handler))


# ---- requests and responses ---------------------------------------------------------


def test_sends_one_titan_request_with_the_api_key():
    requests = []

    def handler(request):
        requests.append(request)
        return titan_ok()(request)

    result = embedder(handler).embed("the user prefers green tea")

    [request] = requests
    assert request.method == "POST"
    assert str(request.url) == (
        "https://bedrock-runtime.eu-north-1.amazonaws.com/model/"
        "amazon.titan-embed-text-v2%3A0/invoke"
    )
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content) == {
        "inputText": "the user prefers green tea",
        "dimensions": 1024,
        "normalize": True,
    }
    assert result.vector == VECTOR
    assert result.input_tokens == 9


def test_region_selects_the_endpoint():
    urls = []

    def handler(request):
        urls.append(request.url.host)
        return titan_ok()(request)

    embedder(handler, region="eu-central-1").embed("x")
    assert urls == ["bedrock-runtime.eu-central-1.amazonaws.com"]


def test_empty_text_is_not_sent():
    def handler(request):
        raise AssertionError("no request expected")

    with pytest.raises(EmbeddingError) as exc:
        embedder(handler).embed("  \n")
    assert exc.value.kind == "input"


@pytest.mark.parametrize(
    "vector",
    [
        VECTOR[:512],                                   # wrong size (other dimensions setting)
        [*VECTOR[:-1], "0.1"],                          # not a number
        [*VECTOR[:-1], True],
        [*VECTOR[:-1], float("nan")],             # Python's json reads NaN
    ],
)
def test_malformed_vectors_are_rejected(vector):
    with pytest.raises(EmbeddingError) as exc:
        embedder(titan_ok(vector=vector)).embed("x")
    assert exc.value.kind == "configuration"


@pytest.mark.parametrize(
    "response",
    [
        lambda r: httpx.Response(200, text="not json"),
        lambda r: httpx.Response(200, json={"embedding": VECTOR}),  # no token count
        lambda r: httpx.Response(200, json={"embedding": VECTOR, "inputTextTokenCount": -1}),
        lambda r: httpx.Response(200, json=[1, 2]),
    ],
)
def test_unexpected_responses_are_transient(response):
    with pytest.raises(EmbeddingError) as exc:
        embedder(response).embed("x")
    assert exc.value.kind == "transient"


# ---- errors -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status, error_type, kind",
    [
        (429, "ThrottlingException", "transient"),
        (400, "ServiceQuotaExceededException", "transient"),
        (500, "InternalServerException", "transient"),
        (503, "ServiceUnavailableException", "transient"),
        (408, "ModelTimeoutException", "transient"),
        (424, "ModelErrorException", "transient"),
        (502, None, "transient"),
        (403, "AccessDeniedException", "configuration"),
        (403, "UnrecognizedClientException", "configuration"),
        (404, "ResourceNotFoundException", "configuration"),
        (401, None, "configuration"),
        (400, "ValidationException", "input"),
        (400, None, "input"),
        (413, None, "configuration"),
    ],
)
def test_errors_are_classified(status, error_type, kind):
    with pytest.raises(EmbeddingError) as exc:
        embedder(bedrock_error(status, error_type)).embed("x")
    assert exc.value.kind == kind
    assert exc.value.status == status
    assert f"HTTP {status}" in str(exc.value)


def test_configuration_errors_keep_bedrocks_explanation():
    handler = bedrock_error(403, "AccessDeniedException", "You don't have access to the model")
    with pytest.raises(EmbeddingError, match="You don't have access to the model"):
        embedder(handler).embed("x")


def test_rejected_text_is_not_repeated_in_the_error():
    # Error text is stored in embedding_jobs.last_error, which isn't private per client.
    handler = bedrock_error(400, "ValidationException", "Malformed input: 'my secret diary'")
    with pytest.raises(EmbeddingError) as exc:
        embedder(handler).embed("my secret diary")
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectTimeout("slow"), httpx.ReadTimeout("slow"), httpx.ConnectError("refused")],
)
def test_network_failures_are_transient(failure):
    def handler(request):
        raise failure

    with pytest.raises(EmbeddingError) as exc:
        embedder(handler).embed("x")
    assert exc.value.kind == "transient"


def test_api_key_never_appears_in_errors():
    handlers = [
        bedrock_error(403, "AccessDeniedException", "denied"),
        bedrock_error(400, "ValidationException"),
        lambda r: (_ for _ in ()).throw(httpx.ConnectError(f"failed for {r.url}")),
    ]
    for handler in handlers:
        with pytest.raises(EmbeddingError) as exc:
            embedder(handler).embed("x")
        assert API_KEY not in str(exc.value)
        assert exc.value.__cause__ is None  # no chained exception carrying request details


# ---- settings -----------------------------------------------------------------------


def test_defaults_are_us_east_1_and_titan_v2(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", API_KEY)
    with get_embedder() as e:
        assert (e.region, e.model) == ("us-east-1", "amazon.titan-embed-text-v2:0")


def test_api_key_is_required():
    with pytest.raises(RuntimeError, match="MEMCISIVE_BEDROCK_API_KEY is not set"):
        get_embedder()


def test_api_key_from_file(monkeypatch, tmp_path):
    key_file = tmp_path / "bedrock-key"
    key_file.write_text(API_KEY + "\n")
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY_FILE", str(key_file))
    assert config.get_bedrock_api_key() == API_KEY


@pytest.mark.parametrize("region", ["stockholm", "eu-north", "EU_NORTH_1", "eu-north-1/x"])
def test_invalid_region_is_refused(monkeypatch, region):
    monkeypatch.setenv("MEMCISIVE_BEDROCK_REGION", region)
    with pytest.raises(RuntimeError, match="MEMCISIVE_BEDROCK_REGION"):
        config.get_bedrock_region()


@pytest.mark.parametrize(
    "model", ["cohere.embed-english-v3", "amazon.titan-embed-text-v1", "amazon.titan-embed-g1-text-02"]
)
def test_only_titan_v2_models_are_accepted(monkeypatch, model):
    monkeypatch.setenv("MEMCISIVE_EMBEDDING_MODEL", model)
    with pytest.raises(RuntimeError, match="Titan Text Embeddings V2"):
        config.get_embedding_model()


# ---- memcisive bedrock check ------------------------------------------------------------


@pytest.fixture
def mock_bedrock(monkeypatch):
    """Make the CLI talk to a mock Bedrock answering with `handler`."""
    monkeypatch.setenv("MEMCISIVE_BEDROCK_API_KEY", API_KEY)

    def use(handler):
        monkeypatch.setattr(
            cli, "get_embedder", lambda: get_embedder(transport=httpx.MockTransport(handler))
        )

    return use


def test_bedrock_check_reports_success(mock_bedrock, capsys):
    mock_bedrock(titan_ok(tokens=11))
    assert run(["bedrock", "check"]) == 0
    out = capsys.readouterr().out
    assert "us-east-1" in out and MODEL in out
    assert "1024 dimensions" in out and "tokens   11" in out
    assert API_KEY not in out


def test_bedrock_check_explains_configuration_errors(mock_bedrock, capsys):
    mock_bedrock(bedrock_error(403, "AccessDeniedException", "Invalid API key"))
    assert run(["bedrock", "check"]) == 1
    err = capsys.readouterr().err
    assert "Invalid API key" in err and "MEMCISIVE_BEDROCK_API_KEY" in err


def test_bedrock_check_without_a_key(capsys):
    assert run(["bedrock", "check"]) == 1
    assert "MEMCISIVE_BEDROCK_API_KEY is not set" in capsys.readouterr().err
