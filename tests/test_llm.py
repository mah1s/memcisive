"""AnthropicLLM (the LLM on the Anthropic API), its settings and `memcisive llm check`.

No request leaves the machine: httpx's MockTransport answers instead of Anthropic.
"""

import json
import logging

import httpx2 as httpx
import pytest

from memcisive import cli, config, llm
from memcisive.cli import run
from memcisive.llm import (
    AnthropicLLM,
    LLMError,
    check_llm_settings,
    close_process_llms,
    get_llm,
    get_process_llm,
)
from memcisive.main import check_startup
from memcisive.usage import Usage

API_KEY = "sk-ant-test-secret"
MODEL = "claude-haiku-5-5"
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
          "additionalProperties": False}


def message(text="OK", stop_reason="end_turn", input_tokens=12, output_tokens=3, blocks=None):
    content = blocks if blocks is not None else [{"type": "text", "text": text}]
    body = {"id": "msg_1", "type": "message", "role": "assistant", "model": MODEL,
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "stop_details": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}
    return lambda request: httpx.Response(200, json=body)


def error(status, message="something went wrong"):
    body = {"type": "error", "error": {"type": "error", "message": message}}
    return lambda request: httpx.Response(status, json=body)


def client(handler, inference_geo=None, max_retries=0) -> AnthropicLLM:
    return AnthropicLLM(API_KEY, MODEL, inference_geo, transport=httpx.MockTransport(handler),
                        max_retries=max_retries)


def recording(handler):
    requests = []

    def record(request):
        requests.append(request)
        return handler(request)

    return requests, record


# ---- requests and responses ---------------------------------------------------------


def test_sends_a_messages_request_with_the_api_key():
    requests, handler = recording(message('{"a": 1}'))
    completion = client(handler).complete("Be brief.", "Say a number.", max_tokens=50,
                                          schema=SCHEMA)

    [request] = requests
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert API_KEY in (request.headers.get("x-api-key", "") + request.headers.get("authorization", ""))
    assert request.headers["anthropic-version"]
    assert json.loads(request.content) == {
        "model": MODEL,
        "max_tokens": 50,
        "system": "Be brief.",
        "messages": [{"role": "user", "content": "Say a number."}],
        "output_config": {"effort": "low",
                          "format": {"type": "json_schema", "schema": SCHEMA}},
        "thinking": {"type": "disabled"},
    }  # no inference_geo: the API's default (anywhere)
    assert completion.text == '{"a": 1}'
    assert (completion.input_tokens, completion.output_tokens) == (12, 3)
    assert completion.stop_reason == "end_turn"
    assert completion.usage(MODEL) == Usage(MODEL, requests=1, input_tokens=12, output_tokens=3)


@pytest.mark.parametrize("geo", ["us", "global"])
def test_inference_geo_is_sent_when_set(geo):
    requests, handler = recording(message())
    client(handler, inference_geo=geo).complete("s", "u", 10)
    assert json.loads(requests[0].content)["inference_geo"] == geo


def test_plain_text_effort_and_thinking_options():
    requests, handler = recording(message())
    client(handler).complete("s", "u", max_tokens=10, effort="medium", thinking=True)
    body = json.loads(requests[0].content)
    assert body["output_config"] == {"effort": "medium"}
    assert body["thinking"] == {"type": "adaptive"}


def test_text_blocks_are_joined_and_others_ignored():
    blocks = [{"type": "thinking", "thinking": "", "signature": "sig"},
              {"type": "text", "text": "Hello, "}, {"type": "text", "text": "world"}]
    assert client(message(blocks=blocks)).complete("s", "u", 10).text == "Hello, world"


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_unfinished_answers_are_returned_with_their_stop_reason(stop_reason):
    completion = client(message("partial", stop_reason=stop_reason)).complete("s", "u", 10)
    assert completion.stop_reason == stop_reason  # the caller decides; usage is still billed
    assert completion.output_tokens == 3


def test_anthropic_environment_variables_are_ignored(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "someone-elses-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "someone-elses-token")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.com")
    requests, handler = recording(message())
    client(handler).complete("s", "u", 10)
    assert requests[0].url.host == "api.anthropic.com"
    headers = " ".join(requests[0].headers.values())
    assert API_KEY in headers and "someone-elses" not in headers


# ---- failures -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, "configuration"), (403, "configuration"), (404, "configuration"),
     (429, "transient"), (500, "transient"), (503, "transient"), (529, "transient")],
)
def test_http_errors_are_classified(status, kind):
    with pytest.raises(LLMError) as raised:
        client(error(status, "invalid x-api-key")).complete("s", "u", 10)
    assert raised.value.kind == kind and raised.value.status == status
    assert f"Anthropic API error (HTTP {status}): invalid x-api-key" == str(raised.value)
    assert API_KEY not in str(raised.value)


@pytest.mark.parametrize("status", [400, 413])
def test_rejected_requests_do_not_repeat_the_apis_message(status):
    # The message may quote the prompt, which contains memories.
    with pytest.raises(LLMError) as raised:
        client(error(status, "Input contains: The user is allergic to peanuts")).complete(
            "s", "u", 10)
    assert raised.value.kind == "input"
    assert "peanuts" not in str(raised.value)


def test_timeouts_and_connection_errors_are_transient():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    for handler, text in [(timeout, "did not answer in time"), (refused, "Could not reach")]:
        with pytest.raises(LLMError, match=text) as raised:
            client(handler).complete("s", "u", 10)
        assert raised.value.kind == "transient"


def test_throttling_is_retried_once():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"retry-after-ms": "1"},
                              json={"type": "error", "error": {"message": "slow down"}})

    with pytest.raises(LLMError):
        client(handler, max_retries=llm.LLM_RETRIES).complete("s", "u", 10)
    assert len(calls) == 2


# ---- settings -----------------------------------------------------------------------


def test_defaults_are_haiku_processed_anywhere(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", API_KEY)
    with get_llm() as c:
        assert (c.model, c.inference_geo) == ("claude-haiku-5-5", None)


def test_api_key_is_required():
    with pytest.raises(RuntimeError, match="MEMCISIVE_ANTHROPIC_API_KEY is not set"):
        get_llm()


def test_api_key_from_file(monkeypatch, tmp_path):
    key_file = tmp_path / "anthropic-api-key"
    key_file.write_text(API_KEY + "\n")
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY_FILE", str(key_file))
    assert config.get_anthropic_api_key() == API_KEY


@pytest.mark.parametrize(("raw", "geo"), [("us", "us"), ("US", "us"), (" global ", "global"),
                                          ("", None)])
def test_inference_geo_setting(monkeypatch, raw, geo):
    monkeypatch.setenv("MEMCISIVE_LLM_INFERENCE_GEO", raw)
    assert config.get_llm_inference_geo() == geo


@pytest.mark.parametrize("raw", ["usa", "eu-north-1", "anywhere"])
def test_unknown_inference_geo_is_refused(monkeypatch, raw):
    monkeypatch.setenv("MEMCISIVE_LLM_INFERENCE_GEO", raw)
    with pytest.raises(RuntimeError, match="MEMCISIVE_LLM_INFERENCE_GEO must be one of global, us"):
        config.get_llm_inference_geo()


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5",
                                   "claude-haiku-4-5-20251001"])
def test_other_claude_models_are_accepted(monkeypatch, model):
    monkeypatch.setenv("MEMCISIVE_LLM_MODEL", model)
    assert config.get_llm_model() == model


@pytest.mark.parametrize("model", ["us.anthropic.claude-haiku-5-5", "gpt-5", "Claude-Haiku",
                                   "claude haiku"])
def test_non_anthropic_api_ids_are_refused(monkeypatch, model):
    monkeypatch.setenv("MEMCISIVE_LLM_MODEL", model)
    with pytest.raises(RuntimeError, match="MEMCISIVE_LLM_MODEL"):
        config.get_llm_model()


# ---- startup ------------------------------------------------------------------------


@pytest.mark.parametrize("env", ["production", "staging"])
def test_startup_outside_development_needs_the_key(monkeypatch, env):
    monkeypatch.setenv("MEMCISIVE_ENV", env)
    with pytest.raises(RuntimeError, match="MEMCISIVE_ANTHROPIC_API_KEY is not set"):
        check_llm_settings()
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", API_KEY)
    check_llm_settings()


def test_development_without_a_key_warns(caplog):
    with caplog.at_level(logging.WARNING):
        check_llm_settings()
    assert "will not be condensed" in caplog.text


@pytest.mark.parametrize(("name", "value"), [("MEMCISIVE_LLM_MODEL", "gpt-5"),
                                             ("MEMCISIVE_LLM_INFERENCE_GEO", "mars")])
def test_invalid_llm_settings_stop_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=name):
        check_startup()


def test_a_key_set_twice_stops_startup(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", API_KEY)
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY_FILE", str(tmp_path / "key"))
    with pytest.raises(RuntimeError, match="not both"):
        check_llm_settings()


def test_one_client_per_process(monkeypatch):
    assert get_process_llm() is None  # no key (development)
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", API_KEY)
    first = get_process_llm()
    assert first is not None and get_process_llm() is first
    monkeypatch.setenv("MEMCISIVE_LLM_INFERENCE_GEO", "us")
    assert get_process_llm() is not first  # settings changed
    close_process_llms()
    assert get_process_llm() is not first


# ---- memcisive llm check ------------------------------------------------------------------


@pytest.fixture
def mock_anthropic(monkeypatch):
    monkeypatch.setenv("MEMCISIVE_ANTHROPIC_API_KEY", API_KEY)

    def use(handler):
        monkeypatch.setattr(cli, "get_llm",
                            lambda: llm.get_llm(transport=httpx.MockTransport(handler)))

    return use


def test_llm_check_reports_the_answer(mock_anthropic, capsys):
    mock_anthropic(message("OK", input_tokens=20, output_tokens=2))
    assert run(["llm", "check"]) == 0
    out = capsys.readouterr().out
    assert "model    claude-haiku-5-5" in out and "geo      anywhere" in out
    assert "reply    'OK' (end_turn)" in out and "tokens   20 in, 2 out" in out
    assert "the LLM answers" in out
    assert API_KEY not in out


def test_llm_check_shows_the_inference_geo(mock_anthropic, monkeypatch, capsys):
    monkeypatch.setenv("MEMCISIVE_LLM_INFERENCE_GEO", "us")
    mock_anthropic(message())
    assert run(["llm", "check"]) == 0
    assert "geo      us" in capsys.readouterr().out


def test_llm_check_explains_key_problems(mock_anthropic, capsys):
    mock_anthropic(error(401, "invalid x-api-key"))
    assert run(["llm", "check"]) == 1
    err = capsys.readouterr().err
    assert "HTTP 401" in err and "Check MEMCISIVE_ANTHROPIC_API_KEY" in err


def test_llm_check_without_a_key(capsys):
    assert run(["llm", "check"]) == 1
    assert "MEMCISIVE_ANTHROPIC_API_KEY is not set" in capsys.readouterr().err
