"""Provider resolution ladder + OpenAI-compatible chat client (plan 0008 §4a)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import inspect_robots_agent._llm as llm_module
from inspect_robots.errors import ConfigError
from inspect_robots_agent._capture import WireCapture
from inspect_robots_agent._llm import ChatClient, resolve_provider

# --- provider resolution ladder ----------------------------------------------


def test_explicit_base_url_wins_over_everything() -> None:
    env = {"OPENROUTER_API_KEY": "or-key", "ANTHROPIC_API_KEY": "ant-key"}
    p = resolve_provider(
        model="anthropic/claude-fable-5",
        base_url="http://localhost:8000/v1",
        api_key_env=None,
        env=env,
    )
    assert p.base_url == "http://localhost:8000/v1"
    assert p.api_key == "or-key"  # default api_key_env is OPENROUTER_API_KEY
    assert p.model == "anthropic/claude-fable-5"  # custom endpoints get the raw string


def test_explicit_base_url_with_custom_key_env() -> None:
    env = {"MY_KEY": "sk-mine"}
    p = resolve_provider(
        model="local/foo", base_url="http://box:1234/v1", api_key_env="MY_KEY", env=env
    )
    assert p.api_key == "sk-mine"


def test_explicit_base_url_without_key_allows_keyless_endpoints() -> None:
    p = resolve_provider(model="m", base_url="http://localhost:8000/v1", api_key_env=None, env={})
    assert p.api_key == ""


def test_anthropic_model_with_anthropic_key() -> None:
    p = resolve_provider(
        model="anthropic/claude-fable-5",
        base_url=None,
        api_key_env=None,
        env={"ANTHROPIC_API_KEY": "ant-key", "OPENROUTER_API_KEY": "or-key"},
    )
    assert "api.anthropic.com" in p.base_url
    assert p.api_key == "ant-key"
    assert p.model == "claude-fable-5"  # provider prefix stripped for the compat endpoint


def test_thinkingmachines_claims_direct_on_the_messages_wire() -> None:
    p = resolve_provider(
        model="thinkingmachines/Inkling",
        base_url=None,
        api_key_env=None,
        env={"TINKER_API_KEY": "tk", "OPENROUTER_API_KEY": "or-key"},
        native_wires=frozenset({"chat", "messages"}),
    )

    assert p.base_url == (
        "https://tinker.thinkingmachines.dev/services/tinker-prod/anthropic/api/v1"
    )
    assert p.api_key == "tk"
    assert p.model == "thinkingmachines/Inkling"
    assert p.wire == "messages"


def test_default_native_wires_routes_thinkingmachines_through_openrouter() -> None:
    p = resolve_provider(
        model="thinkingmachines/Inkling",
        base_url=None,
        api_key_env=None,
        env={"TINKER_API_KEY": "tk", "OPENROUTER_API_KEY": "or-key"},
    )

    assert p.base_url == "https://openrouter.ai/api/v1"
    assert p.model == "thinkingmachines/Inkling"
    assert p.wire == "chat"


def test_thinkingmachines_without_its_key_falls_back_to_openrouter() -> None:
    p = resolve_provider(
        model="thinkingmachines/Inkling",
        base_url=None,
        api_key_env=None,
        env={"OPENROUTER_API_KEY": "or-key"},
        native_wires=frozenset({"chat", "messages"}),
    )

    assert p.base_url == "https://openrouter.ai/api/v1"
    assert p.model == "thinkingmachines/Inkling"


def test_explicit_base_url_bypasses_thinkingmachines_entry() -> None:
    p = resolve_provider(
        model="thinkingmachines/Inkling",
        base_url="http://gateway.test/v1",
        api_key_env="OPENROUTER_API_KEY",
        env={"TINKER_API_KEY": "tk", "OPENROUTER_API_KEY": "or-key"},
        native_wires=frozenset({"chat", "messages"}),
    )

    assert p.base_url == "http://gateway.test/v1"
    assert p.api_key == "or-key"
    assert p.model == "thinkingmachines/Inkling"
    assert p.wire == "chat"


def test_thinkingmachines_peft_checkpoint_suffix_still_claims_direct() -> None:
    p = resolve_provider(
        model="thinkingmachines/Inkling:peft:262144",
        base_url=None,
        api_key_env=None,
        env={"TINKER_API_KEY": "tk"},
        native_wires=frozenset({"chat", "messages"}),
    )

    assert "tinker.thinkingmachines.dev" in p.base_url
    assert p.model == "thinkingmachines/Inkling:peft:262144"
    assert p.wire == "messages"


def test_openai_model_with_openai_key() -> None:
    p = resolve_provider(
        model="openai/gpt-5.2", base_url=None, api_key_env=None, env={"OPENAI_API_KEY": "oai"}
    )
    assert "api.openai.com" in p.base_url
    assert p.api_key == "oai"
    assert p.model == "gpt-5.2"


def test_openrouter_is_the_universal_fallback() -> None:
    p = resolve_provider(
        model="anthropic/claude-fable-5",
        base_url=None,
        api_key_env=None,
        env={"OPENROUTER_API_KEY": "or-key"},  # no ANTHROPIC_API_KEY
    )
    assert "openrouter.ai" in p.base_url
    assert p.model == "anthropic/claude-fable-5"  # OpenRouter takes the full string


@pytest.mark.parametrize(
    ("model", "key_env", "host", "bare"),
    [
        (
            "google/gemini-3.1-flash-lite",
            "GEMINI_API_KEY",
            "googleapis.com",
            "gemini-3.1-flash-lite",
        ),
        ("x-ai/grok-4.3", "XAI_API_KEY", "api.x.ai", "grok-4.3"),
        ("xai/grok-4.3", "XAI_API_KEY", "api.x.ai", "grok-4.3"),
        # Groq serves ids that themselves contain a slash; only the first
        # segment is the routing prefix.
        (
            "groq/meta-llama/llama-4-scout-17b-16e-instruct",
            "GROQ_API_KEY",
            "api.groq.com",
            "meta-llama/llama-4-scout-17b-16e-instruct",
        ),
        ("mistralai/mistral-medium-3", "MISTRAL_API_KEY", "api.mistral.ai", "mistral-medium-3"),
        ("deepseek/deepseek-chat", "DEEPSEEK_API_KEY", "api.deepseek.com", "deepseek-chat"),
        # Atlas Cloud ids are themselves org/model; only the first segment routes.
        (
            "atlascloud/deepseek-ai/deepseek-v4-flash",
            "ATLASCLOUD_API_KEY",
            "api.atlascloud.ai",
            "deepseek-ai/deepseek-v4-flash",
        ),
    ],
)
def test_direct_provider_table(model: str, key_env: str, host: str, bare: str) -> None:
    p = resolve_provider(
        model=model,
        base_url=None,
        api_key_env=None,
        env={key_env: "sk-provider", "OPENROUTER_API_KEY": "or-key"},
    )
    assert host in p.base_url
    assert p.api_key == "sk-provider"  # provider key preferred over OpenRouter
    assert p.model == bare


def test_openrouter_variant_suffix_is_never_claimed_directly() -> None:
    # ":nitro"/":free" mean something to OpenRouter only; the direct endpoint
    # would 404 on them even with the provider key set.
    p = resolve_provider(
        model="google/gemini-3.5-flash:nitro",
        base_url=None,
        api_key_env=None,
        env={"GEMINI_API_KEY": "gk", "OPENROUTER_API_KEY": "or-key"},
    )
    assert "openrouter.ai" in p.base_url
    assert p.model == "google/gemini-3.5-flash:nitro"


def test_fine_tune_colons_still_resolve_directly() -> None:
    # Only the closed variant set defers to OpenRouter; fine-tune ids carry
    # colons that the provider's own API understands.
    p = resolve_provider(
        model="openai/ft:gpt-4o-mini-2024-07-18:org:suffix:id",
        base_url=None,
        api_key_env=None,
        env={"OPENAI_API_KEY": "oai", "OPENROUTER_API_KEY": "or-key"},
    )
    assert "api.openai.com" in p.base_url
    assert p.model == "ft:gpt-4o-mini-2024-07-18:org:suffix:id"


def test_table_provider_without_its_key_falls_back_to_openrouter() -> None:
    p = resolve_provider(
        model="google/gemini-3.5-flash",
        base_url=None,
        api_key_env=None,
        env={"OPENROUTER_API_KEY": "or-key"},  # no GEMINI_API_KEY
    )
    assert "openrouter.ai" in p.base_url
    assert p.model == "google/gemini-3.5-flash"


def test_variant_suffix_without_openrouter_key_is_a_guided_error() -> None:
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        resolve_provider(
            model="google/gemini-3.5-flash:nitro",
            base_url=None,
            api_key_env=None,
            env={"GEMINI_API_KEY": "gk"},
        )


def test_bare_prefix_without_model_id_is_not_claimed() -> None:
    # "anthropic" alone must not resolve to an empty model id on the compat
    # endpoint; it falls through the ladder like any unroutable string.
    p = resolve_provider(
        model="anthropic",
        base_url=None,
        api_key_env=None,
        env={"ANTHROPIC_API_KEY": "ant-key", "OPENROUTER_API_KEY": "or-key"},
    )
    assert "openrouter.ai" in p.base_url
    assert p.model == "anthropic"  # the full unmodified string reaches OpenRouter


def test_bare_prefix_without_openrouter_key_is_a_guided_error() -> None:
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        resolve_provider(
            model="anthropic",
            base_url=None,
            api_key_env=None,
            env={"ANTHROPIC_API_KEY": "ant-key"},  # provider key alone can't route it
        )


def test_guided_error_names_the_new_provider_keys() -> None:
    with pytest.raises(ConfigError) as excinfo:
        resolve_provider(
            model="google/gemini-3.5-flash",
            base_url=None,
            api_key_env=None,
            env={},
            native_wires=frozenset({"chat", "messages"}),
        )
    message = str(excinfo.value)
    assert "GEMINI_API_KEY" in message
    assert "google/*" in message
    assert "TINKER_API_KEY" in message
    assert "thinkingmachines/*" in message


def test_atlascloud_without_its_key_falls_back_to_openrouter_and_is_named_in_hints() -> None:
    p = resolve_provider(
        model="atlascloud/deepseek-ai/deepseek-v4-flash",
        base_url=None,
        api_key_env=None,
        env={"OPENROUTER_API_KEY": "or-key"},
    )
    assert "openrouter.ai" in p.base_url
    assert p.model == "atlascloud/deepseek-ai/deepseek-v4-flash"
    with pytest.raises(ConfigError) as excinfo:
        resolve_provider(
            model="atlascloud/deepseek-ai/deepseek-v4-flash",
            base_url=None,
            api_key_env=None,
            env={},
        )
    assert "$ATLASCLOUD_API_KEY for atlascloud/*" in str(excinfo.value)


def test_default_native_wire_key_hints_omit_messages_only_providers() -> None:
    with pytest.raises(ConfigError) as excinfo:
        resolve_provider(model="thinkingmachines/Inkling", base_url=None, api_key_env=None, env={})

    message = str(excinfo.value)
    assert "TINKER_API_KEY" not in message
    assert "thinkingmachines/*" not in message


def test_missing_model_is_a_guided_error() -> None:
    with pytest.raises(ConfigError, match="INSPECT_ROBOTS_MODEL"):
        resolve_provider(model=None, base_url=None, api_key_env=None, env={})


def test_no_matching_key_is_a_guided_error() -> None:
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY") as excinfo:
        resolve_provider(model="openai/gpt-5.2", base_url=None, api_key_env=None, env={})
    assert "OPENAI_API_KEY" in str(excinfo.value)


# --- chat client ---------------------------------------------------------------


def _tool_call_response() -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "moving now",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "move_joints",
                                "arguments": '{"targets": {"j0": 0.5}, "duration_s": 1.0}',
                            },
                        }
                    ],
                }
            }
        ]
    }


def _client(handler: Any, **kwargs: Any) -> ChatClient:
    provider = resolve_provider(
        model="m", base_url="http://llm.test/v1", api_key_env="K", env={"K": "sk-test"}
    )
    return ChatClient(provider, transport=httpx.MockTransport(handler), **kwargs)


def _wire_rows(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "wire/run-1/scene-e0/calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_complete_sends_wire_format_and_parses_tool_calls() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_tool_call_response())

    client = _client(handler)
    msg = client.complete(
        messages=[{"role": "user", "content": "go"}],
        tools=[{"type": "function", "function": {"name": "move_joints"}}],
        temperature=0.2,
    )
    (request,) = seen
    assert request.url == httpx.URL("http://llm.test/v1/chat/completions")
    assert request.headers["authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body["model"] == "m"
    assert body["tools"][0]["function"]["name"] == "move_joints"
    assert body["temperature"] == 0.2
    assert msg.content == "moving now"
    (call,) = msg.tool_calls
    assert call.id == "call_1"
    assert call.name == "move_joints"
    assert json.loads(call.arguments)["duration_s"] == 1.0


def test_parse_message_preserves_tool_call_extra_content() -> None:
    payload = _tool_call_response()
    extra_content = {"google": {"thought_signature": "sig-blob"}}
    payload["choices"][0]["message"]["tool_calls"][0]["extra_content"] = extra_content

    message = llm_module._parse_message(payload)

    (tool_call,) = message.raw()["tool_calls"]
    assert tool_call["extra_content"] == extra_content


def test_parse_message_omits_absent_tool_call_extra_content() -> None:
    message = llm_module._parse_message(_tool_call_response())

    (tool_call,) = message.raw()["tool_calls"]
    assert "extra_content" not in tool_call


def test_reasoning_effort_is_sent_when_set_and_omitted_when_none() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_tool_call_response())

    client = _client(handler)
    client.complete(messages=[], tools=[], reasoning_effort="low")
    client.complete(messages=[], tools=[])
    assert bodies[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in bodies[1]


def test_keyless_provider_sends_no_authorization_header() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        return httpx.Response(200, json=_tool_call_response())

    provider = resolve_provider(model="m", base_url="http://llm.test/v1", api_key_env=None, env={})
    client = ChatClient(provider, transport=httpx.MockTransport(handler))
    client.complete(messages=[], tools=[])


def test_transient_errors_retry_then_succeed() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json=_tool_call_response())

    client = _client(handler, backoff_s=0.0)
    msg = client.complete(messages=[], tools=[])
    assert calls["n"] == 3
    assert msg.tool_calls


def test_retry_after_header_overrides_exponential_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("inspect_robots_agent._llm.time.sleep", sleeps.append)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, text="slow down")
        return httpx.Response(200, json=_tool_call_response())

    client = _client(handler, backoff_s=1.0)

    client.complete(messages=[], tools=[])

    assert sleeps == [7.0]


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Wed, 21 Oct 2015 07:28:00 GMT", 10.0),
        ("invalid", 2.0),
        ("1.5", 2.0),
        ("+7", 2.0),
        ("1e2", 2.0),
    ],
)
def test_retry_after_date_or_invalid_header_uses_expected_delay(
    monkeypatch: pytest.MonkeyPatch,
    header: str,
    expected: float,
) -> None:
    monkeypatch.setattr("inspect_robots_agent._llm.time.time", lambda: 1445412470.0)
    sleeps: list[float] = []
    monkeypatch.setattr("inspect_robots_agent._llm.time.sleep", sleeps.append)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": header}, text="slow down")
        return httpx.Response(200, json=_tool_call_response())

    _client(handler, backoff_s=2.0).complete(messages=[], tools=[])

    assert sleeps == [expected]


def test_retries_exhausted_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    client = _client(handler, backoff_s=0.0, max_retries=2)
    with pytest.raises(RuntimeError, match="503"):
        client.complete(messages=[], tools=[])


def test_client_error_does_not_retry() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "bad tool schema"}})

    client = _client(handler, backoff_s=0.0)
    with pytest.raises(RuntimeError, match="bad tool schema"):
        client.complete(messages=[], tools=[])
    assert calls["n"] == 1  # 4xx is our bug, not weather; retrying can't help


def test_capture_precedes_nonretryable_4xx_raise(tmp_path: Path) -> None:
    capture = WireCapture()
    capture.begin_trial(str(tmp_path), "run-1", "scene-e0")
    client = _client(
        lambda request: httpx.Response(400, json={"error": {"message": "bad input"}}),
        capture=capture,
    )

    with pytest.raises(RuntimeError, match="bad input"):
        client.complete(messages=[], tools=[])

    (row,) = _wire_rows(tmp_path)
    assert row["status"] == 400
    assert row["response"] == {"error": {"message": "bad input"}}


def test_capture_precedes_malformed_json_200_raise(tmp_path: Path) -> None:
    capture = WireCapture()
    capture.begin_trial(str(tmp_path), "run-1", "scene-e0")
    client = _client(
        lambda request: httpx.Response(200, text="{not-json"),
        capture=capture,
    )

    with pytest.raises(json.JSONDecodeError):
        client.complete(messages=[], tools=[])

    (row,) = _wire_rows(tmp_path)
    assert row["status"] == 200
    assert row["response"] == "{not-json"


def test_capture_precedes_wrong_shape_200_error(tmp_path: Path) -> None:
    capture = WireCapture()
    capture.begin_trial(str(tmp_path), "run-1", "scene-e0")
    client = _client(
        lambda request: httpx.Response(200, json={"choices": [{}]}),
        capture=capture,
    )

    with pytest.raises(RuntimeError, match="missing assistant message"):
        client.complete(messages=[], tools=[])

    (row,) = _wire_rows(tmp_path)
    assert row["status"] == 200
    assert row["response"] == {"choices": [{}]}


def test_capture_retries_share_call_index_and_record_transport_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(200, json=_tool_call_response())

    class _Clock:
        def __init__(self) -> None:
            self._times = iter([10.0, 10.25, 20.0, 20.5])

        def time(self) -> float:
            return next(self._times)

        def sleep(self, seconds: float) -> None:
            return None

    monkeypatch.setattr(llm_module, "time", _Clock())
    capture = WireCapture()
    capture.begin_trial(str(tmp_path), "run-1", "scene-e0")
    client = _client(handler, backoff_s=0.0, capture=capture)

    client.complete(messages=[], tools=[])

    rows = _wire_rows(tmp_path)
    assert [(row["call"], row["attempt"]) for row in rows] == [(0, 0), (0, 1)]
    assert [row["t"] for row in rows] == [10.0, 20.0]
    assert [row["duration_s"] for row in rows] == [0.25, 0.5]
    assert rows[0]["status"] is None
    assert rows[0]["response"] is None
    assert rows[0]["error"] == "offline"
    assert rows[1]["status"] == 200
    assert "error" not in rows[1]


def test_reasoning_tools_rejection_has_responses_wire_guidance() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            text=(
                "Function tools with reasoning_effort are not supported. "
                "To use function tools, use /v1/responses."
            ),
        )

    client = _client(handler, backoff_s=0.0)
    with pytest.raises(RuntimeError) as excinfo:
        client.complete(messages=[], tools=[])

    assert str(excinfo.value).endswith(
        "fix: pass -P wire=responses (needs a direct OpenAI endpoint, e.g. "
        "$OPENAI_API_KEY set), or -P effort=none"
    )


def test_explicit_google_base_url_strips_the_prefix_and_requires_a_key() -> None:
    google = llm_module._DIRECT_PROVIDERS["google"].base_url
    provider = resolve_provider(
        model="google/test-model",
        base_url=google + "/",
        api_key_env="GEMINI_API_KEY",
        env={"GEMINI_API_KEY": "k"},
    )
    assert (provider.base_url, provider.model) == (google, "test-model")
    with pytest.raises(ConfigError, match=r"requires a credential in \$GEMINI_API_KEY"):
        resolve_provider(
            model="google/test-model", base_url=google, api_key_env="GEMINI_API_KEY", env={}
        )


@pytest.mark.parametrize("finish_reason", ["content_filter", "CONTENT_FILTER: safety"])
def test_content_filter_finish_reason_raises_content_filtered(finish_reason: str) -> None:
    payload = {"choices": [{"finish_reason": finish_reason, "message": {"content": None}}]}
    with pytest.raises(llm_module.ContentFilteredError, match="blocked"):
        llm_module._parse_message(payload)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({}, "no valid choice"),
        ({"choices": []}, "no valid choice"),
        ({"choices": ["x"]}, "no valid choice"),
        ({"choices": [{"finish_reason": "length"}]}, r"missing assistant message \(length\)"),
        ({"choices": [{}]}, r"missing assistant message \(unknown\)"),
    ],
)
def test_malformed_choices_raise_runtime_errors(payload: dict[str, Any], match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        llm_module._parse_message(payload)


def test_reasoning_fields_are_replayed_and_chat_usage_is_normalized() -> None:
    details = [{"type": "reasoning.text", "text": "think"}]
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning": "think",
                    "reasoning_details": details,
                    "reasoning_content": None,
                }
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "cost": 0.25,
            "prompt_tokens_details": {"cached_tokens": 6, "cache_write_tokens": True},
            "completion_tokens_details": {"reasoning_tokens": 3},
        },
    }
    message = llm_module._parse_message(payload)
    assert message.usage == {
        "input_tokens": 10,
        "output_tokens": 4,
        "total_tokens": 14,
        "cost_usd": 0.25,
        "cache_read_input_tokens": 6,
        "reasoning_tokens": 3,
    }
    raw = message.raw()
    assert raw["reasoning"] == "think"
    assert raw["reasoning_details"] == details
    assert raw["reasoning_details"] is not details
    assert "reasoning_content" not in raw


@pytest.mark.parametrize("usage", [None, "x", {}, {"prompt_tokens": True}])
def test_absent_or_empty_chat_usage_is_none(usage: Any) -> None:
    payload = {"choices": [{"message": {"content": "ok"}}], "usage": usage}
    assert llm_module._parse_message(payload).usage is None
