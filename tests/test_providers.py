"""Adapters against canned HTTP. Claude tests go through the real Anthropic SDK."""

import json

import httpx
import httpx2
import pytest

from gateway.config import Price, ProviderConfig, Target
from gateway.providers import Anthropic, OpenAICompatible, ProviderError, Unsupported, Usage

BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50}
CLAUDE = Target(provider="anthropic", model="claude-opus-5-6", params={"output_config": {"effort": "low"}})
GPT = Target(provider="openai", model="gpt")


def sse(*events, named=False):
    lines = (f"event: {e['type']}\n" if named else "" for e in events)
    return "".join(f"{n}data: {json.dumps(e)}\n\n" for n, e in zip(lines, events))


def claude(status=200, seen=None, **reply):
    def handle(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx2.Response(status, **reply)

    cfg = ProviderConfig(kind="anthropic", api_key="x")
    return Anthropic(cfg, httpx2.AsyncClient(transport=httpx2.MockTransport(handle)))


def openai(status=200, seen=None, kind="openai", **reply):
    def handle(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(status, **reply)

    return OpenAICompatible(ProviderConfig(kind=kind, api_key="x"), httpx.MockTransport(handle))


async def drain(provider, target, body=BODY):
    usage = Usage()
    return [c async for c in provider.stream(target, body, usage)], usage


def test_cost_discounts_cached_input():
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000, cached_input_tokens=400_000)
    assert usage.cost(Price(input=2, output=10, cached_input=0.5)) == pytest.approx(1.2 + 0.2 + 1)
    assert usage.cost(Price(input=2, output=10)) == pytest.approx(3)


CLAUDE_REPLY = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": "Hello"},
    ],
    "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 7, "cache_read_input_tokens": 5,
              "cache_creation_input_tokens": 0},
}


async def test_claude_request_and_response_translation():
    seen = []
    body = {
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ],
        "max_tokens": 50, "temperature": 0.2, "stop": "END",
    }
    data, usage = await claude(seen=seen, json=CLAUDE_REPLY).complete(CLAUDE, body)
    assert seen == [{
        "model": "claude-opus-5-6", "max_tokens": 50, "system": "Be brief",
        "messages": [{"role": "user", "content": "hi"}],
        "stop_sequences": ["END"], "output_config": {"effort": "low"},
    }]
    assert data["choices"][0]["message"]["content"] == "Hello"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (15, 5, 7)


async def test_claude_refusal_is_a_content_filter():
    reply = CLAUDE_REPLY | {"stop_reason": "refusal", "content": []}
    data, _ = await claude(json=reply).complete(CLAUDE, BODY)
    assert data["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.parametrize("extra", [
    {"tools": [{}]},
    {"response_format": {"type": "json_object"}},
    {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
])
async def test_claude_declines_what_it_cannot_translate(extra):
    with pytest.raises(Unsupported):
        await claude(json={}).complete(CLAUDE, BODY | extra)


CLAUDE_START = {"type": "message_start", "message": CLAUDE_REPLY | {
    "content": [], "stop_reason": None, "usage": {"input_tokens": 10, "output_tokens": 1}}}
CLAUDE_TEXT = [
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
]
CLAUDE_END = [
    {"type": "message_delta", "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
     "usage": {"output_tokens": 9}},
    {"type": "message_stop"},
]


def claude_stream(*events):
    return claude(text=sse(*events, named=True), headers={"content-type": "text/event-stream"})


async def test_claude_streaming():
    chunks, usage = await drain(claude_stream(CLAUDE_START, *CLAUDE_TEXT, *CLAUDE_END), CLAUDE)
    choices = [c["choices"][0] for c in chunks]
    assert "".join(c["delta"].get("content", "") for c in choices) == "Hello"
    assert choices[-1]["finish_reason"] == "length"
    assert (usage.input_tokens, usage.output_tokens) == (10, 9)


async def test_claude_error_event_inside_stream():
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    with pytest.raises(ProviderError) as exc:
        await drain(claude_stream(CLAUDE_START, error), CLAUDE)
    assert exc.value.reason == "overloaded" and exc.value.retryable


async def test_truncated_streams_are_errors():
    with pytest.raises(ProviderError, match="early"):
        await drain(claude_stream(CLAUDE_START, *CLAUDE_TEXT), CLAUDE)
    partial = {"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]}
    with pytest.raises(ProviderError, match="early"):
        await drain(openai(text=sse(partial)), GPT)


@pytest.mark.parametrize("status,reason,retryable", [
    (400, "invalid_request", False), (401, "auth", True), (404, "model_not_found", True),
    (429, "rate_limited", True), (500, "upstream_error", True), (529, "overloaded", True),
])
async def test_status_mapping_matches_across_providers(status, reason, retryable):
    reply = {"json": {"type": "error", "error": {"type": "x", "message": "no"}},
             "headers": {"retry-after": "7"}}
    for provider, target in [(claude(status, **reply), CLAUDE), (openai(status, **reply), GPT)]:
        with pytest.raises(ProviderError) as exc:
            await provider.complete(target, BODY)
        assert (exc.value.reason, exc.value.retryable, exc.value.status) == (reason, retryable, status)
        if retryable:
            assert exc.value.retry_after_s == 7


@pytest.mark.parametrize("kind,field", [("openai", "max_completion_tokens"), ("ollama", "max_tokens")])
async def test_output_cap_field_per_provider(kind, field):
    seen = []
    await openai(seen=seen, kind=kind, json={"choices": []}).complete(GPT, BODY)
    assert seen == [{"model": "gpt", "messages": BODY["messages"], field: 50}]


async def test_network_failures_are_retryable():
    def boom(request):
        raise httpx.ConnectError("refused")

    provider = OpenAICompatible(ProviderConfig(kind="ollama"), httpx.MockTransport(boom))
    with pytest.raises(ProviderError) as exc:
        await provider.complete(GPT, BODY)
    assert exc.value.reason == "connection" and exc.value.retryable
