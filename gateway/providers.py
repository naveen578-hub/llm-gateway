"""Upstream adapters. Each speaks its provider's API and returns OpenAI-shaped data."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic
import httpx

from .config import Price, ProviderConfig, Target


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0  # subset of input_tokens

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def cost(self, price: Price) -> float:
        cached_price = price.input if price.cached_input is None else price.cached_input
        fresh = self.input_tokens - self.cached_input_tokens
        return (
            fresh * price.input
            + self.cached_input_tokens * cached_price
            + self.output_tokens * price.output
        ) / 1_000_000

    def as_openai(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.input_tokens,
            "completion_tokens": self.output_tokens,
            "total_tokens": self.total,
        }


class ProviderError(Exception):
    """An upstream call failed. `retryable` means another target may succeed."""

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        retryable: bool,
        status: int | None = None,
        retry_after_s: float | None = None,
    ):
        super().__init__(message)
        self.reason = reason
        self.retryable = retryable
        self.status = status
        self.retry_after_s = retry_after_s


class Unsupported(Exception):
    """This provider cannot represent the request; try a different one."""


class Provider(Protocol):
    async def complete(self, target: Target, body: dict) -> tuple[dict, Usage]: ...

    # Yields OpenAI chunks; the usage object is filled in as the stream reports it.
    def stream(self, target: Target, body: dict, usage: Usage) -> AsyncIterator[dict]: ...

    async def close(self) -> None: ...


def error_from_status(status: int, message: str, retry_after: str | None = None) -> ProviderError:
    # Only a problem with the caller's own request is final. Auth, billing and
    # unknown-model errors are this upstream's problem, so another may still work.
    if status in (400, 413, 422):
        return ProviderError("invalid_request", message, retryable=False, status=status)
    reason = {
        401: "auth",
        402: "billing",
        403: "auth",
        404: "model_not_found",
        408: "timeout",
        429: "rate_limited",
        504: "timeout",
        529: "overloaded",
    }.get(status, "upstream_error")
    try:
        wait = float(retry_after) if retry_after else None
    except ValueError:  # the HTTP-date form
        wait = None
    return ProviderError(reason, message, retryable=True, status=status, retry_after_s=wait)


# --------------------------------------------------------------- OpenAI / Ollama


class OpenAICompatible:
    """OpenAI, and Ollama through its OpenAI-compatible endpoint."""

    def __init__(self, cfg: ProviderConfig, transport: httpx.AsyncBaseTransport | None = None):
        default = "https://api.openai.com/v1" if cfg.kind == "openai" else "http://localhost:11434/v1"
        # OpenAI's newer models reject max_tokens; Ollama only knows max_tokens.
        self._max_field = "max_completion_tokens" if cfg.kind == "openai" else "max_tokens"
        self._http = httpx.AsyncClient(
            base_url=cfg.base_url or default,
            headers={"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {},
            timeout=httpx.Timeout(cfg.timeout_s, connect=cfg.connect_timeout_s),
            transport=transport,
        )

    def _payload(self, target: Target, body: dict) -> dict:
        payload = {k: v for k, v in body.items() if k not in ("max_tokens", "max_completion_tokens")}
        payload |= {"model": target.model, self._max_field: body["max_tokens"], **target.params}
        return payload

    async def complete(self, target: Target, body: dict) -> tuple[dict, Usage]:
        try:
            response = await self._http.post("/chat/completions", json=self._payload(target, body))
            if response.is_error:
                raise self._error(response)
            data = response.json()
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError("bad_response", "upstream sent invalid JSON", retryable=True) from exc
        usage = Usage()
        _read_usage(usage, data.get("usage"))
        return data, usage

    async def stream(self, target: Target, body: dict, usage: Usage) -> AsyncIterator[dict]:
        payload = self._payload(target, body) | {
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        finished = False
        try:
            async with self._http.stream("POST", "/chat/completions", json=payload) as response:
                if response.is_error:
                    await response.aread()
                    raise self._error(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise ProviderError("upstream_error", str(chunk["error"]), retryable=True)
                    _read_usage(usage, chunk.pop("usage", None))
                    if chunk.get("choices"):
                        finished |= any(c.get("finish_reason") for c in chunk["choices"])
                        yield chunk
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError("bad_response", "upstream sent invalid JSON", retryable=True) from exc
        if not finished:
            raise ProviderError("truncated", "upstream closed the stream early", retryable=True)

    @staticmethod
    def _error(response: httpx.Response) -> ProviderError:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = f"HTTP {response.status_code}"
        return error_from_status(response.status_code, message, response.headers.get("retry-after"))

    async def close(self) -> None:
        await self._http.aclose()


def _read_usage(usage: Usage, raw: dict | None) -> None:
    if raw:
        usage.input_tokens = raw.get("prompt_tokens") or 0
        usage.output_tokens = raw.get("completion_tokens") or 0
        usage.cached_input_tokens = (raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def _transport_error(exc: httpx.HTTPError) -> ProviderError:
    reason = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection"
    return ProviderError(reason, f"{type(exc).__name__}: {exc}", retryable=True)


# -------------------------------------------------------------------- Anthropic

_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}

# Claude's API no longer accepts sampling settings; the rest are bookkeeping
# fields with no effect on the answer. Dropping them keeps failover working.
ANTHROPIC_IGNORED = frozenset(
    "temperature top_p frequency_penalty presence_penalty seed user metadata store "
    "service_tier stream_options".split()
)
_ANTHROPIC_HANDLED = frozenset(
    "model messages stream stop max_tokens max_completion_tokens".split()
)


class Anthropic:
    def __init__(self, cfg: ProviderConfig, http_client: Any = None):
        self._client = anthropic.AsyncAnthropic(
            api_key=cfg.api_key,
            base_url=cfg.base_url or "https://api.anthropic.com",
            timeout=anthropic.Timeout(cfg.timeout_s, connect=cfg.connect_timeout_s),
            max_retries=0,  # the router fails over instead of retrying in place
            http_client=http_client,
        )

    @staticmethod
    def to_request(target: Target, body: dict) -> dict:
        extra = [
            k
            for k, v in body.items()
            if v is not None and k not in _ANTHROPIC_HANDLED and k not in ANTHROPIC_IGNORED
            and not (k == "n" and v == 1)
        ]
        if extra:
            raise Unsupported(f"no Claude translation for: {', '.join(sorted(extra))}")

        system: list[str] = []
        messages: list[dict] = []
        for message in body["messages"]:
            role = message.get("role")
            text = _text_only(message)
            if role in ("system", "developer"):
                system.append(text)
            elif role in ("user", "assistant"):
                messages.append({"role": role, "content": text})
            else:
                raise Unsupported(f"no Claude translation for role {role!r}")
        if not messages or messages[-1]["role"] != "user":
            raise Unsupported("Claude needs the last message to come from the user")

        request = {
            "model": target.model,
            "max_tokens": body["max_tokens"],
            "messages": messages,
            **target.params,
        }
        if system:
            request["system"] = "\n\n".join(system)
        if stop := body.get("stop"):
            request["stop_sequences"] = [stop] if isinstance(stop, str) else stop
        return request

    async def complete(self, target: Target, body: dict) -> tuple[dict, Usage]:
        request = self.to_request(target, body)
        try:
            message = await self._client.messages.create(**request)
        except anthropic.APIError as exc:
            raise _anthropic_error(exc) from exc
        usage = Usage()
        _read_anthropic_usage(usage, message.usage)
        text = "".join(b.text for b in message.content if b.type == "text")
        return {
            "id": message.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": message.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": _STOP_REASONS.get(message.stop_reason or "", "stop"),
                }
            ],
            "usage": usage.as_openai(),
        }, usage

    async def stream(self, target: Target, body: dict, usage: Usage) -> AsyncIterator[dict]:
        request = self.to_request(target, body)
        base = {"object": "chat.completion.chunk", "created": int(time.time())}

        def chunk(delta: dict, finish: str | None = None) -> dict:
            return base | {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        finished = False
        try:
            async with await self._client.messages.create(**request, stream=True) as events:
                async for event in events:
                    if event.type == "message_start":
                        base |= {"id": event.message.id, "model": event.message.model}
                        _read_anthropic_usage(usage, event.message.usage)
                        yield chunk({"role": "assistant", "content": ""})
                    elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                        yield chunk({"content": event.delta.text})
                    elif event.type == "message_delta":
                        usage.output_tokens = event.usage.output_tokens  # cumulative
                        if event.delta.stop_reason:
                            finished = True
                            yield chunk({}, _STOP_REASONS.get(event.delta.stop_reason, "stop"))
        except anthropic.APIError as exc:
            raise _anthropic_error(exc) from exc
        if not finished:
            raise ProviderError("truncated", "upstream closed the stream early", retryable=True)

    async def close(self) -> None:
        await self._client.close()


def _text_only(message: dict) -> str:
    if message.get("tool_calls"):
        raise Unsupported("no Claude translation for tool calls")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
        for p in content
    ):
        return "".join(p["text"] for p in content)
    raise Unsupported("only text content can be translated for Claude")


def _read_anthropic_usage(usage: Usage, raw: Any) -> None:
    # input_tokens excludes cached tokens here, unlike OpenAI's prompt_tokens.
    cached = raw.cache_read_input_tokens or 0
    usage.input_tokens = raw.input_tokens + cached + (raw.cache_creation_input_tokens or 0)
    usage.cached_input_tokens = cached
    usage.output_tokens = raw.output_tokens


def _anthropic_error(exc: anthropic.APIError) -> ProviderError:
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError("timeout", str(exc), retryable=True)
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code >= 400:
            return error_from_status(
                exc.status_code, exc.message, exc.response.headers.get("retry-after")
            )
        # An error event inside a stream arrives on a 200; only its type is meaningful.
        kinds = {"overloaded_error": "overloaded", "rate_limit_error": "rate_limited"}
        return ProviderError(
            kinds.get(str(exc.type), "upstream_error"),
            exc.message,
            retryable=str(exc.type) != "invalid_request_error",
        )
    return ProviderError("connection", str(exc), retryable=True)


def build_provider(cfg: ProviderConfig) -> Provider:
    return Anthropic(cfg) if cfg.kind == "anthropic" else OpenAICompatible(cfg)
