"""The HTTP surface: an OpenAI-compatible API in front of every provider."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError

from . import telemetry as tm
from .config import Config, Route, Team, load_config
from .limits import Admission, BudgetExceeded, Limiter, RateLimited
from .providers import Provider, ProviderError, Usage, build_provider
from .router import AllTargetsFailed, Result, Router

log = logging.getLogger("gateway")


class ChatRequest(BaseModel):
    """Only what the gateway itself needs; other OpenAI fields pass through."""

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "model": "local",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 100,
            }
        },
    )

    model: str
    messages: list[dict] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    n: int | None = Field(None, ge=1, le=16)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers


def _error_body(code: str, message: str) -> dict:
    return {"error": {"message": message, "type": code, "code": code}}


class Gateway:
    def __init__(self, cfg: Config, redis: Redis, providers: dict[str, Provider]):
        self.cfg = cfg
        self.redis = redis
        self.providers = providers
        self.limiter = Limiter(redis)
        self.router = Router(providers, cfg.breaker)
        self._settling: set[asyncio.Task] = set()

    def authenticate(self, key: str) -> tuple[str, Team]:
        if key:
            for name, team in self.cfg.teams.items():
                if secrets.compare_digest(key.encode(), team.api_key.encode()):
                    return name, team
        raise ApiError(401, "invalid_api_key", "missing or unknown gateway API key")

    async def chat(self, req: ChatRequest, name: str, team: Team) -> Response:
        route = self.cfg.routes.get(req.model)
        if route is None or (team.models is not None and req.model not in team.models):
            raise ApiError(404, "model_not_found", f"model {req.model!r} is not available to this team")

        body = req.model_dump(exclude_none=True, exclude={"stream", "stream_options"})
        body.pop("stream_options", None)
        # Always cap output: an uncapped request has no worst-case cost to reserve.
        body["max_tokens"] = req.max_completion_tokens or req.max_tokens or self.cfg.default_max_tokens
        body.pop("max_completion_tokens", None)
        estimate = Usage(_estimate_input(body), body["max_tokens"] * (req.n or 1))

        held = await self._admit(name, team, route, estimate)
        try:
            result = await self.router.run(route, body, req.stream)
        except BaseException as exc:
            await self._finish(held, None)
            if isinstance(exc, ProviderError):
                raise ApiError(exc.status or 400, exc.reason, str(exc)) from exc
            if isinstance(exc, AllTargetsFailed):
                if exc.unsupported:
                    raise ApiError(400, "unsupported_request", f"no provider can serve this: {exc}") from exc
                raise ApiError(502, "all_providers_failed", f"every provider failed: {exc}") from exc
            raise

        headers = {
            "x-gateway-provider": result.target.provider,
            "x-gateway-model": result.target.model,
            "x-gateway-fallbacks": str(len(result.attempts)),
        }
        if req.stream:
            options = (req.model_extra or {}).get("stream_options") or {}
            include_usage = isinstance(options, dict) and bool(options.get("include_usage"))
            return StreamingResponse(
                self._relay(result, held, estimate, include_usage, req.model),
                media_type="text/event-stream",
                headers=headers | {"cache-control": "no-cache"},
            )
        # An upstream that omits usage still consumed something: bill the estimate.
        usage = result.usage if result.usage.total else estimate
        await self._finish(held, result, usage)
        headers["x-gateway-cost-usd"] = f"{usage.cost(result.target.price):.8f}"
        return JSONResponse(result.body, headers=headers)

    async def _admit(self, name: str, team: Team, route: Route, estimate: Usage) -> Admission:
        worst_cost = max(
            (estimate.cost(t.price) for t in route.targets if t.provider in self.providers),
            default=0,
        )
        try:
            return await self.limiter.admit(name, team, estimate.total, worst_cost)
        except RateLimited as exc:
            tm.REJECTIONS.labels(name, f"rate_{exc.which}").inc()
            wait = str(max(1, math.ceil(exc.retry_after_s)))
            raise ApiError(429, "rate_limit_exceeded", str(exc), {"retry-after": wait}) from exc
        except BudgetExceeded as exc:
            # 402, not 429: client SDKs retry 429s, and retrying cannot help here.
            tm.REJECTIONS.labels(name, "budget").inc()
            raise ApiError(402, "budget_exceeded", str(exc)) from exc

    async def _relay(
        self, result: Result, held: Admission, estimate: Usage, include_usage: bool, model: str
    ) -> AsyncIterator[str]:
        started = time.perf_counter()
        usage, sent, complete = result.usage, 0, False
        last: dict = {}
        try:
            async for chunk in result.chunks:
                last = chunk
                sent += sum(len(json.dumps(c.get("delta") or {})) for c in chunk["choices"])
                yield _sse(chunk)
            complete = True
            self.router.succeeded(result.target)
            if include_usage:
                tail = {k: v for k, v in last.items() if k != "choices"}
                yield _sse(tail | {"choices": [], "usage": usage.as_openai()})
            yield "data: [DONE]\n\n"
        except ProviderError as exc:
            # Output already reached the client, so switching provider would
            # splice two answers together. Report the failure instead.
            self.router.failed_midstream(result.target, exc.reason)
            log.warning("%s failed mid-stream: %s", result.target.id, exc)
            yield _sse(_error_body(exc.reason, "the provider failed mid-response; please retry"))
        finally:
            await result.chunks.aclose()
            if not complete or not usage.total:
                # Providers report usage last, so an interrupted stream must be estimated.
                usage.input_tokens = usage.input_tokens or estimate.input_tokens
                usage.output_tokens = max(usage.output_tokens, sent // 4)
            tm.REQUEST_LATENCY.labels(model).observe(time.perf_counter() - started)
            await self._finish(held, result, usage)

    async def _finish(self, held: Admission, result: Result | None, usage: Usage | None = None) -> None:
        """Settle in a separate task, so a client disconnect cannot cancel the billing."""
        task = asyncio.create_task(self._settle(held, result, usage or Usage()))
        self._settling.add(task)
        task.add_done_callback(self._settling.discard)
        await asyncio.shield(task)

    async def _settle(self, held: Admission, result: Result | None, usage: Usage) -> None:
        cost = 0.0
        if result:
            target = result.target
            cost = usage.cost(target.price)
            labels = (held.team, target.provider, target.model)
            tm.TOKENS.labels(*labels, "input").inc(usage.input_tokens)
            tm.TOKENS.labels(*labels, "output").inc(usage.output_tokens)
            tm.COST.labels(*labels).inc(cost)
        try:
            await self.limiter.settle(held, usage.total, cost)
        except RedisError:
            # The answer is already paid for; losing it as well would help nobody.
            log.exception("could not record $%.6f for team %s", cost, held.team)

    def init_metrics(self) -> None:
        """Publish counters at zero: Prometheus' increase() misses a series' first value."""
        for name, team in self.cfg.teams.items():
            tm.BUDGET_LIMIT.labels(name).set(team.monthly_budget_usd)
            for reason in ("rate_requests", "rate_tokens", "budget"):
                tm.REJECTIONS.labels(name, reason)
        for route_name, route in self.cfg.routes.items():
            targets = [t for t in route.targets if t.provider in self.providers]
            for i, target in enumerate(targets):
                for earlier in targets[:i]:
                    tm.FAILOVERS.labels(earlier.id, target.id)
                for name, team in self.cfg.teams.items():
                    if team.models is None or route_name in team.models:
                        labels = (name, target.provider, target.model)
                        tm.COST.labels(*labels)
                        tm.TOKENS.labels(*labels, "input")
                        tm.TOKENS.labels(*labels, "output")

    async def refresh_metrics(self) -> None:
        self.router.refresh_gauges()
        try:
            for name in self.cfg.teams:
                tm.BUDGET_SPENT.labels(name).set(await self.limiter.spent(name))
        except RedisError:
            log.warning("redis unavailable: budget metrics are stale")

    async def close(self) -> None:
        if self._settling:
            await asyncio.wait(self._settling, timeout=5)
        for provider in self.providers.values():
            await provider.close()
        await self.redis.aclose()


def _estimate_input(body: dict) -> int:
    # About 4 bytes per token in English; dividing by 3 errs on the high side.
    text = json.dumps([body["messages"], body.get("tools")], ensure_ascii=False)
    return len(text.encode()) // 3 + 1


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    cfg: Config, redis: Redis | None = None, providers: dict[str, Provider] | None = None
) -> FastAPI:
    if providers is None:
        providers = {n: build_provider(p) for n, p in cfg.providers.items() if p.enabled}
    for name in cfg.providers.keys() - providers.keys():
        log.warning("provider %s has no API key and will be skipped", name)
    redis = redis or Redis.from_url(cfg.redis_url, socket_timeout=5, socket_connect_timeout=5)
    gateway = Gateway(cfg, redis, providers)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await gateway.close()

    app = FastAPI(title="LLM Gateway", lifespan=lifespan)
    tm.setup_tracing(app)
    gateway.init_metrics()

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, exc: ApiError):
        return JSONResponse(_error_body(exc.code, exc.message), exc.status, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, exc: RequestValidationError):
        details = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors())
        return JSONResponse(_error_body("invalid_request", details), 400)

    @app.exception_handler(RedisError)
    async def on_redis_error(_: Request, exc: RedisError):
        # Fail closed: without Redis no limit or budget can be enforced.
        log.error("redis unavailable: %s", exc)
        return JSONResponse(_error_body("limiter_unavailable", "rate limiter is unavailable"), 503)

    # Declaring the scheme gives /docs its Authorize button. auto_error is off so
    # a missing key gets the same error format as a wrong one.
    bearer = HTTPBearer(auto_error=False, description="A team key, without the word Bearer")

    def current_team(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> tuple[str, Team]:
        return gateway.authenticate(credentials.credentials if credentials else "")

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, auth: tuple[str, Team] = Depends(current_team)):
        name, team = auth
        model = req.model if req.model in cfg.routes else "unknown"  # bounds label cardinality
        started, status = time.perf_counter(), 500
        try:
            response = await gateway.chat(req, name, team)
            status = response.status_code
            return response
        except ApiError as exc:
            status = exc.status
            raise
        except RedisError:
            status = 503
            raise
        finally:
            tm.REQUESTS.labels(name, model, str(status)).inc()
            if status == 200 and not req.stream:  # streams are timed when they end
                tm.REQUEST_LATENCY.labels(model).observe(time.perf_counter() - started)

    @app.get("/v1/models")
    async def models(auth: tuple[str, Team] = Depends(current_team)):
        allowed = auth[1].models or list(cfg.routes)
        return {
            "object": "list",
            "data": [{"id": m, "object": "model", "created": 0, "owned_by": "gateway"} for m in allowed],
        }

    @app.get("/v1/usage")
    async def usage(auth: tuple[str, Team] = Depends(current_team)):
        name, team = auth
        spent = await gateway.limiter.spent(name)
        return {
            "team": name,
            "month_spent_usd": spent,
            "month_budget_usd": team.monthly_budget_usd,
            "month_remaining_usd": max(0.0, team.monthly_budget_usd - spent),
        }

    @app.get("/healthz", include_in_schema=False)
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz():
        await redis.ping()
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        await gateway.refresh_metrics()
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def from_env() -> FastAPI:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    return create_app(load_config(os.environ.get("GATEWAY_CONFIG", "config/gateway.yaml")))
