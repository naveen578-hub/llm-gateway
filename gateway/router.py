"""Failover: walk a route's targets in order, skipping ones known to be down."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from opentelemetry import trace

from . import telemetry as tm
from .config import BreakerConfig, Route, Target
from .providers import Provider, ProviderError, Unsupported, Usage

log = logging.getLogger("gateway.router")
tracer = trace.get_tracer("gateway")


class CircuitBreaker:
    """Stops sending traffic to a failing target, then probes it with one request.

    State is per process: each replica learns about an outage on its own.
    """

    def __init__(self, cfg: BreakerConfig, clock: Callable[[], float] = time.monotonic):
        self._cfg = cfg
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0
        self._probe_until = 0.0

    def allow(self) -> bool:
        now = self._clock()
        if now < self._open_until:
            return False
        if self._open_until:  # cooldown over: let a single probe through
            if now < self._probe_until:
                return False
            # The probe slot expires, so an abandoned probe can't block forever.
            self._probe_until = now + self._cfg.cooldown_s
        return True

    def success(self) -> None:
        self._failures = 0
        self._open_until = self._probe_until = 0.0

    def failure(self, retry_after_s: float | None = None) -> None:
        self._failures += 1
        # A failed probe reopens at once, and so does an explicit Retry-After.
        if self._open_until or retry_after_s or self._failures >= self._cfg.failure_threshold:
            wait = max(self._cfg.cooldown_s if not retry_after_s else 0, min(retry_after_s or 0, 300))
            self._open_until = self._clock() + wait
            self._probe_until = 0.0

    @property
    def is_open(self) -> bool:
        return self._clock() < self._open_until


class AllTargetsFailed(Exception):
    def __init__(self, attempts: list[tuple[str, str]]):
        super().__init__("; ".join(f"{t}: {r}" for t, r in attempts))
        self.attempts = attempts
        self.unsupported = all(reason == "unsupported" for _, reason in attempts)


@dataclass
class Result:
    target: Target
    usage: Usage
    attempts: list[tuple[str, str]] = field(default_factory=list)  # targets passed over
    body: dict | None = None
    chunks: AsyncIterator[dict] | None = None


class Router:
    def __init__(
        self,
        providers: dict[str, Provider],
        breaker: BreakerConfig,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.providers = providers
        self._new_breaker = lambda: CircuitBreaker(breaker, clock)
        self._breakers: dict[str, CircuitBreaker] = {}

    def _breaker(self, target: Target) -> CircuitBreaker:
        return self._breakers.setdefault(target.id, self._new_breaker())

    async def run(self, route: Route, body: dict, stream: bool) -> Result:
        """Return the first success. For streams, success means a first chunk arrived."""
        passed_over: list[tuple[str, str]] = []
        for target in route.targets:
            provider = self.providers.get(target.provider)
            if provider is None:
                passed_over.append((target.id, "not_configured"))
                continue
            breaker = self._breaker(target)
            if not breaker.allow():
                passed_over.append((target.id, "circuit_open"))
                tm.ATTEMPTS.labels(target.provider, target.model, "circuit_open").inc()
                continue
            try:
                result = await self._attempt(provider, target, body, stream)
            except Unsupported as exc:
                log.info("skipping %s: %s", target.id, exc)
                self._record(target, "unsupported")
                passed_over.append((target.id, "unsupported"))
                continue
            except ProviderError as exc:
                self._record(target, exc.reason)
                if not exc.retryable:
                    breaker.success()  # it answered; the request itself was bad
                    raise
                breaker.failure(exc.retry_after_s)
                log.warning("%s failed (%s): %s", target.id, exc.reason, exc)
                passed_over.append((target.id, exc.reason))
                continue
            if not stream:
                self.succeeded(target)
            # A provider without a key was never in the running, so it isn't a failover.
            result.attempts = [a for a in passed_over if a[1] != "not_configured"]
            if result.attempts:
                tm.FAILOVERS.labels(result.attempts[0][0], target.id).inc()
            return result
        raise AllTargetsFailed(passed_over)

    async def _attempt(self, provider: Provider, target: Target, body: dict, stream: bool) -> Result:
        with tracer.start_as_current_span(
            f"chat {target.model}",
            kind=trace.SpanKind.CLIENT,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": target.provider,
                "gen_ai.request.model": target.model,
            },
        ) as span:
            started = time.perf_counter()
            if stream:
                usage = Usage()
                chunks = provider.stream(target, body, usage)
                # Pull one chunk now: failing over is only possible before the
                # caller has seen any output.
                try:
                    first = await anext(chunks)
                except StopAsyncIteration:
                    raise ProviderError("empty", "upstream sent no output", retryable=True) from None
                tm.FIRST_CHUNK.labels(target.provider, target.model).observe(
                    time.perf_counter() - started
                )
                return Result(target, usage, chunks=_prepend(first, chunks))
            data, usage = await provider.complete(target, body)
            tm.UPSTREAM_LATENCY.labels(target.provider, target.model).observe(
                time.perf_counter() - started
            )
            span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
            return Result(target, usage, body=data)

    # A stream's outcome is known only once it ends, so its consumer reports it.
    def succeeded(self, target: Target) -> None:
        self._breaker(target).success()
        self._record(target, "success")

    def failed_midstream(self, target: Target, reason: str) -> None:
        self._breaker(target).failure()
        self._record(target, reason)

    @staticmethod
    def _record(target: Target, outcome: str) -> None:
        tm.ATTEMPTS.labels(target.provider, target.model, outcome).inc()

    def refresh_gauges(self) -> None:
        """Cooldowns lapse with time, so this runs on every metrics scrape."""
        for target_id, breaker in self._breakers.items():
            provider, model = target_id.split("/", 1)
            tm.CIRCUIT_OPEN.labels(provider, model).set(breaker.is_open)


async def _prepend(first: dict, rest: AsyncIterator[dict]) -> AsyncIterator[dict]:
    try:
        yield first
        async for item in rest:
            yield item
    finally:
        await rest.aclose()  # release the upstream connection if we stop early
