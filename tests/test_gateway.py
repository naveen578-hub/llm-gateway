"""The whole app with scripted providers and an in-memory Redis."""

import asyncio
import json

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from redis.exceptions import ConnectionError as RedisDown

from gateway import telemetry as tm
from gateway.app import ChatRequest, Gateway, create_app
from gateway.config import BreakerConfig, Config, load_config
from gateway.providers import ProviderError, Unsupported, Usage
from gateway.router import CircuitBreaker

KEY = "team-a-key-0123456789"


class Fake:
    """Replies with text, or raises whatever is in `fail`."""

    def __init__(self, name, fail=None, die_after=None):
        self.name, self.fail, self.die_after = name, fail, die_after
        self.calls = 0
        self.closed = False

    async def complete(self, target, body):
        self.calls += 1
        if self.fail:
            raise self.fail
        usage = Usage(100, 200)
        message = {"role": "assistant", "content": self.name}
        return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}, usage

    async def stream(self, target, body, usage):
        self.calls += 1
        try:
            if self.fail:
                raise self.fail
            for i in range(3):
                if i == self.die_after:
                    raise ProviderError("connection", "reset", retryable=True)
                yield {"id": "1", "choices": [{"index": 0, "delta": {"content": self.name}}]}
            usage.input_tokens, usage.output_tokens = 100, 200
        finally:
            self.closed = True

    async def close(self): ...


def down(reason="upstream_error", **kw):
    return ProviderError(reason, "boom", retryable=True, **kw)


def config(**team):
    target = {"model": "m", "price": {"input": 10, "output": 10}}
    return Config.model_validate({
        "default_max_tokens": 1000,
        "breaker": {"failure_threshold": 2, "cooldown_s": 60},
        "providers": {"one": {"kind": "ollama"}, "two": {"kind": "ollama"}},
        "routes": {
            "smart": {"targets": [{"provider": "one", **target}, {"provider": "two", **target}]},
            "secret": {"targets": [{"provider": "two", **target}]},
        },
        "teams": {"a": {"api_key": KEY, "monthly_budget_usd": 1, "requests_per_minute": 100,
                        "tokens_per_minute": 100_000, "models": ["smart"], **team}},
    })


def client(one, two, redis=None, **team):
    app = create_app(config(**team), redis or FakeAsyncRedis(), {"one": one, "two": two})
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://gw",
        headers={"Authorization": f"Bearer {KEY}"},
    )


def ask(c, **extra):
    body = {"model": "smart", "messages": [{"role": "user", "content": "hi"}]}
    return c.post("/v1/chat/completions", json=body | extra)


async def spent(c):
    return (await c.get("/v1/usage")).json()["month_spent_usd"]


async def test_primary_serves_and_is_billed():
    async with client(Fake("one"), Fake("two")) as c:
        r = await ask(c)
        assert r.status_code == 200
        assert r.headers["x-gateway-provider"] == "one"
        assert r.headers["x-gateway-fallbacks"] == "0"
        assert await spent(c) == pytest.approx(300 * 10 / 1e6)


async def test_failover_then_circuit_opens():
    one = Fake("one", fail=down())
    async with client(one, Fake("two")) as c:
        for _ in range(4):
            r = await ask(c)
            assert r.status_code == 200 and r.headers["x-gateway-provider"] == "two"
    assert one.calls == 2  # the threshold; later requests skip it


async def test_retry_after_opens_circuit_immediately():
    one = Fake("one", fail=down("rate_limited", retry_after_s=20))
    async with client(one, Fake("two")) as c:
        await ask(c)
        await ask(c)
    assert one.calls == 1


async def test_bad_request_does_not_fail_over():
    two = Fake("two")
    bad = ProviderError("invalid_request", "bad", retryable=False, status=400)
    async with client(Fake("one", fail=bad), two) as c:
        r = await ask(c)
        assert r.status_code == 400 and two.calls == 0
        assert await spent(c) == 0


async def test_unsupported_moves_on_without_tripping_the_breaker():
    one = Fake("one", fail=Unsupported("tools"))
    async with client(one, Fake("two")) as c:
        for _ in range(3):
            assert (await ask(c)).status_code == 200
    assert one.calls == 3
    async with client(Fake("one", fail=Unsupported("x")), Fake("two", fail=Unsupported("x"))) as c:
        assert (await ask(c)).status_code == 400


async def test_all_down_releases_the_budget_hold():
    redis = FakeAsyncRedis()
    async with client(Fake("one", fail=down()), Fake("two", fail=down()), redis) as c:
        r = await ask(c)
        assert r.status_code == 502 and r.json()["error"]["code"] == "all_providers_failed"
        assert await spent(c) == 0
    assert not [k for k in await redis.keys() if b":held:" in k]


async def test_stream_fails_over_before_first_chunk():
    async with client(Fake("one", fail=down()), Fake("two")) as c:
        r = await ask(c, stream=True, stream_options={"include_usage": True})
        assert r.headers["x-gateway-provider"] == "two"
        events = [line[6:] for line in r.text.splitlines() if line]
        assert events[-1] == "[DONE]"
        assert json.loads(events[-2])["usage"]["total_tokens"] == 300
        assert await spent(c) == pytest.approx(0.003)


async def test_midstream_failure_reports_error_and_never_splices():
    two = Fake("two")
    async with client(Fake("one", die_after=2), two) as c:
        r = await ask(c, stream=True)
        assert '"error"' in r.text and "[DONE]" not in r.text
        assert two.calls == 0
        assert await spent(c) > 0  # partial output is billed by estimate


async def test_client_disconnect_still_bills_and_closes_upstream():
    one, redis = Fake("one"), FakeAsyncRedis()
    cfg = config()
    gw = Gateway(cfg, redis, {"one": one, "two": Fake("two")})
    req = ChatRequest(model="smart", messages=[{"role": "user", "content": "hi"}], stream=True)
    response = await gw.chat(req, "a", cfg.teams["a"])
    await anext(response.body_iterator)
    await response.body_iterator.aclose()  # what the server does on disconnect
    assert one.closed
    assert await gw.limiter.spent("a") > 0
    assert not [k for k in await redis.keys() if b":held:" in k]


async def test_policy_errors():
    async with client(Fake("one"), Fake("two"), requests_per_minute=1) as c:
        assert (await ask(c)).status_code == 200
        r = await ask(c)
        assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    one = Fake("one")
    async with client(one, Fake("two"), monthly_budget_usd=0.001) as c:
        assert (await ask(c)).status_code == 402
        assert (await ask(c, max_tokens=10)).status_code == 200  # a smaller request fits
    assert one.calls == 1


async def test_parallel_requests_cannot_overspend():
    # Each holds just over $0.01 for 1000 output tokens; the budget fits four.
    async with client(Fake("one"), Fake("two"), monthly_budget_usd=0.045) as c:
        codes = [r.status_code for r in await asyncio.gather(*(ask(c) for _ in range(30)))]
        assert set(codes) <= {200, 402} and 200 in codes
        assert await spent(c) <= 0.045


async def test_auth_and_model_access():
    async with client(Fake("one"), Fake("two")) as c:
        for value in ("Bearer nope", "Bearer ", f"Basic {KEY}", KEY, ""):
            r = await c.get("/v1/usage", headers={"Authorization": value})
            assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
        api = (await c.get("/openapi.json")).json()
        assert all("security" in op for path in api["paths"].values() for op in path.values())
        assert (await ask(c, model="secret")).status_code == 404
        assert [m["id"] for m in (await c.get("/v1/models")).json()["data"]] == ["smart"]
        r = await ask(c, messages=[])
        assert r.status_code == 400 and "messages" in r.json()["error"]["message"]


async def test_redis_outage_fails_closed():
    class Broken(FakeAsyncRedis):
        async def execute_command(self, *a, **k):
            raise RedisDown("gone")

    one = Fake("one")
    async with client(one, Fake("two"), Broken()) as c:
        assert (await ask(c)).status_code == 503
        assert (await c.get("/readyz")).status_code == 503
        assert (await c.get("/healthz")).status_code == 200
        assert (await c.get("/metrics")).status_code == 200
    assert one.calls == 0


async def test_counters_exist_before_any_traffic():
    names = ("COST", "FAILOVERS", "REJECTIONS", "TOKENS")
    for name in names:
        getattr(tm, name).clear()
    async with client(Fake("one"), Fake("two")) as c:
        text = (await c.get("/metrics")).text
    assert 'gateway_cost_usd_total{model="m",provider="one",team="a"} 0.0' in text
    assert 'gateway_failovers_total{from_target="one/m",to_target="two/m"} 0.0' in text


async def test_budget_gauge_survives_a_gateway_restart():
    redis = FakeAsyncRedis()
    async with client(Fake("one"), Fake("two"), redis) as c:
        await ask(c)
    tm.BUDGET_SPENT.clear()
    async with client(Fake("one"), Fake("two"), redis) as c:
        assert 'gateway_budget_spent_usd{team="a"} 0.003' in (await c.get("/metrics")).text


async def test_unconfigured_provider_is_not_a_failover():
    app = create_app(config(), FakeAsyncRedis(), {"two": Fake("two")})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://gw",
        headers={"Authorization": f"Bearer {KEY}"},
    ) as c:
        r = await ask(c)
    assert r.headers["x-gateway-provider"] == "two" and r.headers["x-gateway-fallbacks"] == "0"


def test_breaker_half_open_allows_one_probe():
    now = [0.0]
    b = CircuitBreaker(BreakerConfig(failure_threshold=1, cooldown_s=10), lambda: now[0])
    b.failure()
    assert not b.allow()
    now[0] = 10
    assert b.allow() and not b.allow()
    b.failure()
    assert not b.allow()
    now[0] = 20
    assert b.allow()
    b.success()
    assert b.allow() and b.allow()


def test_shipped_config_loads(monkeypatch):
    monkeypatch.setenv("TEAM_RESEARCH_KEY", "r" * 20)
    monkeypatch.setenv("TEAM_SUPPORT_KEY", "s" * 20)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    cfg = load_config("config/gateway.yaml")
    assert not cfg.providers["anthropic"].enabled and cfg.providers["openai"].enabled
    monkeypatch.setenv("TEAM_SUPPORT_KEY", "")
    with pytest.raises(ValueError, match="support"):
        load_config("config/gateway.yaml")
