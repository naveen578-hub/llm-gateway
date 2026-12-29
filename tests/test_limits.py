import asyncio

import pytest
from fakeredis import FakeAsyncRedis

from gateway.config import Team
from gateway.limits import BudgetExceeded, Limiter, RateLimited


def team(**kw):
    base = dict(api_key="k" * 16, monthly_budget_usd=1, requests_per_minute=1000, tokens_per_minute=10**6)
    return Team(**base | kw)


@pytest.fixture
def limiter():
    return Limiter(FakeAsyncRedis())


async def test_request_limit_and_retry_after(limiter):
    t = team(requests_per_minute=2)
    await limiter.admit("a", t, 1, 0)
    await limiter.admit("a", t, 1, 0)
    with pytest.raises(RateLimited) as exc:
        await limiter.admit("a", t, 1, 0)
    assert exc.value.which == "requests"
    assert 25 < exc.value.retry_after_s <= 30  # 2 per minute refills one per 30s


async def test_bucket_refills_with_time(limiter):
    t = team(requests_per_minute=600)  # one per 100 ms
    await limiter.admit("a", t, 1, 0)
    await limiter.redis.hset("gw:{a}:rpm", "level", "0")
    with pytest.raises(RateLimited):
        await limiter.admit("a", t, 1, 0)
    await asyncio.sleep(0.2)
    await limiter.admit("a", t, 1, 0)


async def test_token_limit_refunds_unused_tokens(limiter):
    t = team(tokens_per_minute=1000)
    held = await limiter.admit("a", t, 900, 0)
    with pytest.raises(RateLimited) as exc:
        await limiter.admit("a", t, 900, 0)
    assert exc.value.which == "tokens"
    await limiter.settle(held, 50, 0)
    await limiter.admit("a", t, 900, 0)


async def test_token_overrun_is_charged(limiter):
    t = team(tokens_per_minute=1000)
    held = await limiter.admit("a", t, 100, 0)
    await limiter.settle(held, 1500, 0)
    with pytest.raises(RateLimited):
        await limiter.admit("a", t, 1, 0)


async def test_request_bigger_than_bucket_is_still_possible(limiter):
    await limiter.admit("a", team(tokens_per_minute=100), 5000, 0)


async def test_teams_are_isolated(limiter):
    t = team(requests_per_minute=1)
    await limiter.admit("a", t, 1, 0)
    await limiter.admit("b", t, 1, 0)


async def test_concurrent_requests_cannot_overspend(limiter):
    results = await asyncio.gather(
        *(limiter.admit("a", team(), 1, 0.3) for _ in range(20)), return_exceptions=True
    )
    assert sum(not isinstance(r, Exception) for r in results) == 3
    assert sum(isinstance(r, BudgetExceeded) for r in results) == 17


async def test_settle_replaces_hold_with_actual_cost(limiter):
    held = await limiter.admit("a", team(), 1, 0.9)
    assert await limiter.settle(held, 1, 0.1) == pytest.approx(0.1)
    await limiter.admit("a", team(), 1, 0.9)
    assert await limiter.spent("a") == pytest.approx(0.1)


async def test_budget_rejection_returns_tokens(limiter):
    t = team(tokens_per_minute=1000)
    with pytest.raises(BudgetExceeded):
        await limiter.admit("a", t, 1000, 2)
    await limiter.admit("a", t, 990, 0)


async def test_abandoned_reservation_expires(limiter):
    held = await limiter.admit("a", team(), 1, 0.9)
    key = f"gw:{{a}}:held:{held.month}"
    await limiter.redis.hset(key, held.id, "900000000:1")  # expiry far in the past
    await limiter.admit("a", team(), 1, 0.9)
    assert await limiter.redis.hlen(key) == 1


async def test_exhausted_budget_blocks_free_requests_too(limiter):
    held = await limiter.admit("a", team(), 1, 1)
    await limiter.settle(held, 1, 1)
    with pytest.raises(BudgetExceeded):
        await limiter.admit("a", team(), 1, 0)
