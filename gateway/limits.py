"""Per-team rate limits and budgets, enforced atomically in Redis.

Everything lives in Lua scripts so concurrent gateway replicas cannot race
between "check" and "deduct". Money is stored as integer nano-dollars.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from redis.asyncio import Redis

from .config import Team

NANO = 1_000_000_000

# Two buckets (requests, tokens) checked together: a request rejected by one
# must not drain the other. Redis supplies the clock, so replicas agree on time.
# ARGV: rpm, tpm, token_cost. Returns {allowed, which, retry_after_ms}.
_TAKE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

local function level(key, cap)
  local d = redis.call('HMGET', key, 'level', 'ts')
  if not d[1] then return cap end
  local elapsed = math.max(0, now - tonumber(d[2]))
  return math.min(cap, tonumber(d[1]) + elapsed * cap / 60000)
end

local caps = {tonumber(ARGV[1]), tonumber(ARGV[2])}
local costs = {1, math.min(tonumber(ARGV[3]), caps[2])}
local names = {'requests', 'tokens'}
local levels = {}
for i = 1, 2 do
  levels[i] = level(KEYS[i], caps[i])
  if levels[i] < costs[i] then
    return {0, names[i], math.ceil((costs[i] - levels[i]) * 60000 / caps[i])}
  end
end
for i = 1, 2 do
  redis.call('HSET', KEYS[i], 'level', tostring(levels[i] - costs[i]), 'ts', string.format('%.0f', now))
  redis.call('PEXPIRE', KEYS[i], 3600000)
end
return {1, '', 0}
"""

# Return unused tokens, or charge an overrun (the level may go negative, which
# makes the team wait it off). ARGV: tpm, delta.
_REFUND = """
local level = redis.call('HGET', KEYS[1], 'level')
if level then
  redis.call('HSET', KEYS[1], 'level', tostring(math.min(tonumber(ARGV[1]), tonumber(level) + tonumber(ARGV[2]))))
end
return 1
"""

# Reservations carry an expiry so a crashed gateway cannot lock up a budget.
# KEYS: spent, reservations. ARGV: limit, amount, id, ttl_s, month_ttl_s.
_RESERVE = """
local now = tonumber(redis.call('TIME')[1])
local held = 0
local all = redis.call('HGETALL', KEYS[2])
for i = 1, #all, 2 do
  local amount, expiry = string.match(all[i + 1], '^(%d+):(%d+)$')
  if tonumber(expiry) <= now then
    redis.call('HDEL', KEYS[2], all[i])
  else
    held = held + tonumber(amount)
  end
end
local spent = tonumber(redis.call('GET', KEYS[1]) or '0')
if spent >= tonumber(ARGV[1]) or spent + held + tonumber(ARGV[2]) > tonumber(ARGV[1]) then
  return {0, string.format('%.0f', spent), string.format('%.0f', held)}
end
redis.call('HSET', KEYS[2], ARGV[3], ARGV[2] .. ':' .. string.format('%.0f', now + tonumber(ARGV[4])))
redis.call('EXPIRE', KEYS[2], ARGV[5])
return {1, string.format('%.0f', spent), string.format('%.0f', held)}
"""

# ARGV: id, actual, month_ttl_s. Returns the new total.
_SETTLE = """
redis.call('HDEL', KEYS[2], ARGV[1])
local total = redis.call('INCRBY', KEYS[1], ARGV[2])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return string.format('%.0f', total)
"""

_RESERVATION_TTL_S = 3600
_MONTH_TTL_S = 62 * 86400


class RateLimited(Exception):
    def __init__(self, which: str, retry_after_s: float):
        super().__init__(f"{which} per minute limit reached")
        self.which = which
        self.retry_after_s = retry_after_s


class BudgetExceeded(Exception):
    def __init__(self, spent_usd: float, limit_usd: float):
        super().__init__(
            f"monthly budget of ${limit_usd:.2f} cannot cover this request "
            f"(${spent_usd:.4f} spent)"
        )


@dataclass(frozen=True)
class Admission:
    """What was held for one request; pass it back to settle()."""

    team: str
    month: str
    id: str
    tokens: int
    tokens_per_minute: int


def _month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


class Limiter:
    def __init__(self, redis: Redis):
        self.redis = redis
        self._take = redis.register_script(_TAKE)
        self._refund = redis.register_script(_REFUND)
        self._reserve = redis.register_script(_RESERVE)
        self._settle = redis.register_script(_SETTLE)

    # {team} is a Redis Cluster hash tag: a team's keys share a slot, which
    # multi-key scripts require.
    @staticmethod
    def _bucket_keys(team: str) -> list[str]:
        return [f"gw:{{{team}}}:rpm", f"gw:{{{team}}}:tpm"]

    @staticmethod
    def _budget_keys(team: str, month: str) -> list[str]:
        return [f"gw:{{{team}}}:spent:{month}", f"gw:{{{team}}}:held:{month}"]

    async def admit(self, name: str, team: Team, tokens: int, cost_usd: float) -> Admission:
        """Hold the worst-case tokens and cost, or raise."""
        rate_keys = self._bucket_keys(name)
        allowed, which, wait_ms = await self._take(
            keys=rate_keys,
            args=[team.requests_per_minute, team.tokens_per_minute, tokens],
        )
        if not allowed:
            raise RateLimited(_text(which), wait_ms / 1000)

        held = Admission(
            team=name,
            month=_month(),
            id=uuid.uuid4().hex,
            tokens=min(tokens, team.tokens_per_minute),
            tokens_per_minute=team.tokens_per_minute,
        )
        ok, spent, _ = await self._reserve(
            keys=self._budget_keys(name, held.month),
            args=[
                round(team.monthly_budget_usd * NANO),
                round(cost_usd * NANO),
                held.id,
                _RESERVATION_TTL_S,
                _MONTH_TTL_S,
            ],
        )
        if not ok:
            await self._refund(keys=rate_keys[1:], args=[team.tokens_per_minute, held.tokens])
            raise BudgetExceeded(int(spent) / NANO, team.monthly_budget_usd)
        return held

    async def settle(self, held: Admission, tokens: int, cost_usd: float) -> float:
        """Replace the hold with actual usage. Returns the month's spend in USD."""
        total = await self._settle(
            keys=self._budget_keys(held.team, held.month),
            args=[held.id, round(cost_usd * NANO), _MONTH_TTL_S],
        )
        await self._refund(
            keys=self._bucket_keys(held.team)[1:],
            args=[held.tokens_per_minute, held.tokens - tokens],
        )
        return int(total) / NANO

    async def spent(self, team: str) -> float:
        value = await self.redis.get(self._budget_keys(team, _month())[0])
        return int(value or 0) / NANO


def _text(value: bytes | str) -> str:
    return value.decode() if isinstance(value, bytes) else value
