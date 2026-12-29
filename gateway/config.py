"""Gateway configuration: a YAML file with ${VAR} / ${VAR:-default} expansion."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV_REF = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProviderConfig(Strict):
    kind: Literal["openai", "anthropic", "ollama"]
    base_url: str | None = None
    api_key: str = ""
    timeout_s: float = 120
    connect_timeout_s: float = 5

    @property
    def enabled(self) -> bool:
        # Ollama is local and keyless; hosted providers are unusable without a key.
        return self.kind == "ollama" or bool(self.api_key)


class Price(Strict):
    """USD per million tokens."""

    input: float = Field(0, ge=0)
    output: float = Field(0, ge=0)
    cached_input: float | None = Field(None, ge=0)


class Target(Strict):
    provider: str
    model: str
    price: Price = Price()
    # Extra fields merged into the upstream request, e.g. output_config for Claude.
    params: dict[str, Any] = {}

    @property
    def id(self) -> str:
        return f"{self.provider}/{self.model}"


class Route(Strict):
    """A public model name and the ordered upstreams that can serve it."""

    targets: list[Target] = Field(min_length=1)


class Team(Strict):
    api_key: str
    monthly_budget_usd: float = Field(gt=0)
    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)
    models: list[str] | None = None  # None means every route


class BreakerConfig(Strict):
    failure_threshold: int = Field(3, ge=1)
    cooldown_s: float = Field(30, gt=0)


class Config(Strict):
    redis_url: str = "redis://localhost:6379/0"
    default_max_tokens: int = Field(4096, ge=1)
    breaker: BreakerConfig = BreakerConfig()
    providers: dict[str, ProviderConfig]
    routes: dict[str, Route]
    teams: dict[str, Team]

    @model_validator(mode="after")
    def _check_references(self) -> Config:
        for name, route in self.routes.items():
            for target in route.targets:
                if target.provider not in self.providers:
                    raise ValueError(f"route {name!r}: unknown provider {target.provider!r}")
        for name, team in self.teams.items():
            if len(team.api_key) < 16:
                raise ValueError(f"team {name!r}: api_key must be at least 16 characters")
            for model in team.models or []:
                if model not in self.routes:
                    raise ValueError(f"team {name!r}: unknown route {model!r}")
        keys = [t.api_key for t in self.teams.values()]
        if len(set(keys)) != len(keys):
            raise ValueError("two teams share the same api_key")
        return self


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, str):
        # An empty variable counts as unset, matching the shell's ":-".
        return _ENV_REF.sub(lambda m: os.environ.get(m[1]) or m[2] or "", value)
    return value


def load_config(path: str | Path) -> Config:
    # Expand after parsing so an environment value can never inject YAML.
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config.model_validate(_expand(raw))
