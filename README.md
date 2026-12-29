# LLM Gateway

One proxy that every LLM call runs through. Teams talk to a single
OpenAI-compatible API; the gateway enforces their budgets and rate limits, and
switches provider when one fails.

```
client ──> auth ──> rate limit + budget hold ──> router ──> Anthropic
                         (Redis, atomic)           │  ├───> OpenAI
                                                   │  └───> Ollama
                                  circuit breakers ┘
           Prometheus metrics · OpenTelemetry traces · Grafana dashboard
```

| Part | Built with |
| --- | --- |
| Backend | Python, FastAPI |
| Rate limiting | Redis token buckets (Lua) |
| Observability | OpenTelemetry traces to Jaeger, Prometheus metrics |
| Dashboards | Grafana, provisioned automatically |
| Providers | OpenAI, Anthropic, Ollama |

## Try it without keys or Docker

```
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python scripts/demo.py
```

The demo runs the real gateway against fake providers and shows a failover, an
open circuit, recovery, a budget rejection and a rate limit.

If creating the environment fails on Windows, the folder path is probably too
long; move the project somewhere shorter.

## Run the full stack

1. Copy `.env.example` to `.env`. Set both team keys and `GRAFANA_PASSWORD`, plus
   whichever provider keys you have.
2. `docker compose up --build`
3. Send a request with a team key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<TEAM_RESEARCH_KEY>")
reply = client.chat.completions.create(
    model="smart", messages=[{"role": "user", "content": "Hello"}]
)
```

| | |
| --- | --- |
| Gateway | http://localhost:8000 |
| Grafana (user `admin`) | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Jaeger traces | http://localhost:16686 |

If port 8000 or 3000 is taken, set `GATEWAY_PORT` or `GRAFANA_PORT` in `.env`.

Ollama is expected on the host. To run it in Docker instead, set
`OLLAMA_BASE_URL=http://ollama:11434/v1` in `.env`, then:

```
docker compose --profile ollama up -d
docker compose exec ollama ollama pull llama3.2
```

## API

To try it in a browser, open `/docs`, choose **Authorize** and paste a team key.

| Endpoint | |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI format, streaming included |
| `GET /v1/models` | Routes this team may use |
| `GET /v1/usage` | This team's spend and remaining budget |
| `GET /healthz`, `/readyz`, `/metrics` | Operations, no authentication |

`model` is a route from `config/gateway.yaml` (`smart`, `fast`, `local`), not a
provider's model name. Response headers `x-gateway-provider`, `x-gateway-model`
and `x-gateway-fallbacks` say who answered.

| Status | Meaning |
| --- | --- |
| 402 | The remaining budget cannot cover the request |
| 429 | Rate limited; see `retry-after` |
| 502 | Every provider on the route failed |
| 503 | Redis is unreachable |

## How it behaves

**Failover.** Timeouts, connection errors, 429s, 5xx, and a provider's own auth,
billing or unknown-model errors move on to the next target. A 400, 413 or 422 is
returned to the caller, because the request itself is at fault. Streams fail over
only until the first chunk; after that the client gets an error event, never two
answers spliced together.

**Circuit breaker.** After 3 consecutive failures a target is skipped for 30
seconds, then probed with one request. `Retry-After` opens it at once. This state
is per gateway process.

**Budgets.** Each request reserves its worst-case cost before it is sent, and the
hold is replaced by the actual cost afterwards, so parallel requests cannot
overspend. The input side is an estimate, so a request can end slightly over.
Interrupted streams are billed by estimate, since providers report usage last.
Budgets reset at the start of each UTC month.
`GET /v1/usage` is exact; Grafana's "Spend in range" is a Prometheus estimate.

**Rate limits.** Each team has a request bucket and a token bucket, checked in one
atomic script. Unused tokens are returned when the request ends.

**Redis outage.** The gateway refuses requests, as it could not enforce anything.

## Limits worth knowing

- Claude targets handle text only. Requests with tools, images or
  `response_format` skip to the next target on the route.
- Claude's API does not accept `temperature` and similar settings, so they are
  dropped for Claude targets.
- A Claude refusal is returned with `finish_reason: "content_filter"`, not failed
  over. Anthropic's optional server-side refusal fallback is off, because it can
  switch to a model with a different price.
- Claude Opus 5.6 requires 30-day data retention. If your organization uses zero
  data retention, use `claude-opus-5-5`.
- Prices in `config/gateway.yaml` are maintained by hand.
- Put TLS in front, and keep `/metrics` private, before exposing this publicly.

## Tests

```
pytest
```

No keys, network, Redis server or Docker needed.
