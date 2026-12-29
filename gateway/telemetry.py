"""Prometheus metrics and OpenTelemetry tracing."""

from __future__ import annotations

import os

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Gauge, Histogram

_LATENCY = (0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120)

REQUESTS = Counter("gateway_requests_total", "Client requests", ["team", "model", "status"])
REQUEST_LATENCY = Histogram(
    "gateway_request_duration_seconds",
    "Time to complete a client request, including failover and streaming",
    ["model"],
    buckets=_LATENCY,
)
ATTEMPTS = Counter(
    "gateway_upstream_attempts_total", "Upstream attempts by outcome", ["provider", "model", "outcome"]
)
UPSTREAM_LATENCY = Histogram(
    "gateway_upstream_duration_seconds",
    "Duration of successful non-streaming upstream calls",
    ["provider", "model"],
    buckets=_LATENCY,
)
FIRST_CHUNK = Histogram(
    "gateway_upstream_first_chunk_seconds",
    "Time to the first streamed chunk",
    ["provider", "model"],
    buckets=_LATENCY,
)
FAILOVERS = Counter(
    "gateway_failovers_total", "Requests served by a fallback target", ["from_target", "to_target"]
)
CIRCUIT_OPEN = Gauge("gateway_circuit_open", "1 while a target is being skipped", ["provider", "model"])
REJECTIONS = Counter("gateway_rejections_total", "Requests refused by policy", ["team", "reason"])
TOKENS = Counter("gateway_tokens_total", "Tokens used", ["team", "provider", "model", "direction"])
COST = Counter("gateway_cost_usd_total", "Spend in USD", ["team", "provider", "model"])
BUDGET_SPENT = Gauge("gateway_budget_spent_usd", "Spend this month in USD", ["team"])
BUDGET_LIMIT = Gauge("gateway_budget_limit_usd", "Monthly budget in USD", ["team"])


def setup_tracing(app: FastAPI) -> None:
    """Export spans over OTLP when OTEL_EXPORTER_OTLP_ENDPOINT is set; otherwise do nothing."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    name = os.environ.get("OTEL_SERVICE_NAME") or "llm-gateway"
    provider = TracerProvider(resource=Resource.create({"service.name": name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz,metrics")
