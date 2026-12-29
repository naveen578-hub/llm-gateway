"""Regenerate the Grafana dashboard: python scripts/build_dashboard.py"""

import json
from pathlib import Path

OUT = Path(__file__).parent.parent / "monitoring/grafana/dashboards/gateway.json"
RATE = "[$__rate_interval]"


def steps(orange=None, red=None):
    """Colour thresholds. Grafana's default turns any value over 80 red."""
    found = [("green", None), ("orange", orange), ("red", red)]
    return {
        "mode": "absolute",
        "steps": [{"color": c, "value": v} for c, v in found if c == "green" or v is not None],
    }


def panel(title, kind, unit, x, y, w, h, *queries, **custom):
    return {
        "title": title,
        "type": kind,
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": {"unit": unit, "min": 0, "thresholds": steps(), **custom}, "overrides": []},
        "targets": [
            {"refId": chr(65 + i), "expr": expr, "legendFormat": legend}
            for i, (expr, legend) in enumerate(queries)
        ],
    }


def quantile(q, metric, by):
    return f"histogram_quantile({q}, sum by (le, {by}) (rate({metric}_bucket{RATE})))"


panels = [
    panel("Requests / s", "stat", "reqps", 0, 0, 6, 4,
          (f"sum(rate(gateway_requests_total{RATE}))", "")),
    panel("Server error rate", "stat", "percentunit", 6, 0, 6, 4,
          (f'(sum(rate(gateway_requests_total{{status=~"5.."}}{RATE})) or vector(0))'
           f" / sum(rate(gateway_requests_total{RATE}))", ""), thresholds=steps(0.01, 0.05)),
    panel("Spend in range", "stat", "currencyUSD", 12, 0, 6, 4,
          ("sum(increase(gateway_cost_usd_total[$__range]))", ""), decimals=4),
    panel("Failovers in range", "stat", "short", 18, 0, 6, 4,
          ("sum(increase(gateway_failovers_total[$__range])) or vector(0)", ""), decimals=0),
    panel("Monthly budget used", "bargauge", "percentunit", 0, 4, 12, 8,
          ("max by (team) (gateway_budget_spent_usd) / max by (team) (gateway_budget_limit_usd)",
           "{{team}}"), max=1, thresholds=steps(0.75, 0.9)),
    panel("Spend per hour by team", "timeseries", "currencyUSD", 12, 4, 12, 8,
          (f"sum by (team) (rate(gateway_cost_usd_total{RATE})) * 3600", "{{team}}")),
    panel("Upstream attempts by outcome", "timeseries", "ops", 0, 12, 12, 8,
          (f"sum by (provider, outcome) (rate(gateway_upstream_attempts_total{RATE}))",
           "{{provider}} {{outcome}}")),
    panel("Failovers", "timeseries", "ops", 12, 12, 12, 8,
          (f"sum by (from_target, to_target) (rate(gateway_failovers_total{RATE}))",
           "{{from_target}} to {{to_target}}")),
    panel("Request latency", "timeseries", "s", 0, 20, 12, 8,
          (quantile(0.5, "gateway_request_duration_seconds", "model"), "{{model}} p50"),
          (quantile(0.95, "gateway_request_duration_seconds", "model"), "{{model}} p95")),
    panel("Time to first chunk, p95", "timeseries", "s", 12, 20, 12, 8,
          (quantile(0.95, "gateway_upstream_first_chunk_seconds", "provider"), "{{provider}}")),
    panel("Tokens / s", "timeseries", "short", 0, 28, 8, 8,
          (f"sum by (provider, direction) (rate(gateway_tokens_total{RATE}))",
           "{{provider}} {{direction}}")),
    panel("Policy rejections", "timeseries", "ops", 8, 28, 8, 8,
          (f"sum by (team, reason) (rate(gateway_rejections_total{RATE}))", "{{team}} {{reason}}")),
    panel("Open circuits", "timeseries", "short", 16, 28, 8, 8,
          ("max by (provider, model) (gateway_circuit_open)", "{{provider}}/{{model}}"), max=1),
]
for i, p in enumerate(panels, 1):
    p["id"] = i

OUT.write_text(json.dumps({
    "uid": "llm-gateway",
    "title": "LLM Gateway",
    "schemaVersion": 39,
    "refresh": "10s",
    "time": {"from": "now-1h", "to": "now"},
    "panels": panels,
}, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT}")
