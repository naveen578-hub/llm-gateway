"""See the gateway work with no API keys, Redis or Docker.

Starts an in-memory Redis, a flaky fake OpenAI, a healthy fake Ollama and the
real gateway, then sends requests over HTTP:  python scripts/demo.py
"""

import asyncio
import json
import logging
import sys
import threading
from pathlib import Path

import httpx
import uvicorn
from fakeredis import TcpFakeServer
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, str(Path(__file__).parent.parent))
from gateway.app import create_app  # noqa: E402
from gateway.config import Config  # noqa: E402

KEY = "demo-key-not-a-secret"
REDIS, OPENAI, OLLAMA, GATEWAY = 16379, 18001, 18002, 18000


def fake_upstream(name: str, state: dict) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if state["down"]:
            return JSONResponse({"error": {"message": f"{name} is down"}}, 503)
        body = await request.json()
        text = f"Hello from {name}!"
        usage = {"prompt_tokens": 1000, "completion_tokens": 2000}
        if not body.get("stream"):
            return {
                "id": "demo", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": usage,
            }

        async def events():
            words = [{"content": w + " "} for w in text.split()]
            for delta, finish in [*((w, None) for w in words), ({}, "stop")]:
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
                yield f"data: {json.dumps({'id': 'demo', 'choices': [choice]})}\n\n"
                await asyncio.sleep(0.05)
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\ndata: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def config() -> Config:
    return Config.model_validate({
        "redis_url": f"redis://127.0.0.1:{REDIS}/0",
        "breaker": {"failure_threshold": 2, "cooldown_s": 2},
        "providers": {
            "openai": {"kind": "openai", "api_key": "x", "base_url": f"http://127.0.0.1:{OPENAI}/v1"},
            "ollama": {"kind": "ollama", "base_url": f"http://127.0.0.1:{OLLAMA}/v1"},
        },
        "routes": {"smart": {"targets": [
            {"provider": "openai", "model": "gpt-demo", "price": {"input": 2, "output": 10}},
            {"provider": "ollama", "model": "llama-demo"},
        ]}},
        "teams": {"demo": {"api_key": KEY, "monthly_budget_usd": 0.10,
                           "requests_per_minute": 8, "tokens_per_minute": 1_000_000}},
    })


async def main() -> None:
    logging.getLogger("gateway").setLevel(logging.ERROR)
    redis = TcpFakeServer(("127.0.0.1", REDIS), server_type="redis")
    threading.Thread(target=redis.serve_forever, daemon=True).start()

    openai = {"down": False}
    servers = [
        uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        for app, port in [
            (fake_upstream("OpenAI", openai), OPENAI),
            (fake_upstream("Ollama", {"down": False}), OLLAMA),
            (create_app(config()), GATEWAY),
        ]
    ]
    tasks = [asyncio.create_task(s.serve()) for s in servers]
    while not all(s.started for s in servers):
        await asyncio.sleep(0.05)

    client = httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{GATEWAY}", headers={"Authorization": f"Bearer {KEY}"}, timeout=10
    )

    async def ask(label: str, **extra) -> httpx.Response:
        body = {"model": "smart", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 3000}
        r = await client.post("/v1/chat/completions", json=body | extra)
        if r.status_code != 200:
            answer = r.json()["error"]["message"]
        elif extra.get("stream"):
            answer = f"{r.text.count('data: ')} SSE events"
        else:
            answer = r.json()["choices"][0]["message"]["content"]
        served = r.headers.get("x-gateway-provider", "-")
        print(f"{label:<26} {r.status_code}  served by {served:<7} {answer}")
        return r

    await ask("healthy")
    await ask("healthy, streaming", stream=True)
    openai["down"] = True
    await ask("OpenAI down, failure 1")
    await ask("OpenAI down, failure 2")
    await ask("circuit open, no wait")
    openai["down"] = False
    await asyncio.sleep(2.1)
    await ask("recovered after cooldown")
    # Holds $0.05 for worst-case output, but only ~$0.034 of budget is left.
    await ask("too costly for budget", max_tokens=5000)
    await ask("one more")
    await ask("ninth request this minute")
    print("\nusage:", json.dumps((await client.get("/v1/usage")).json()))
    metrics = (await client.get("/metrics")).text
    print(*[l for l in metrics.splitlines() if l.startswith(("gateway_failovers_total{", "gateway_rejections_total{"))], sep="\n")

    await client.aclose()
    for server in servers:
        server.should_exit = True
    await asyncio.gather(*tasks)
    redis.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
