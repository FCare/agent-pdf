"""Interface HTTP directe d'un agent, sans Nexus : le backend full duplex appelle les outils de l'agent en HTTP.

    GET  /tools?user=<nom>                -> [{name, description, parameters}]   (schéma JSON des arguments)
    POST /tools/<nom>?user=<nom>  {args}  -> le résultat de l'agent (JSON)
    POST /events/<suffixe>?user=<nom> {payload} -> livre un message à l'abonnement de l'agent dont le topic finit par
                                                    <suffixe> (ex. « discussions » pour le profiler) ; réponse {ok}

Les handlers de l'agent ne changent pas : pour chaque utilisateur, on joue une fois sa fonction
``on_user_connected`` avec un faux client Nexus qui garde les abonnements et les topics que l'agent annonce ; un appel
HTTP déclenche l'abonnement du topic de requête, et la publication de l'agent sur son topic de réponse (ou sur le
``reply_to`` fourni) devient la réponse HTTP. Le côté MQTT réel de l'agent continue de fonctionner à côté.

Intégration dans l'agent (dans sa coroutine main) :

    import direct_http, sys
    asyncio.create_task(direct_http.serve(sys.modules[__name__], "_new_nexus_client", on_user_connected))
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import uuid
from typing import Any, Awaitable, Callable

from aiohttp import web

log = logging.getLogger("direct_http")
PORT = int(os.environ.get("DIRECT_HTTP_PORT", "8099"))
TIMEOUT = float(os.environ.get("DIRECT_HTTP_TIMEOUT", "60"))

_current: contextvars.ContextVar = contextvars.ContextVar("direct_http_session", default=None)


class _Capture:
    """Stands in for NexusClient inside the agent's handlers for one HTTP user session."""

    def __init__(self, username: str, session_id: str):
        self._username, self.session_id = username, session_id
        self.subs: dict[str, Callable] = {}
        self.published: list[tuple[str, Any]] = []
        self.waiters: dict[str, asyncio.Future] = {}

    # NexusClient surface used by the agents
    @property
    def username(self):
        return self._username

    @property
    def password(self):
        return None

    async def publish(self, topic: str, payload: Any, retain: bool = False) -> None:
        fut = self.waiters.pop(topic, None)
        if fut is not None and not fut.done():
            fut.set_result(payload)
        else:
            self.published.append((topic, payload))

    def subscribe(self, topic: str, callback: Callable) -> None:
        self.subs[topic] = callback

    def unsubscribe(self, topic: str) -> None:
        self.subs.pop(topic, None)

    async def request(self, topic: str, payload: Any, timeout: float = 30.0) -> Any:
        return None                  # no cross-agent requests over HTTP sessions

    def start_listening(self) -> None:
        pass

    def stop_listening(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


def _schema(example: Any) -> dict:
    """JSON schema from the agent's own example value (types only, mechanical)."""
    if isinstance(example, bool):
        return {"type": "boolean"}
    if isinstance(example, int):
        return {"type": "integer"}
    if isinstance(example, float):
        return {"type": "number"}
    if isinstance(example, str):
        return {"type": "string"}
    if isinstance(example, list):
        return {"type": "array", "items": _schema(example[0]) if example else {}}
    if isinstance(example, dict):
        return {"type": "object", "properties": {k: _schema(v) for k, v in example.items()}}
    return {}


class _Agent:
    def __init__(self, module, factory_name: str, on_user_connected: Callable[..., Awaitable]):
        self.module, self.on_user_connected = module, on_user_connected
        self.original = getattr(module, factory_name)
        self.sessions: dict[str, tuple[_Capture, list[dict]]] = {}
        self.lock = asyncio.Lock()

        async def factory(*args, **kwargs):
            capture = _current.get()
            if capture is not None:
                return capture
            return await self.original(*args, **kwargs)
        setattr(module, factory_name, factory)

    async def session(self, user: str) -> tuple[_Capture, list[dict]]:
        async with self.lock:
            if user in self.sessions:
                return self.sessions[user]
            sid = f"http-{uuid.uuid4().hex[:8]}"
            capture = _Capture(user, sid)
            agent_topics = f"users/{user}/{sid}/agent_topics"
            token = _current.set(capture)
            try:
                await self.on_user_connected("common/user_connected", {
                    "username": user, "authenticated": True, "password": "direct-http", "session_id": sid,
                    "private_topics": [{"agent": "direct_http", "topics": [
                        {"topic": agent_topics}, {"topic": f"users/{user}/discussions"}]}]})
            finally:
                _current.reset(token)
            tools = []
            for topic, payload in capture.published:
                if topic != agent_topics:
                    continue
                for entry in payload if isinstance(payload, list) else [payload]:
                    for t in entry.get("topics", []):
                        if t.get("access") == "write" and t["topic"] in capture.subs:
                            parts = t["topic"].split("/")
                            fmt = t.get("format") or {}
                            tools.append({
                                "name": "_".join(parts[3:]).replace("-", "_"),
                                "description": t.get("description", "")
                                + ("\nExemple d'arguments : " + json.dumps(fmt, ensure_ascii=False) if fmt else ""),
                                "parameters": _schema(fmt) if isinstance(fmt, dict) else {"type": "object"},
                                "topic": t["topic"], "response_topic": t.get("response_topic"),
                            })
            if tools:                # an agent that announced nothing is asked again next time
                self.sessions[user] = (capture, tools)
            log.info(f"[{user}] session HTTP {sid} : {[t['name'] for t in tools]}")
            return capture, tools

    async def call(self, user: str, name: str, args: dict) -> Any:
        capture, tools = await self.session(user)
        tool = next((t for t in tools if t["name"] == name), None)
        if tool is None:
            raise web.HTTPNotFound(text=json.dumps({"error": f"unknown tool {name}"}), content_type="application/json")
        reply_to = f"reply/http-{uuid.uuid4().hex}"
        fut = asyncio.get_running_loop().create_future()
        capture.waiters[reply_to] = fut
        if tool.get("response_topic"):
            capture.waiters[tool["response_topic"]] = fut
        payload = dict(args or {}, reply_to=reply_to)
        token = _current.set(capture)
        try:
            result = capture.subs[tool["topic"]](tool["topic"], payload)
            if asyncio.iscoroutine(result):
                asyncio.create_task(result)
        finally:
            _current.reset(token)
        try:
            return await asyncio.wait_for(fut, TIMEOUT)
        finally:
            capture.waiters.pop(reply_to, None)
            if tool.get("response_topic"):
                capture.waiters.pop(tool["response_topic"], None)

    async def event(self, user: str, suffix: str, payload: Any) -> bool:
        capture, _ = await self.session(user)
        topic = next((t for t in capture.subs if t.endswith("/" + suffix)), None)
        if topic is None:
            return False
        token = _current.set(capture)
        try:
            result = capture.subs[topic](topic, payload)
            if asyncio.iscoroutine(result):
                await result
        finally:
            _current.reset(token)
        return True


async def serve(module, factory_name: str, on_user_connected: Callable[..., Awaitable], port: int = PORT) -> None:
    agent = _Agent(module, factory_name, on_user_connected)

    async def list_tools(request: web.Request):
        _, tools = await agent.session(request.query.get("user", "anonyme"))
        return web.json_response([{k: t[k] for k in ("name", "description", "parameters")} for t in tools])

    async def call_tool(request: web.Request):
        args = await request.json() if request.can_read_body else {}
        result = await agent.call(request.query.get("user", "anonyme"), request.match_info["name"], args)
        return web.json_response(result, dumps=lambda o: json.dumps(o, ensure_ascii=False, default=str))

    async def post_event(request: web.Request):
        payload = await request.json() if request.can_read_body else None
        ok = await agent.event(request.query.get("user", "anonyme"), request.match_info["suffix"], payload)
        return web.json_response({"ok": ok})

    app = web.Application()
    app.add_routes([web.get("/tools", list_tools), web.post("/tools/{name}", call_tool),
                    web.post("/events/{suffix}", post_event)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", port).start()
    log.info(f"interface HTTP directe sur :{port}")
