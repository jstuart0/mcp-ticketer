"""In-cluster HTTP entrypoint for mcp-ticketer (FastMCP Streamable HTTP + bearer auth).

Serves the mcp-ticketer MCP server over Streamable HTTP so the in-cluster aimeeting
agents can reach it (ClusterIP — NOT internet-exposed). The Plane adapter is configured
from env. A bearer-token gate (MCP_TICKETER_BEARER_TOKEN) is defense-in-depth on top of
the NetworkPolicy boundary; /healthz is unauthenticated for k8s probes.
"""

from __future__ import annotations

import json
import os
import pathlib

import uvicorn
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

import mcp_ticketer.adapters  # noqa: F401  # triggers AdapterRegistry.register(...) for all adapters
from mcp_ticketer.mcp.server.server_sdk import configure_adapter, mcp


def _build_plane_config() -> dict[str, str]:
    missing = [
        k
        for k in ("PLANE_API_KEY", "PLANE_WORKSPACE_SLUG", "PLANE_PROJECT_ID")
        if not os.environ.get(k)
    ]
    if missing:
        raise SystemExit(f"missing required env: {', '.join(missing)}")
    return {
        "api_key": os.environ["PLANE_API_KEY"],
        "instance_url": os.environ.get("PLANE_INSTANCE_URL", "https://api.plane.so"),
        "workspace_slug": os.environ["PLANE_WORKSPACE_SLUG"],
        "project_id": os.environ["PLANE_PROJECT_ID"],
    }


def _prepare_workdir() -> None:
    """Make a writable cwd holding a project-default config, so mcp-ticketer's
    per-session "associate this work with a ticket" guard never fires for agents.

    mcp-ticketer resolves both its project config (`.mcp-ticketer/config.json`) and
    its session state relative to `Path.cwd()`. The container runs read-only-root with
    only /tmp writable, and WORKDIR /app is not writable. We point cwd at a /tmp dir and
    seed `default_project` from PLANE_PROJECT_ID (single source of truth — the same value
    the adapter is scoped to). With a default project set, ticket(create) resolves the
    project as its epic-scope and creates a standalone issue — no interactive guard.
    """
    work = pathlib.Path(os.environ.get("MCP_TICKETER_WORKDIR", "/tmp/mcpt-work"))
    (work / ".mcp-ticketer").mkdir(parents=True, exist_ok=True)
    project_id = os.environ.get("PLANE_PROJECT_ID")
    if project_id:
        (work / ".mcp-ticketer" / "config.json").write_text(
            json.dumps({"default_project": project_id})
        )
    os.chdir(work)


_prepare_workdir()

_BEARER = os.environ.get("MCP_TICKETER_BEARER_TOKEN")


class BearerAuth(BaseHTTPMiddleware):
    """Require `Authorization: Bearer <token>` on everything except /healthz."""

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        if request.url.path == "/healthz":
            return await call_next(request)
        if _BEARER:
            if request.headers.get("authorization") != f"Bearer {_BEARER}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


async def _healthz(_: Request) -> PlainTextResponse:
    return PlainTextResponse("ok")


configure_adapter("plane", _build_plane_config())

# Disable the MCP streamable-HTTP DNS-rebinding Host/Origin validation. FastMCP
# auto-enables it (rejecting any Host that isn't localhost with HTTP 421 "Invalid
# Host header"), which breaks in-cluster service-to-service calls that arrive with
# Host=mcp-ticketer.aimeeting.svc.cluster.local. DNS-rebinding protection targets
# browser-origin attacks; this server is reachable only by NetworkPolicy-admitted
# in-cluster pods and is bearer-gated, so the protection adds no value here.
from mcp.server.transport_security import TransportSecuritySettings  # noqa: E402

mcp.settings.transport_security = TransportSecuritySettings(
    enable_dns_rebinding_protection=False
)

# FastMCP's streamable_http_app() is a Starlette app with its own lifespan (session
# manager). Modify it in place (add route + middleware) rather than mounting, to keep
# that lifespan intact.
app = mcp.streamable_http_app()
app.routes.append(Route("/healthz", _healthz, methods=["GET"]))
app.add_middleware(BearerAuth)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
