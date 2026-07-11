# mcp-ticketer in-cluster image (thor: deploy/thor/mcp-ticketer.yaml in the ai-meeting repo).
#
# Committed as part of AIMR-150 W3: the previously-deployed image (1784799-dnsfix) was
# built from an uncommitted ad-hoc Dockerfile; this file + serve_http.py make the build
# reproducible from the repo. Runtime contract mirrors that image exactly:
#   python:3.12-slim (Debian), package pip-installed into site-packages,
#   /app/serve_http.py entrypoint (FastMCP Streamable HTTP + bearer gate), port 8080,
#   MCP_TICKETER_ADAPTER + PLANE_* env supplied by the Deployment.
FROM python:3.12-slim

WORKDIR /src
COPY . /src
RUN pip install --no-cache-dir /src "uvicorn>=0.30" "starlette>=0.37" \
    && rm -rf /src

WORKDIR /app
COPY serve_http.py /app/serve_http.py

EXPOSE 8080
CMD ["python", "serve_http.py"]
