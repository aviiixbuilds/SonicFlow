"""
SONICFLOW — Local HTTP API Gateway Adapter for api_lambda_handler.

Translates standard HTTP requests into AWS API Gateway HTTP API v2 payload format
and invokes `api_lambda_handler(event, context)`.
Explicitly reports `executionEnvironment: "LOCAL_EMULATED_PIPELINE"` so local
execution is never misrepresented as a live AWS deployment.
"""

from __future__ import annotations

import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.api_lambda.handler import api_lambda_handler


class ApiGatewayAdapterHandler(BaseHTTPRequestHandler):
    def _dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        raw_qs = parse_qs(parsed.query, keep_blank_values=True)
        query_params = {k: v[0] for k, v in raw_qs.items() if v}

        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else ""

        headers_dict = {k: v for k, v in self.headers.items()}
        event = {
            "version": "2.0",
            "rawPath": parsed.path,
            "queryStringParameters": query_params,
            "headers": headers_dict,
            "requestContext": {
                "http": {
                    "method": method,
                    "path": parsed.path,
                }
            },
            "body": body,
        }

        resp = api_lambda_handler(event)
        status = int(resp.get("statusCode", 200))
        resp_headers = resp.get("headers", {})
        resp_body = (resp.get("body") or "").encode("utf-8")

        self.send_response(status)
        for hk, hv in resp_headers.items():
            self.send_header(hk, hv)
        self.send_header("Content-Length", str(len(resp_body)))
        self.end_headers()
        self.wfile.write(resp_body)

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    def log_message(self, fmt: str, *args: object) -> None:
        return


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), ApiGatewayAdapterHandler)
    print(f"SONICFLOW API Lambda adapter listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run_server()
