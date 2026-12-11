"""Tiny OpenAI-compatible streaming server for testing the load generator without a GPU.

It simulates a batching server: time to first token grows with the number of in-flight
requests, and each output token takes a fixed decode step. The numbers are fake; the
point is to check that the harness measures TTFT, TPOT and throughput correctly.

    uv run python -m bench.mock_server --port 8000
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The default listen backlog of 5 drops connections at high concurrency on macOS.
ThreadingHTTPServer.request_queue_size = 512

IN_FLIGHT = 0
LOCK = threading.Lock()
SEEN_PROMPTS: set[str] = set()
CACHE_QUERIES = 0  # prompt tokens (words here) asked of the cache, like vLLM's counter
CACHE_HITS = 0     # of those, tokens from a prompt seen before


def make_handler(prefill_ms: float, decode_ms: float, per_request_ms: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep test output quiet
            pass

        def do_GET(self):
            # /health and /metrics, like vLLM, so scripts that wait for them can be tested
            if self.path == "/health":
                body = b""
            elif self.path == "/metrics":
                body = (f"mock_in_flight {IN_FLIGHT}\n"
                        f"vllm:prefix_cache_queries_total {float(CACHE_QUERIES)}\n"
                        f"vllm:prefix_cache_hits_total {float(CACHE_HITS)}\n").encode()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            global IN_FLIGHT, CACHE_QUERIES, CACHE_HITS
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            n = int(body.get("max_tokens", 16))
            prompt = str(body.get("prompt", ""))
            with LOCK:
                words = len(prompt.split())
                CACHE_QUERIES += words
                if prompt in SEEN_PROMPTS:
                    CACHE_HITS += words
                SEEN_PROMPTS.add(prompt)
                IN_FLIGHT += 1
                load = IN_FLIGHT
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                time.sleep((prefill_ms + per_request_ms * (load - 1)) / 1000)
                for i in range(n):
                    if i:
                        time.sleep(decode_ms / 1000)
                    self._chunk({"choices": [{"index": 0, "text": " tok"}]})
                self._chunk({"choices": [], "usage": {"completion_tokens": n}})
                self._raw(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
            finally:
                with LOCK:
                    IN_FLIGHT -= 1

        def _chunk(self, obj):
            self._raw(f"data: {json.dumps(obj)}\n\n".encode())

        def _raw(self, data: bytes):
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--prefill-ms", type=float, default=40.0)
    ap.add_argument("--decode-ms", type=float, default=10.0)
    ap.add_argument("--per-request-ms", type=float, default=5.0, help="extra TTFT per in-flight request")
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(args.prefill_ms, args.decode_ms, args.per_request_ms))
    print(f"mock server on http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
