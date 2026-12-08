"""Exercise the stream parser over a real, bounded loopback HTTP response."""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from .stream_probe import Outcome, Trace, adapt, frame, score

_VISIBLE = frame("text", text="café")
_DONE = frame("done", reason="stop")
_MAX_BODY_BYTES = 128 * 1024

# Expected wire length may exceed bytes sent to force an actual short read.
_FIXTURES = {
    "/ok": (200, _VISIBLE + _DONE, 0),
    "/busy": (503, b"", 0),
    "/clean-eof": (200, _VISIBLE, 0),
    "/short-body": (200, _VISIBLE, 40),
    "/short-after-stop": (200, _VISIBLE + _DONE, 40),
    "/provider-error": (200, _VISIBLE + frame("error"), 0),
}


class _FixtureHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        # Keep the replay free of default access logs and per-request identifiers.
        pass

    def do_GET(self) -> None:
        code, body, missing = _FIXTURES.get(self.path, (404, b"", 0))
        self.send_response(code)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Content-Length", str(len(body) + missing))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True


@contextmanager
def fixture_server() -> Iterator[int]:
    with HTTPServer(("127.0.0.1", 0), _FixtureHandler) as server:
        runner = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        runner.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            runner.join()


def probe(port: int, path: str) -> Outcome:
    start = time.monotonic_ns()
    events: list[tuple[int, bytes | str]] = []
    received = 0
    failure = False
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)

    def stamp() -> int:
        return (time.monotonic_ns() - start) // 1_000_000

    try:
        connection.request("GET", path, headers={"Accept": "text/event-stream"})
        with connection.getresponse() as response:
            if response.status == 503:
                return Outcome(None, None, None, "rejected")
            expected = response.length
            if (
                response.status != 200
                or response.chunked
                or response.headers.get_content_type() != "text/event-stream"
                or expected is None
                or not 0 <= expected <= _MAX_BODY_BYTES
            ):
                return Outcome(None, None, None, "protocol_error")
            # Small reads deliberately fragment frames, including UTF-8 data.
            while chunk := response.read1(3):
                events.append((stamp(), chunk))
                received += len(chunk)
            failure = received != expected
    except (OSError, http.client.HTTPException):
        failure = True
    finally:
        connection.close()

    outcome = adapt(Trace(0, tuple(events)))
    if failure:
        # A stop may have been received already. Keep the observed text timing
        # but do not count an incomplete declared response as successful.
        return replace(outcome, status="transport_error", completion_ms=None)
    return outcome


def exercise() -> dict:
    with fixture_server() as port:
        outcomes = {path.removeprefix("/"): probe(port, path) for path in _FIXTURES}
    return {
        "source": "local HTTP fixture; elapsed times are observations, not a benchmark",
        "requests": {case: asdict(outcome) for case, outcome in outcomes.items()},
        "summary": score(list(outcomes.values()), 150, 300),
    }


if __name__ == "__main__":
    print(json.dumps(exercise(), indent=2, sort_keys=True))
