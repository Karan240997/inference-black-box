"""Replay sanitized SSE recordings; no network or provider dependency."""

from __future__ import annotations

import codecs
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass

_MAX_FRAME_CHARS = 64 * 1024


class ProtocolError(ValueError):
    """The recording violates the expected adapter contract."""


class SSEFrames:
    """Incremental UTF-8 data frames with CR, LF, CRLF and EOF discard."""

    def __init__(self) -> None:
        self.decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="surrogateescape")
        self.line: list[str] = []
        self.data: list[str] = []
        self.size = 0
        self.after_cr = False

    def feed(self, chunk: bytes) -> Iterator[str]:
        for char in self.decoder.decode(chunk):
            if 0xDC80 <= ord(char) <= 0xDCFF:
                raise ProtocolError("invalid UTF-8")
            if self.after_cr:
                self.after_cr = False
                if char == "\n":
                    continue
            if char in "\r\n":
                self.after_cr = char == "\r"
                if not self.line:
                    if self.data:
                        yield "\n".join(self.data)
                    self.data.clear()
                    self.size = 0
                else:
                    line = "".join(self.line)
                    self.line.clear()
                    field, _, value = line.partition(":")
                    if field == "data":
                        self.data.append(value.removeprefix(" "))
                        self.size += len(value) + 1
            else:
                self.line.append(char)
                if self.size + len(self.line) > _MAX_FRAME_CHARS:
                    raise ProtocolError("frame exceeds size limit")

    def finish(self) -> None:
        # Validate final UTF-8, but a partial SSE frame does not dispatch.
        if self.decoder.decode(b"", final=True):
            raise ProtocolError("incomplete UTF-8")


@dataclass(frozen=True)
class Trace:
    offered_ms: int
    # A transport event is bytes, or a low-cardinality transport outcome.
    events: tuple[tuple[int, bytes | str], ...]


@dataclass(frozen=True)
class Outcome:
    first_text_ms: int | None
    first_visible_ms: int | None
    completion_ms: int | None
    status: str


def adapt(trace: Trace) -> Outcome:
    previous = trace.offered_ms
    for at, _ in trace.events:
        if at < previous:
            raise ValueError("recording time must not go backwards")
        previous = at

    first_text = first_visible = None
    frames = SSEFrames()

    def end(status: str, completion: int | None = None) -> Outcome:
        return Outcome(first_text, first_visible, completion, status)

    try:
        for at, part in trace.events:
            since_offer = at - trace.offered_ms
            if isinstance(part, str):
                if part not in {"rejected", "cancelled", "transport_error"}:
                    return end("protocol_error")
                if part == "rejected" and first_text is not None:
                    return end("protocol_error")
                return end(part)
            for data in frames.feed(part):
                obj = json.loads(data)
                if not isinstance(obj, dict):
                    return end("protocol_error")
                kind = obj.get("kind")
                if kind == "metadata":
                    continue
                if kind == "error":
                    return end("provider_error")
                if kind == "done":
                    if obj.get("reason") == "length":
                        return end("truncated")
                    if obj.get("reason") != "stop":
                        return end("protocol_error")
                    if first_visible is None:
                        return end("empty")
                    return end("completed", since_offer)
                if kind not in ("reasoning", "text") or not isinstance(
                    obj.get("text"), str
                ):
                    return end("protocol_error")
                if not obj["text"]:
                    continue
                if first_text is None:
                    first_text = since_offer
                if kind == "text" and first_visible is None:
                    first_visible = since_offer
        frames.finish()
    except (UnicodeDecodeError, json.JSONDecodeError, ProtocolError, RecursionError):
        return end("protocol_error")
    return end("incomplete")


def score(outcomes: list[Outcome], visible_slo: int, completion_slo: int) -> dict:
    def p95(values: Iterable[int | None]) -> dict:
        samples = sorted(value for value in values if value is not None)
        rank = (95 * len(samples) + 99) // 100
        return {"ms": samples[rank - 1] if rank else None, "n": len(samples)}

    deadline_outcomes = dict.fromkeys(
        ("on_time", "no_visible", "no_completion", "visible_late",
         "completion_late", "both_late"),
        0,
    )
    for outcome in outcomes:
        if outcome.first_visible_ms is None:
            bucket = "no_visible"
        elif outcome.status != "completed" or outcome.completion_ms is None:
            bucket = "no_completion"
        else:
            visible_late = outcome.first_visible_ms > visible_slo
            completion_late = outcome.completion_ms > completion_slo
            bucket = {
                (False, False): "on_time",
                (True, False): "visible_late",
                (False, True): "completion_late",
                (True, True): "both_late",
            }[visible_late, completion_late]
        deadline_outcomes[bucket] += 1

    return {
        "offered": len(outcomes),
        "joint_on_time": deadline_outcomes["on_time"],
        "deadline_outcomes": deadline_outcomes,
        "terminal_statuses": dict(Counter(o.status for o in outcomes)),
        "first_text_p95": p95(o.first_text_ms for o in outcomes),
        "first_visible_p95": p95(o.first_visible_ms for o in outcomes),
    }


def frame(kind: str, **fields: str) -> bytes:
    return b"data: " + json.dumps(
        {"kind": kind, **fields}, ensure_ascii=False
    ).encode("utf-8") + b"\n\n"


def compare() -> dict:
    token = frame("text", text="café")
    hidden = frame("reasoning", text="synthetic placeholder")
    done = frame("done", reason="stop")
    broken = frame("error")
    offsets = (0, 20, 40, 60)
    candidates = {
        "early_hidden": [
            [(55, hidden), (210, token), (280, done)],
            [(75, hidden), (190, token), (290, done)],
            [(110, token), (265, done)],
            [(80, "rejected")],
        ],
        "earlier_visible": [
            [(90, token), (225, done)],
            [(110, token), (245, done)],
            [(140, token), (285, done)],
            [(150, token), (310, done)],
        ],
    }
    output = {}
    for name, recordings in candidates.items():
        outcomes = [
            adapt(Trace(offer, tuple((offer + t, part) for t, part in events)))
            for offer, events in zip(offsets, recordings, strict=True)
        ]
        output[name] = {
            "score": score(outcomes, 150, 300),
            "requests": [asdict(o) for o in outcomes],
        }
    output["failure_control"] = asdict(adapt(Trace(0, ((85, token), (90, broken)))))
    return output


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, sort_keys=True))
