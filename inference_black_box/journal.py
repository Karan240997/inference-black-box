"""Durable reference sink: exact transport receipts plus deduplicated logical events.

One file represents one pre-authorized replay source (scenario + policy).
Delivery offsets are zero-based and may arrive out of order, or repeat. A replay
after commit-before-ack is a no-op. Different bytes at an existing offset or
event sequence are a conflict, not an update.
"""

from contextlib import closing
from dataclasses import asdict, fields
from hashlib import sha256
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from .replay import Event

DDL = """
CREATE TABLE IF NOT EXISTS logical_events (
  event_seq INTEGER PRIMARY KEY CHECK (event_seq > 0),
  payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS transport_receipts (
  source_offset INTEGER PRIMARY KEY CHECK (source_offset >= 0),
  event_seq INTEGER NOT NULL REFERENCES logical_events (event_seq),
  payload_sha256 TEXT NOT NULL
);
"""
EVENT_FIELDS = {f.name for f in fields(Event)}


def encode(event: Event) -> bytes:
    return json.dumps(asdict(event), sort_keys=True, separators=(",", ":")).encode("utf-8")


def decode(payload: bytes) -> Event:
    try:
        row = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("invalid event JSON") from e
    if not isinstance(row, dict) or set(row) != EVENT_FIELDS:
        raise ValueError("invalid event fields")
    for name, minimum in (("seq", 1), ("time_ms", 0)):
        if type(row[name]) is not int or not minimum <= row[name] < 2**63:
            raise ValueError(f"invalid event {name}")
    if not isinstance(row["kind"], str) or not row["kind"]:
        raise ValueError("invalid event kind")
    for name in ("request_id", "reason"):
        if row[name] is not None and not isinstance(row[name], str):
            raise ValueError(f"invalid event {name}")
    for name, minimum in (("worker", 0), ("attempt", 1)):
        if row[name] is not None and (type(row[name]) is not int or row[name] < minimum):
            raise ValueError(f"invalid event {name}")
    event = Event(**row)
    if encode(event) != payload:
        raise ValueError("event is not in canonical wire format")
    return event


class ReceiptJournal:
    def __init__(self, path: str | Path):
        self.path = path
        with closing(self._connect()) as db:
            db.executescript(DDL)

    def _connect(self):
        database = sqlite3.connect(self.path, timeout=5)
        database.execute("PRAGMA foreign_keys = ON")
        database.execute("PRAGMA synchronous = FULL")
        return database

    def append(self, deliveries: Iterable[tuple[int, bytes]]) -> dict[str, int]:
        counts = dict(receipts=0, logical_events=0, repeated_offsets=0)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for offset, payload in deliveries:
                if type(offset) is not int or not 0 <= offset < 2**63 or not isinstance(payload, bytes):
                    raise ValueError("invalid delivery")
                event = decode(payload)
                digest = sha256(payload).hexdigest()
                receipt = db.execute(
                    "SELECT event_seq, payload_sha256 FROM transport_receipts WHERE source_offset = ?",
                    (offset,),
                ).fetchone()
                known = db.execute("SELECT payload FROM logical_events WHERE event_seq = ?", (event.seq,)).fetchone()
                if receipt:
                    if receipt != (event.seq, digest) or known != (payload,):
                        raise ValueError(f"transport offset collision: {offset}")
                    counts["repeated_offsets"] += 1
                    continue
                if known and known != (payload,):
                    raise ValueError(f"logical event collision: {event.seq}")
                if not known:
                    db.execute("INSERT INTO logical_events VALUES (?, ?)", (event.seq, payload))
                    counts["logical_events"] += 1
                db.execute("INSERT INTO transport_receipts VALUES (?, ?, ?)", (offset, event.seq, digest))
                counts["receipts"] += 1
        return counts

    def read_prefix(self, next_offset: int) -> tuple[Event, ...]:
        """Return logical events carried by a complete start-at-zero transport prefix."""
        if type(next_offset) is not int or not 0 <= next_offset < 2**63:
            raise ValueError("invalid next offset")
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            count, = db.execute(
                "SELECT count(*) FROM transport_receipts WHERE source_offset < ?", (next_offset,)
            ).fetchone()
            if count != next_offset:
                raise ValueError(f"incomplete transport prefix: found {count}, expected {next_offset}")
            rows = db.execute(
                """SELECT l.payload FROM logical_events l
                   WHERE l.event_seq IN (SELECT event_seq FROM transport_receipts WHERE source_offset < ?)
                   ORDER BY l.event_seq""", (next_offset,)
            ).fetchall()
            return tuple(decode(payload) for (payload,) in rows)
