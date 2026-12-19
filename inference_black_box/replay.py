"""Discrete-event simulator with an independently replayable immutable event stream."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from heapq import heappop, heappush
import json
from random import Random
from typing import Iterable

TENANTS = ("premium", "standard")
POLICIES = ("fifo", "deadline")
STATUSES = ("offered", "rejected", "expired", "queued", "running", "completed", "failed")


@dataclass(frozen=True, slots=True)
class Request:
    id: str
    tenant: str
    arrival_ms: int
    deadline_ms: int
    prefill_ms: int
    decode_ms: int


@dataclass(frozen=True, slots=True)
class Scenario:
    id: str
    label: str
    seed: int
    cutoff_ms: int
    workers: int
    queue_limit: int
    requests: tuple[Request, ...]
    outages: tuple[tuple[int, int, int], ...] = ()
    aging_ms: int = 240


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    time_ms: int
    kind: str
    request_id: str | None = None
    worker: int | None = None
    attempt: int | None = None
    reason: str | None = None


def make_scenario(scenario_id: str, seed: int = 23) -> Scenario:
    """Use identical offered requests and disruption timing across policies."""
    labels = {"baseline": "Steady traffic", "burst": "Traffic burst", "worker_loss": "Worker loss"}
    if scenario_id not in labels:
        raise ValueError(f"unknown scenario: {scenario_id}")
    rng = Random(seed)
    arrivals = list(range(0, 2800, 70))
    if scenario_id != "baseline":
        arrivals += [850 + i * 16 for i in range(32)]
    requests = []
    for i, arrival in enumerate(sorted(arrivals), 1):
        tenant = "premium" if rng.randrange(4) == 0 else "standard"
        deadline = arrival + (rng.randrange(170, 280) if tenant == "premium" else rng.randrange(300, 500))
        prefill = rng.randrange(34, 103) + (rng.randrange(110, 160) if i % 8 == 0 else 0)
        requests.append(Request(f"r{i:03d}", tenant, arrival, deadline, prefill, rng.randrange(40, 105)))
    outages = ((0, 910, 1810),) if scenario_id == "worker_loss" else ()
    return Scenario(scenario_id, labels[scenario_id], seed, 2800, 3, 13, tuple(requests), outages)


def run(scenario: Scenario, policy: str, *, estimate_bps: int = 10_000) -> tuple[Event, ...]:
    """Emit a trace. The estimator scales actual prefill for sensitivity tests."""
    if not 1_000 <= estimate_bps <= 30_000:
        raise ValueError("prefill estimate multiplier must be 1000 to 30000 basis points")

    def estimated_prefill(request):
        return (request.prefill_ms * estimate_bps + 9_999) // 10_000
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    requests = {r.id: r for r in scenario.requests}
    if len(requests) != len(scenario.requests):
        raise ValueError("duplicate request ID")
    if scenario.workers < 1 or scenario.queue_limit < 1 or scenario.aging_ms < 0 or scenario.cutoff_ms < 0:
        raise ValueError("invalid scenario capacity or clock")
    for r in scenario.requests:
        if r.tenant not in TENANTS or r.arrival_ms < 0 or r.deadline_ms < r.arrival_ms or min(r.prefill_ms, r.decode_ms) < 1:
            raise ValueError(f"invalid request: {r.id}")

    # Heap ordering is part of the fixture contract: loss, recovery, emissions,
    # completions, then arrivals, with dispatch after all work at each timestamp.
    todo: list[tuple[int, int, int, tuple]] = []
    trace: list[Event] = []
    pending: dict[str, Request] = {}
    busy: dict[int, tuple[str, int]] = {}
    down: set[int] = set()
    attempts: Counter[str] = Counter()
    has_token: set[str] = set()
    serial = 0

    def push(time_ms, order, *payload):
        nonlocal serial
        serial += 1
        heappush(todo, (time_ms, order, serial, payload))

    def emit(now, kind, rid=None, worker=None, attempt=None, reason=None):
        trace.append(Event(len(trace) + 1, now, kind, rid, worker, attempt, reason))

    for r in sorted(scenario.requests, key=lambda item: (item.arrival_ms, item.id)):
        push(r.arrival_ms, 4, r.id)
        if policy == "deadline":
            push(r.deadline_ms + 1, 5, r.id)
    windows: dict[int, list[tuple[int, int]]] = {i: [] for i in range(scenario.workers)}
    for worker, start, end in sorted(scenario.outages):
        if worker not in windows or not 0 <= start < end or (windows[worker] and start <= windows[worker][-1][1]):
            raise ValueError("invalid or overlapping outage")
        windows[worker].append((start, end))
        push(start, 0, worker)
        push(end, 1, worker)

    def dispatch(now):
        if policy == "deadline":
            for rid, r in sorted(pending.items()):
                if now + estimated_prefill(r) > r.deadline_ms:
                    emit(now, "expired", rid, reason="insufficient_prefill_budget")
                    del pending[rid]
        for worker in range(scenario.workers):
            if not pending or worker in down or worker in busy:
                continue
            if policy == "fifo":
                rid = next(iter(pending))
            else:
                def rank(item):
                    promoted = now - item.arrival_ms >= scenario.aging_ms
                    priority = item.arrival_ms if promoted else item.deadline_ms
                    return (not promoted, priority, item.arrival_ms, item.id)
                rid = min(pending.values(), key=rank).id
            r = pending.pop(rid)
            attempts[rid] += 1
            attempt = attempts[rid]
            busy[worker] = (rid, attempt)
            emit(now, "started", rid, worker, attempt)
            push(now + r.prefill_ms, 2, worker, rid, attempt)
            push(now + r.prefill_ms + r.decode_ms, 3, worker, rid, attempt)

    while todo and todo[0][0] <= scenario.cutoff_ms:
        now = todo[0][0]
        while todo and todo[0][0] == now:
            _, order, _, data = heappop(todo)
            if order == 0:
                worker, = data
                down.add(worker)
                emit(now, "worker_down", worker=worker)
                lost = busy.pop(worker, None)
                if lost:
                    rid, attempt = lost
                    if rid in has_token:
                        emit(now, "failed", rid, worker, attempt, reason="lost_after_first_token")
                    elif attempt >= 2:
                        emit(now, "failed", rid, worker, attempt, reason="retry_budget_exhausted")
                    elif len(pending) >= scenario.queue_limit:
                        emit(now, "failed", rid, worker, attempt, reason="retry_queue_full")
                    else:
                        pending[rid] = requests[rid]
                        emit(now, "requeued", rid, worker, attempt, reason="lost_before_first_token")
            elif order == 1:
                worker, = data
                down.remove(worker)
                emit(now, "worker_up", worker=worker)
            elif order in (2, 3):
                worker, rid, attempt = data
                if busy.get(worker) != (rid, attempt):
                    continue
                if order == 2:
                    has_token.add(rid)
                    emit(now, "first_token", rid, worker, attempt)
                else:
                    del busy[worker]
                    emit(now, "completed", rid, worker, attempt)
            elif order == 4:
                rid, = data
                emit(now, "offered", rid)
                r = requests[rid]
                if policy == "deadline" and now + estimated_prefill(r) > r.deadline_ms:
                    emit(now, "rejected", rid, reason="insufficient_prefill_budget")
                elif len(pending) >= scenario.queue_limit:
                    emit(now, "rejected", rid, reason="queue_full")
                else:
                    pending[rid] = r
                    emit(now, "admitted", rid)
            elif order == 5:
                rid, = data
                if rid in pending:
                    del pending[rid]
                    emit(now, "expired", rid, reason="deadline_elapsed")
        dispatch(now)
    return tuple(trace)


def nearest_rank(values: Iterable[int], percentile: int) -> int | None:
    numbers = sorted(values)
    if not 1 <= percentile <= 100:
        raise ValueError("percentile must be 1 to 100")
    return numbers[(len(numbers) * percentile + 99) // 100 - 1] if numbers else None


def snapshot(requests: Iterable[Request], receipts: Iterable[Event], cutoff_ms: int) -> dict:
    """Fold accepted receipts as of the replay clock, independent of delivery order."""
    if cutoff_ms < 0:
        raise ValueError("negative cutoff")
    known: dict[int, Event] = {}
    for event in receipts:
        if event.seq < 1 or event.time_ms < 0:
            raise ValueError("invalid event identity or clock")
        if event.seq in known and known[event.seq] != event:
            raise ValueError(f"receipt identity collision: {event.seq}")
        known[event.seq] = event
    # A snapshot contains one producer stream. Receipt order and sequence
    # gaps are allowed, but producer time must not move backwards.
    events: list[Event] = []
    previous: Event | None = None
    for event in sorted(known.values(), key=lambda e: e.seq):
        if previous is not None and event.time_ms < previous.time_ms:
            raise ValueError(f"event time regressed at sequence {event.seq} after {previous.seq}")
        previous = event
        if event.time_ms <= cutoff_ms:
            events.append(event)
    offered = {r.id: r for r in requests}
    rows: dict[str, dict] = {}
    depth = 0
    queue = {0: 0}
    transitions = {
        "admitted": ("offered", "queued"), "rejected": ("offered", "rejected"),
        "started": ("queued", "running"), "requeued": ("running", "queued"),
        "expired": ("queued", "expired"), "first_token": ("running", "running"),
        "completed": ("running", "completed"), "failed": ("running", "failed"),
    }
    for event in events:
        if event.kind in ("worker_down", "worker_up"):
            continue
        if event.request_id not in offered:
            raise ValueError(f"unknown request: {event.request_id}")
        r = offered[event.request_id]
        if event.kind == "offered":
            if r.id in rows or event.time_ms != r.arrival_ms:
                raise ValueError(f"invalid offer: {r.id}")
            rows[r.id] = {
                "id": r.id, "tenant": r.tenant, "arrival_ms": r.arrival_ms, "deadline_ms": r.deadline_ms,
                "started_ms": None, "first_token_ms": None, "completed_ms": None, "attempts": 0,
                "status": "offered", "admitted": False, "queue_age_ms": None, "reason": None,
                "worker_id": None, "end_ms": None,
            }
            continue
        row = rows.get(r.id)
        transition = transitions.get(event.kind)
        if row is None or transition is None or row["status"] != transition[0]:
            raise ValueError(f"illegal {event.kind} transition for {r.id}")
        if event.kind == "admitted":
            row["admitted"] = True
        elif event.kind == "started":
            if event.attempt != row["attempts"] + 1:
                raise ValueError(f"invalid attempt for {r.id}")
            row["attempts"] = event.attempt
            row["started_ms"] = event.time_ms
            row["worker_id"] = event.worker
        elif event.kind in ("first_token", "completed", "failed", "requeued"):
            if event.attempt != row["attempts"] or event.worker != row["worker_id"]:
                raise ValueError(f"stale attempt for {r.id}")
            if event.kind == "first_token":
                if row["first_token_ms"] is not None:
                    raise ValueError(f"duplicate first token: {r.id}")
                row["first_token_ms"] = event.time_ms
            elif event.kind == "completed":
                if row["first_token_ms"] is None:
                    raise ValueError(f"completion before first token: {r.id}")
                row["completed_ms"] = event.time_ms
            elif event.kind == "requeued" and row["first_token_ms"] is not None:
                raise ValueError(f"retry after first token: {r.id}")
        if transition[0] == "queued" or transition[1] == "queued":
            depth += (transition[1] == "queued") - (transition[0] == "queued")
            queue[event.time_ms] = depth
        row["status"] = transition[1]
        row["reason"] = event.reason
        if row["status"] in ("rejected", "expired", "completed", "failed"):
            row["end_ms"] = event.time_ms

    for row in rows.values():
        if row["status"] == "queued":
            row["queue_age_ms"] = cutoff_ms - row["arrival_ms"]

    def summarize(values):
        status = Counter(r["status"] for r in values)
        with_token = [r for r in values if r["first_token_ms"] is not None]
        return {
            "offered": len(values), "admitted": sum(r["admitted"] for r in values),
            "on_time": sum(r["first_token_ms"] <= r["deadline_ms"] for r in with_token),
            "with_token": len(with_token),
            "p95_ttft_ms": nearest_rank((r["first_token_ms"] - r["arrival_ms"] for r in with_token), 95),
            **{name: status[name] for name in STATUSES if name != "offered"},
            "unresolved": status["offered"],
            "oldest_queue_age_ms": max((r["queue_age_ms"] for r in values if r["queue_age_ms"] is not None), default=None),
        }

    values = sorted(rows.values(), key=lambda r: (r["arrival_ms"], r["id"]))
    return {
        "metrics": summarize(values), "tenants": {t: summarize([r for r in values if r["tenant"] == t]) for t in TENANTS},
        "requests": values,
        "queue": [{"time_ms": t, "depth": d} for t, d in (queue | {cutoff_ms: depth}).items()],
    }


def export(seed: int = 23) -> dict:
    scenarios = []
    descriptions = {
        "baseline": "Three workers and one request every 70 ms. Use it as the control.",
        "burst": "A 32-request surge stresses the same bounded queue and worker fleet.",
        "worker_loss": "The surge coincides with a 900 ms outage on worker 0. Watch retries and queue recovery.",
    }
    for scenario_id in ("baseline", "burst", "worker_loss"):
        s = make_scenario(scenario_id, seed)
        workload = json.dumps([asdict(r) for r in s.requests], separators=(",", ":"), sort_keys=True).encode()
        policies = {}
        for policy in POLICIES:
            events = run(s, policy)
            policies[policy] = {**snapshot(s.requests, events, s.cutoff_ms), "timeline": [asdict(e) for e in events]}
        scenarios.append({
            "id": s.id, "label": s.label, "description": descriptions[s.id], "seed": s.seed, "cutoff_ms": s.cutoff_ms, "workers": s.workers,
            "queue_limit": s.queue_limit, "workload_sha256": sha256(workload).hexdigest(),
            "outages": [{"worker": w, "start_ms": start, "end_ms": end} for w, start, end in s.outages],
            "policies": policies,
        })
    return {"schema_version": 1, "source": "deterministic synthetic inference simulation", "scenarios": scenarios}
