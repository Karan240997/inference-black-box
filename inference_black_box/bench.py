"""Run paired simulations to test prefill-estimate and queue-aging sensitivity."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from statistics import median
from .replay import TENANTS, make_scenario, run, snapshot


def peak_queued_age_by_tenant(requests, events, cutoff_ms):
    """Peak ingress age while queued, including departed and retried requests.

    Input is the canonical simulator trace, not an unordered receipt stream.
    Requeue preserves original ingress age (including time on the lost worker).
    """
    metadata = {request.id: request for request in requests}
    pending = set()
    peaks = dict.fromkeys(TENANTS)

    def sample(rid, now):
        request = metadata[rid]
        age = now - request.arrival_ms
        previous = peaks[request.tenant]
        if previous is None or age > previous:
            peaks[request.tenant] = age

    for event in events:
        if event.time_ms > cutoff_ms:
            break
        if event.kind in ("admitted", "requeued"):
            pending.add(event.request_id)
        elif event.kind in ("started", "expired"):
            sample(event.request_id, event.time_ms)
            pending.remove(event.request_id)
    for rid in pending:
        sample(rid, cutoff_ms)
    return peaks


def bench(scenario_id: str, n_seeds: int, estimate_bps: int, *, aging_ms: int | None = None) -> dict:
    signs = Counter()
    totals = {p: Counter() for p in ("fifo", "deadline")}
    paired_deltas = []
    queue_peaks = {policy: dict.fromkeys(TENANTS) for policy in totals}
    for seed in range(n_seeds):
        scenario = make_scenario(scenario_id, seed)
        if aging_ms is not None:
            scenario = replace(scenario, aging_ms=aging_ms)
        results = {}
        for policy in totals:
            events = run(scenario, policy, estimate_bps=estimate_bps)
            for tenant, age in peak_queued_age_by_tenant(scenario.requests, events, scenario.cutoff_ms).items():
                previous = queue_peaks[policy][tenant]
                if age is not None and (previous is None or age > previous):
                    queue_peaks[policy][tenant] = age
            data = snapshot(scenario.requests, events, scenario.cutoff_ms)
            metrics = data["metrics"]
            results[policy] = metrics["on_time"] / metrics["offered"]
            totals[policy].update({name: metrics[name] for name in (
                "offered", "on_time", "with_token", "rejected", "expired", "failed"
            )})
            for tenant, items in data["tenants"].items():
                totals[policy].update({f"{tenant}_{name}": items[name] for name in ("offered", "on_time")})
        delta = results["deadline"] - results["fifo"]
        paired_deltas.append(delta * 100)
        signs.update([("wins" if delta > 0 else "losses" if delta < 0 else "ties")])
    return {
        "scenario": scenario_id, "seed_range": [0, n_seeds - 1], "estimate_bps": estimate_bps,
        "aging_ms": scenario.aging_ms,
        "peak_queued_ingress_age_ms_by_policy_and_tenant": queue_peaks,
        "paired_wins_ties_losses": {key: signs[key] for key in ("wins", "ties", "losses")},
        "median_on_time_delta_percentage_points": round(median(paired_deltas), 3),
        "offered_population_totals": totals,
    }


def audit_tenant_gates(report, gates):
    """Evaluate an illustrative release gate against the deadline candidate only."""
    totals = report["offered_population_totals"]["deadline"]
    peaks = report["peak_queued_ingress_age_ms_by_policy_and_tenant"]["deadline"]
    outcomes = {}
    for tenant, (min_on_time_bps, max_queue_ms) in gates.items():
        offered = totals[f"{tenant}_offered"]
        on_time = totals[f"{tenant}_on_time"]
        peak = peaks[tenant]
        on_time_pass = offered > 0 and on_time * 10_000 >= min_on_time_bps * offered
        queue_pass = peak is not None and peak <= max_queue_ms
        outcomes[tenant] = {
            "offered": offered,
            "on_time": on_time,
            "min_on_time_bps": min_on_time_bps,
            "on_time_pass": on_time_pass,
            "peak_queued_ingress_age_ms": peak,
            "max_peak_queued_ingress_age_ms": max_queue_ms,
            "queue_age_pass": queue_pass,
        }
    return {
        "pass": all(x["on_time_pass"] and x["queue_age_pass"] for x in outcomes.values()),
        "tenants": outcomes,
    }


def parse_gate(value):
    try:
        tenant, minimum, maximum = value.split(":")
        minimum, maximum = int(minimum), int(maximum)
        if tenant not in TENANTS or not 0 <= minimum <= 10_000 or maximum < 0:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(
            "expected TENANT:MIN_ON_TIME_BPS:MAX_QUEUE_MS "
            "(a known tenant, 0–10000 bps, nonnegative ms)"
        ) from None
    return tenant, (minimum, maximum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("baseline", "burst", "worker_loss"), default="worker_loss")
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--estimate-bps", type=int, nargs="+", default=[7_000, 10_000, 13_000])
    parser.add_argument("--aging-ms", type=int, nargs="+",
                        help="Compare queue-aging thresholds at the same seeds (default: scenario setting)")
    parser.add_argument("--tenant-gate", action="append", type=parse_gate,
                        metavar="TENANT:MIN_ON_TIME_BPS:MAX_QUEUE_MS",
                        help="Set a deadline-policy gate once per tenant (illustrative, not a production SLO)")
    parser.add_argument("--require-pass", action="store_true",
                        help="Exit 1 if any selected report fails its tenant gate; still write JSON")
    args = parser.parse_args()
    gates = dict(args.tenant_gate or [])
    if args.tenant_gate and (len(args.tenant_gate) != len(TENANTS) or set(gates) != set(TENANTS)):
        parser.error("set exactly one --tenant-gate per tenant")
    if args.require_pass and not gates:
        parser.error("--require-pass requires --tenant-gate")
    if not 1 <= args.seeds <= 1000:
        parser.error("seeds must be 1 to 1000")
    if not all(1_000 <= x <= 30_000 for x in args.estimate_bps):
        parser.error("estimated prefill must be between 10% and 300% of actual")
    if args.aging_ms and min(args.aging_ms) < 0:
        parser.error("aging threshold must be nonnegative")
    reports = [
        bench(args.scenario, args.seeds, e, aging_ms=aging_ms)
        for e in args.estimate_bps for aging_ms in (args.aging_ms or [None])
    ]
    if gates:
        for report in reports:
            report["tenant_release_gate"] = audit_tenant_gates(report, gates)
    print(json.dumps(reports, indent=2))
    return int(args.require_pass and not all(r["tenant_release_gate"]["pass"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
