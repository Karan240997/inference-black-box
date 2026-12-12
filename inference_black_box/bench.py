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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("baseline", "burst", "worker_loss"), default="worker_loss")
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--estimate-bps", type=int, nargs="+", default=[7_000, 10_000, 13_000])
    parser.add_argument("--aging-ms", type=int, nargs="+",
                        help="Compare queue-aging thresholds at the same seeds (default: scenario setting)")
    args = parser.parse_args()
    if not 1 <= args.seeds <= 1000:
        parser.error("seeds must be 1 to 1000")
    if not all(1_000 <= x <= 30_000 for x in args.estimate_bps):
        parser.error("estimated prefill must be between 10% and 300% of actual")
    if args.aging_ms and min(args.aging_ms) < 0:
        parser.error("aging threshold must be nonnegative")
    print(json.dumps([
        bench(args.scenario, args.seeds, e, aging_ms=aging_ms)
        for e in args.estimate_bps for aging_ms in (args.aging_ms or [None])
    ], indent=2))


if __name__ == "__main__":
    main()
