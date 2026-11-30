"""Run paired simulations to test fixed prefill-estimator bias, not hardware speed."""

import argparse
import json
from collections import Counter
from statistics import median
from .replay import make_scenario, run, snapshot


def bench(scenario_id: str, n_seeds: int, estimate_bps: int) -> dict:
    signs = Counter()
    totals = {p: Counter() for p in ("fifo", "deadline")}
    paired_deltas = []
    for seed in range(n_seeds):
        scenario = make_scenario(scenario_id, seed)
        results = {}
        for policy in totals:
            events = run(scenario, policy, estimate_bps=estimate_bps)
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
        "paired_wins_ties_losses": {key: signs[key] for key in ("wins", "ties", "losses")},
        "median_on_time_delta_percentage_points": round(median(paired_deltas), 3),
        "offered_population_totals": totals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("baseline", "burst", "worker_loss"), default="worker_loss")
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--estimate-bps", type=int, nargs="+", default=[7_000, 10_000, 13_000])
    args = parser.parse_args()
    if not 1 <= args.seeds <= 1000:
        parser.error("seeds must be 1 to 1000")
    if not all(1_000 <= x <= 30_000 for x in args.estimate_bps):
        parser.error("estimated prefill must be between 10% and 300% of actual")
    print(json.dumps([bench(args.scenario, args.seeds, e) for e in args.estimate_bps], indent=2))


if __name__ == "__main__":
    main()
