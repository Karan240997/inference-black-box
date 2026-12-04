"""Recompute the launch study and check source, prices and balanced trial ordering (no GPU needed)."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
WIDTHS = (128, 256, 512)


def verify(data, parent):
    hashes = {"gpu.cu": data["pricer_source_sha256"], **{"profile/" + k: v for k, v in data["source_file_sha256"].items()}}
    for path in ("gpu.cu", "profile/run_profile.py", "profile/launch_probe.cu"):
        if hashlib.sha256((parent / path).read_bytes()).hexdigest() != hashes[path]:
            raise ValueError(f"recorded source hash differs for {path}")
    observations = data["observations"]
    device, = [r for r in observations if r["type"] == "device"]
    if (device["paths"],device["steps"],device["seed"]) != (4194304,252,616):
        raise ValueError("unexpected workload")
    configs = {r["threads"]:r for r in observations if r["type"]=="config"}
    if set(configs) != set(WIDTHS):
        raise ValueError("missing or unexpected block sizes")
    rounds = [[] for _ in range(12)]
    prices = []
    ms = {t:[] for t in WIDTHS}
    for row in observations:
        if row["type"] == "trial":
            if not (0 <= row["round"] < len(rounds) and row["threads"] in WIDTHS):
                raise ValueError("unexpected launch trial")
            if not (math.isfinite(row["kernel_ms"]) and row["kernel_ms"]>0):
                raise ValueError("invalid CUDA event time")
            rounds[row["round"]].append(row["threads"])
            ms[row["threads"]].append(row["kernel_ms"])
            prices.append((row["asian_price"],row["european_price"]))
    orders = Counter(tuple(order) for order in rounds)
    if len(orders) != 6 or set(orders.values()) != {2} or any(sorted(o)!=list(WIDTHS) for o in orders):
        raise ValueError("unbalanced or missing launch sequence")
    european_control = 9.41340338385  # Black–Scholes call for the configured contract.
    for asian, european in prices:
        if not 0 <= asian <= european or abs(european - european_control) > 0.04:
            raise ValueError("price failed the fixed-seed control")
    if any(max(values)-min(values) > 1e-9 for values in zip(*prices)):
        raise ValueError("prices differed across launch widths")
    summary = {}
    for t in WIDTHS:
        c = configs[t]
        if c["grid_blocks"]*t != device["sm_count"]*2048 or c["static_shared_bytes"] != t*32:
            raise ValueError("unequal thread count or unexpected shared memory")
        resident_threads = t*c["max_resident_blocks_per_sm"]
        if not 0 < resident_threads <= device["max_threads_per_sm"]:
            raise ValueError("invalid CUDA occupancy estimate")
        if "nsight_compute_calculator" in c and c["nsight_compute_calculator"]["allocated_blocks"] != c["max_resident_blocks_per_sm"]:
            raise ValueError("Nsight and CUDA disagree on resident block count; investigate before comparing")
        summary[t] = {"kernel_ms_median":median(ms[t]),"kernel_ms_min":min(ms[t]),"kernel_ms_max":max(ms[t]),
                      "theoretical_occupancy_pct":100.0*resident_threads/device["max_threads_per_sm"],
                      "registers":c["registers_per_thread"],"static_shared_bytes":c["static_shared_bytes"],
                      "resident_blocks_per_sm":c["max_resident_blocks_per_sm"]}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",nargs="?",type=Path,default=ROOT/"launch-results.json")
    parser.add_argument("--pricer-dir",type=Path,default=ROOT.parent)
    opts=parser.parse_args()
    print(json.dumps(verify(json.loads(opts.results.read_text()),opts.pricer_dir),indent=2))
