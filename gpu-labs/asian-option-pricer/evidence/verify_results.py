"""Recompute the published summaries with Python 3. Optionally verify measured source hashes."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timing_median(samples, expected_count):
    require(len(samples) == expected_count, "unexpected number of timing samples")
    require(all(math.isfinite(s) and s > 0 for s in samples), "invalid timing")
    return statistics.median(samples)


def verify(data):
    matched = data["matched_protocol"]
    require(matched["warmups_per_backend"] == 1 and matched["timed_per_backend"] == 3, "matched protocol")
    short = {name: timing_median(times, 3) for name, times in matched["wall_seconds"].items()}
    repeat = data["gpu_order_repeat"]
    blocks = repeat["blocks"]
    require([b["gpus"] for b in blocks] == [1, 2, 2, 1], "unexpected GPU block order")
    require(repeat["warmups_per_block"] == 10 and repeat["timed_per_block"] == 11, "block protocol")
    medians = [timing_median(b["wall_seconds"], 11) for b in blocks]
    one = statistics.median([medians[0], medians[3]])
    two = statistics.median([medians[1], medians[2]])

    inst = data["instrumented_single_gpu"]
    require(inst["discarded_warmup_kernel_ms"] > 0, "missing separate warm-up")
    kernel = [s["kernel_ms"] for s in inst["pairs"]]
    wall = [1000 * s["wall_s"] for s in inst["pairs"]]
    kernel_ms = timing_median(kernel, 7)
    wall_ms = timing_median(wall, 7)
    fractions = [k / w for k, w in zip(kernel, wall)]
    require(all(0 < f <= 1 for f in fractions), "kernel exceeds paired pricing-call duration")

    controls = data["pricing_controls"]
    for device in ("cpu", "one_gpu", "two_gpus"):
        checks = controls["self_checks"][device]
        for key in ("zero_volatility", "one_step_asian_equals_european", "european_within_five_standard_errors"):
            require(checks[key] is True, f"{device} failed {key}")
    cpu = controls["estimates"]["cpu_4_and_16_threads"]
    gpu = controls["estimates"]["one_and_two_gpus"]
    workload = data["workload"]
    spot, strike = workload["spot"], workload["strike"]
    rate, vol, years = workload["rate"], workload["volatility"], workload["years"]
    vol_t = vol * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + vol * vol / 2) * years) / vol_t
    normal = statistics.NormalDist().cdf
    analytic = spot * normal(d1) - strike * math.exp(-rate * years) * normal(d1 - vol_t)
    for estimates in (cpu, gpu):
        require(estimates["european_within_five_se"] is True, "failed European control")
        require(math.isclose(estimates["black_scholes"], analytic, abs_tol=1e-10), "analytic price mismatch")
        require(abs(estimates["european_price"] - analytic) <= 5 * estimates["european_se"], "European estimate")
    joint_se = math.hypot(cpu["asian_se"], gpu["asian_se"])
    asian_z = abs(cpu["asian_price"] - gpu["asian_price"]) / joint_se
    require(asian_z <= 5, "CPU/GPU Asian estimates exceed five combined SE")

    return {
        "path_steps": workload["steps"] * workload["paths"],
        "matched_median_wall_s": short,
        "matched_speedup_over_cpu16": {key: short["cpu_16_threads"] / short[key] for key in ("one_gpu", "two_gpus")},
        "abba_block_medians_ms": [1000 * v for v in medians],
        "abba_representative_ms": {"one_gpu": 1000 * one, "two_gpus": 1000 * two},
        "abba_adjacent_pair_speedups": [medians[0] / medians[1], medians[3] / medians[2]],
        "abba_two_gpu_speedup": one / two,
        "abba_two_gpu_efficiency": one / (two * 2),
        "instrumented_kernel_median_ms": kernel_ms,
        "instrumented_host_call_median_ms": wall_ms,
        "instrumented_median_of_paired_kernel_fractions": statistics.median(fractions),
        "asian_cpu_gpu_difference_in_combined_se": asian_z,
        "nsys_smaller_workload_kernel_ms": data["profilers"]["nsight_systems"]["kernel_total_ns"] / 1_000_000,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Directory containing the four original source files")
    args = parser.parse_args()
    try:
        fixture = json.loads(Path(__file__).with_name("a100-results.json").read_text())
        if args.source_dir:
            for name, digest in fixture["source_sha256"].items():
                actual = hashlib.sha256((args.source_dir / name).read_bytes()).hexdigest()
                require(actual == digest, f"source differs from the measured version: {name}")
        print(json.dumps(verify(fixture), indent=2, allow_nan=False))
    except (KeyError, OSError, ValueError, ZeroDivisionError) as error:
        parser.exit(1, f"verification failed: {error}\n")
