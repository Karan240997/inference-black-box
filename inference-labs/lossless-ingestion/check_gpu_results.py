"""Verify the recorded inputs and recompute the GPU report with only Python and NumPy."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from gpu_nvcomp import fixture


HERE = Path(__file__).resolve().parent
METHODS = ("row_lz4", "delta_planes_lz4")
PROBES = ("transform", "device_copy")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def positive(number, field):
    require(type(number) in (int, float) and math.isfinite(number) and number > 0,
            f"{field} must be positive and finite")
    return number


def compare(stored, derived, context):
    for field, reference in derived.items():
        require(field in stored and math.isclose(positive(stored[field], field), reference, rel_tol=1e-9),
                f"{context}: {field} differs from recorded trials")


def verify(report):
    require(report["schema"] == 1 and report["seed"] == 616, "unexpected schema or generator seed")
    for key in ("gpu", "sm", "cupy", "nvcomp", "numpy", "python"):
        require(isinstance(report[key], str) and report[key].strip(), f"missing {key}")
    for key in ("cuda_driver", "cuda_runtime", "l2_bytes", "device_memory_bytes", "rows", "repeats", "warmups"):
        require(type(report[key]) is int and report[key] > 0, f"invalid {key}")
    require(32 * report["rows"] <= 2**32 - 1, "row count exceeds the CUDA kernel offset range")
    for file, key in (("delta_planes_kernel.cuh", "kernel_sha256"), ("gpu_nvcomp.py", "runner_sha256")):
        require(hashlib.sha256((HERE / file).read_bytes()).hexdigest() == report[key],
                f"source digest mismatch: {file}")
    require(set(report["datasets"]) == {"counters", "random"}, "both datasets required")
    peak = report["peak_hbm_GB_s"]
    if peak is not None:
        positive(peak, "peak_hbm_GB_s")
    for name, data in report["datasets"].items():
        size = 32 * report["rows"]
        require(data["raw_bytes"] == size, f"{name}: incorrect raw size")
        digest = hashlib.sha256(memoryview(fixture(report["rows"], name))).hexdigest()
        require(digest == data["fixture_sha256"], f"{name}: fixture digest mismatch")
        trials, summary = data["trials"], data["summary"]
        require(len(trials) == report["repeats"], f"{name}: incorrect trial count")
        require(set(summary) == set(METHODS + PROBES), f"{name}: incomplete summary")
        for index, trial in enumerate(trials, report["warmups"]):
            order = METHODS if index % 2 == 0 else METHODS[::-1]
            require(tuple(trial["encode_order"]) == order, f"{name}: expected alternating trial order")
            require(set(trial["codecs"]) == set(METHODS) and set(trial["probe_ms"]) == set(PROBES),
                    f"{name}: incomplete trial")
        for mode in METHODS:
            observations = [trial["codecs"][mode] for trial in trials]
            stored = observations[0]["stored_bytes"]
            require(type(stored) is int and stored > 0 and all(row["stored_bytes"] == stored for row in observations),
                    f"{name}/{mode}: inconsistent encoded lengths")
            def throughput(time_key):
                middle_ms = median(positive(row[time_key], time_key) for row in observations)
                return size / (middle_ms * 1e6)
            compare(summary[mode], {"ratio": size / stored, "stored_bytes": stored,
                                    "encode_input_GB_s": throughput("encode_ms"),
                                    "decode_output_GB_s": throughput("decode_ms")}, f"{name}/{mode}")
        for probe in PROBES:
            middle_ms = median(positive(trial["probe_ms"][probe], probe) for trial in trials)
            logical = 2 * size / (middle_ms * 1e6)
            metrics = {"median_ms": middle_ms, "logical_read_write_GB_s": logical}
            if peak is not None:
                metrics["logical_percent_of_spec_peak"] = 100 * logical / peak
            compare(summary[probe], metrics, f"{name}/{probe}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    try:
        report = json.loads(args.results.read_text())
        verify(report)
    except (KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Invalid GPU results: {exc}\n")
    print(f"Verified two datasets × {report['repeats']} trials, all stored sizes, rates and source digests.")
