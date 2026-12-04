"""Verify source hashes, reported medians and finite numerical residuals on any CPU."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def validate(data):
    if data["schema"] != 1 or (data["kernel_inputs"], data["accumulation_and_output"]) != ("FP16", "FP32"):
        raise ValueError("Unexpected protocol")
    for name in ("benchmark.py", "tile_pnl.py", "reference.py"):
        if data["source_sha256"][name] != hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest():
            raise ValueError(f"Source mismatch for {name}")
    shapes = [case["shape_m_k_n"] for case in data["cases"]]
    if shapes != [[17,9,5],[257,35,67],[4096,128,256]]:
        raise ValueError("Missing shape or unexpected case order")
    if not 0 <= data["covariance_check"]["relative_frobenius_error"] < .03:
        raise ValueError("Population covariance check failed")
    for case in data["cases"]:
        samples = case["trials_ms_per_launch"]
        if len(samples) != 20 or case["inner_launches"] != 10:
            raise ValueError("Unexpected sample count")
        for name in ("cutile", "cublas"):
            times = [s[name] for s in samples]
            if not all(t>0 and math.isfinite(t) for t in times):
                raise ValueError(f"Invalid duration for {name}")
            if not math.isclose(statistics.median(times), case["median_ms_per_launch"][name], rel_tol=1e-12):
                raise ValueError(f"Incorrect median for {name}")
            errors = case["numerical_checks"][name]
            if not all(x>=0 and math.isfinite(x) for x in errors.values()):
                raise ValueError(f"Invalid numerical residual for {name}")
            if errors["fp64_same_operands_relative_frobenius"] > 5e-4:
                raise ValueError(f"Relative to identical inputs, large GEMM residual for {name}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    report=json.loads(parser.parse_args().report.read_text())
    validate(report)
    print("Verified source digests, 3 shapes, 120 method timings, medians and residuals.")
