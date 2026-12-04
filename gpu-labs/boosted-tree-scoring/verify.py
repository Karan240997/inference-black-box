"""Check result provenance and recalculate every batch's summary from raw timings."""
import argparse
import math
from collections import Counter
from pathlib import Path
import json

from score import ATOL, BATCHES, DEPTH, FEATURES, METHODS, REPEATS, RTOL, THREADS, TREES, WARMUPS, digest, scenarios, summary


def verify(result_path):
    d = json.loads(result_path.read_text())
    for key, val in {"schema":1, "training_rows":49152, "train_seed":830, "holdout_seed":831, "rounds":TREES,
                     "max_depth":DEPTH, "features":list(FEATURES), "warmups":WARMUPS, "repeats":REPEATS,
                     "prediction_atol_bp":ATOL, "prediction_rtol":RTOL}.items():
        if d[key] != val:
            raise ValueError(f"Unexpected metadata for {key}")
    if d["environment"]["cpu_threads"] != THREADS or not d["environment"]["gpu"]:
        raise ValueError("Missing device, or changed CPU thread count")
    if [r["rows"] for r in d["batches"]] != list(BATCHES):
        raise ValueError("Unexpected benchmark sizes")
    if d["source_sha256"] != digest(Path(__file__).with_name("score.py").read_bytes()):
        raise ValueError("Source digest mismatch")
    x, _ = scenarios(BATCHES[-1], seed=831)
    if d["holdout_matrix_sha256"] != digest(memoryview(x)):
        raise ValueError("Input digest mismatch")
    if not math.isfinite(d["holdout_mae_bp_of_par"]) or d["holdout_mae_bp_of_par"] < 0:
        raise ValueError("Invalid held-out error")
    if len(d["model_sha256"]) != 64 or any(c not in "abcdef0123456789" for c in d["model_sha256"]):
        raise ValueError("Invalid model hash")
    for row in d["batches"]:
        trials = row["trials"]
        if len(trials) != REPEATS or summary(trials) != row["median_us"]:
            raise ValueError("Unexpected trial count or inconsistent medians")
        orders = Counter(tuple(t["order"]) for t in trials)
        rotations = [METHODS[i:]+METHODS[:i] for i in range(3)]
        if orders != Counter({rot:REPEATS//3 for rot in rotations}):
            raise ValueError("Unbalanced order")
        if any(set(t["time_us"]) != set(METHODS) or
               any(not math.isfinite(us) or us <= 0 for us in t["time_us"].values()) for t in trials):
            raise ValueError("Invalid timing")
        if set(row["max_abs_error_bp_vs_cpu"]) != set(METHODS[1:]) or any(
           not math.isfinite(err) or err < 0 for err in row["max_abs_error_bp_vs_cpu"].values()):
            raise ValueError("Invalid parity summary")
    print(f"Verified model metadata, source/input digests and {len(BATCHES)*3*REPEATS} timed calls.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json_path", type=Path)
    verify(ap.parse_args().json_path)
