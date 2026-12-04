"""Compare validated unprofiled timings. Example: python3 compare.py cpu.json gpu1.json gpu4.json."""
import argparse
import json
import math
import statistics
from pathlib import Path

MATCH = ("paths", "seed", "steps", "spot", "strike", "rate", "volatility", "years",
         "precision", "timing_scope", "host_tag", "repeats", "warmups")


def validated(path):
    data = json.loads(path.read_text())
    def finite(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    if data["measurement"] != "timing" or not data["host_tag"]:
        raise ValueError(f"{path}: requires an explicit unprofiled timing run and host label")
    times = data["elapsed_seconds"]
    if (data["warmups"] < 1 or data["repeats"] < 3 or len(times) != data["repeats"] or
            not all(finite(t) and t > 0 for t in times)):
        raise ValueError(f"{path}: need a warm-up and at least three valid timed repetitions")
    for key in ("asian_price", "asian_se", "european_price", "european_se", "black_scholes"):
        if not finite(data[key]) or data[key] < 0:
            raise ValueError(f"{path}: invalid recorded {key}")
    if not data["european_within_five_se"] or not agrees(data["european_price"],data["black_scholes"],data["european_se"]):
        raise ValueError(f"{path}: European control failed")
    if data.get("cpu_asian_within_five_combined_se") is False:
        raise ValueError(f"{path}: recorded Asian cross-backend control failed")
    return data, statistics.median(times)


def agrees(left, right, se):
    return abs(left-right) <= 5.0*se + 1e-9*max(1.0,abs(left),abs(right))


def compare(paths):
    items = [validated(path) for path in paths]
    cpu, cpu_time = items[0]
    if cpu["backend"] != "cpu" or cpu["devices"] != 0: raise ValueError("first input must be CPU")
    rows = []
    seen = set()
    for path,(gpu,gpu_time) in zip(paths[1:],items[1:]):
        mismatch = [key for key in MATCH if cpu[key] != gpu[key]]
        if mismatch: raise ValueError(f"{path}: different conditions: {', '.join(mismatch)}")
        if gpu["backend"] != "cuda" or gpu["devices"] < 1 or gpu["devices"] in seen:
            raise ValueError(f"{path}: expected a distinct CUDA device count")
        if not agrees(gpu["asian_price"],cpu["asian_price"],math.hypot(cpu["asian_se"],gpu["asian_se"])):
            raise ValueError(f"{path}: Asian estimates differ by more than five combined standard errors")
        seen.add(gpu["devices"])
        rows.append({"gpus":gpu["devices"],"median_seconds":gpu_time,"speedup_vs_cpu":cpu_time/gpu_time})
    one = next((entry["median_seconds"] for entry in rows if entry["gpus"] == 1), None)
    if one is not None:
        gpu_one = next(data for data,_ in items[1:] if data["devices"] == 1)
        for (data,_),entry in zip(items[1:],rows):
            if not all(agrees(data[k],gpu_one[k],0) for k in ("asian_price","european_price")):
                raise ValueError("cross-device Philox means differ on the same global path IDs")
            entry["speedup_vs_one_gpu"] = one/entry["median_seconds"]
            entry["strong_scaling_efficiency"] = entry["speedup_vs_one_gpu"]/entry["gpus"]
    return {"host_tag":cpu["host_tag"],"cpu_median_seconds":cpu_time,"cpu_openmp_max_threads":cpu["openmp_max_threads"],
            "gpu_runs":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu",type=Path)
    parser.add_argument("gpu",type=Path,nargs="+")
    args = parser.parse_args()
    try:
        print(json.dumps(compare([args.cpu]+args.gpu), indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(2, f"Comparison unavailable: {error}\n")
