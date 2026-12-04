"""Time the same XGBoost ensemble scoring synthetic zero-coupon bond shocks."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

BATCHES = (1, 256, 8192, 65536)
METHODS = ("cpu", "gpu_resident", "gpu_host_roundtrip")
WARMUPS = 4
REPEATS = 15
THREADS = 4
FEATURES = ("tenor_years", "base_rate_bp", "base_spread_bp", "rate_shock_bp", "spread_shock_bp")
TREES = 96
DEPTH = 4
ATOL = 0.001
RTOL = 1e-6


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scenarios(count, seed):
    rng = np.random.default_rng(seed)
    low = np.array([0.25, 50., 50., -120., -45.])
    high = np.array([15., 700., 850., 260., 400.])
    x = rng.uniform(low, high, size=(count, len(low))).astype(np.float32)
    years, rate, spread, dr, ds = x.astype(np.float64).T
    # Loss in bp of par from two continuously compounded zero-coupon prices.
    y = -10000 * np.exp(-(rate + spread) * years / 10000) * np.expm1(-(dr + ds) * years / 10000)
    return x, y.astype(np.float32)


def train():
    import xgboost as xgb
    x, y = scenarios(49152, seed=830)
    model = xgb.train({"objective": "reg:squarederror", "tree_method": "hist", "device": "cpu",
                       "max_depth": DEPTH, "eta": 0.14, "max_bin": 128, "seed": 830, "nthread": THREADS},
                      xgb.DMatrix(x, label=y, nthread=THREADS), num_boost_round=TREES)
    return model.save_raw(raw_format="ubj")


def load_booster(model, device):
    import xgboost as xgb
    b = xgb.Booster(model_file=model)
    b.set_param({"nthread": THREADS, "device": device})
    configured = json.loads(b.save_config())["learner"]["generic_param"]["device"]
    if str(configured) != device:
        raise RuntimeError(f"Requested {device}, but XGBoost selected {configured}")
    if b.num_boosted_rounds() != TREES:
        raise RuntimeError("Unexpected tree count")
    return b


def summary(trials):
    return {m: median(t["time_us"][m] for t in trials) for m in METHODS}


def compare(cp, cpu, gpu, x):
    stream_sync = cp.cuda.runtime.deviceSynchronize
    device_x = cp.asarray(x)
    stream_sync()

    def gpu_resident():
        return gpu.inplace_predict(device_x)

    def gpu_host_roundtrip():
        return cp.asnumpy(gpu.inplace_predict(cp.asarray(x)))

    def cpu_score():
        return cpu.inplace_predict(x)

    operations = (cpu_score, gpu_resident, gpu_host_roundtrip)
    expected = cpu_score()
    deltas = {}
    for name, f in zip(METHODS[1:], operations[1:]):
        predicted = f()
        stream_sync()
        if name == "gpu_resident" and not isinstance(predicted, cp.ndarray):
            raise TypeError("GPU prediction was not device-resident")
        values = cp.asnumpy(predicted)
        np.testing.assert_allclose(values, expected, atol=ATOL, rtol=RTOL)
        deltas[name] = float(np.abs(values - expected).max())
    trials = []
    # Rotate which method runs first; every method occupies every position five times.
    for iteration in range(-WARMUPS, REPEATS):
        order = tuple((iteration + k) % 3 for k in range(3))
        elapsed = {}
        for i in order:
            if i:
                stream_sync()
            start = perf_counter_ns()
            output = operations[i]()
            if i:
                stream_sync()
            elapsed[METHODS[i]] = (perf_counter_ns() - start) / 1000
            del output
        if iteration >= 0:
            trials.append({"order": [METHODS[i] for i in order], "time_us": elapsed})
    return {"rows": len(x), "max_abs_error_bp_vs_cpu": deltas, "trials": trials,
            "median_us": summary(trials)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tree-results.json"))
    parser.add_argument("--cpu-check", action="store_true", help="Train, reload and validate the CPU model only")
    args = parser.parse_args()
    import xgboost as xgb
    model = train()
    cpu = load_booster(model, "cpu")
    x, truth = scenarios(BATCHES[-1], seed=831)
    expected = cpu.inplace_predict(x)
    if expected.shape != truth.shape or not np.isfinite(expected).all():
        raise ValueError("Invalid CPU predictions")
    mae = float(np.mean(np.abs(expected - truth), dtype=np.float64))
    if args.cpu_check:
        print(f"CPU training, serialization and held-out inference passed: {len(expected)} rows, {mae:.3f} bp MAE")
        return

    import cupy as cp
    gpu = load_booster(model, "cuda:0")
    gpu_props = cp.cuda.runtime.getDeviceProperties(0)
    info = Path("/proc/cpuinfo").read_text().splitlines()
    processor = next((s.split(":",1)[1].strip() for s in info if s.startswith("model name")),platform.machine())
    meta = {"cpu_model": processor, "cpu_threads": THREADS, "allowed_logical_cpus": len(os.sched_getaffinity(0)),
            "gpu": gpu_props["name"].decode(), "sm": cp.cuda.Device().compute_capability,
            "cupy": cp.__version__, "xgboost": xgb.__version__, "numpy": np.__version__,
            "cuda_driver": cp.cuda.runtime.driverGetVersion(), "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "python": platform.python_version()}
    results = {"schema":1, "training_rows":49152, "train_seed":830, "holdout_seed":831, "rounds":TREES,
               "max_depth":DEPTH,"features":FEATURES, "warmups":WARMUPS, "repeats":REPEATS,
               "prediction_atol_bp":ATOL, "prediction_rtol":RTOL, "holdout_mae_bp_of_par":mae,
               "model_sha256":digest(model), "holdout_matrix_sha256":digest(memoryview(x)),
               "source_sha256": digest(Path(__file__).read_bytes()), "environment":meta,
               "batches":[compare(cp,cpu,gpu,x[:n]) for n in BATCHES]}
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for row in results["batches"]:
        print(row["rows"],row["median_us"])


if __name__ == "__main__":
    main()
