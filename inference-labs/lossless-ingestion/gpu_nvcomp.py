"""Compare native nvCOMP LZ4 with the same codec after the published CUDA transform."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


def fixture(rows, kind):
    # RandomState's legacy MT19937 produces the identical words as std::mt19937(616).
    words = np.random.RandomState(616).randint(0, 2**32, (rows, 8), dtype=np.uint32)
    if kind == "counters":
        fields = np.arange(8, dtype=np.uint32)
        words &= (1 << (fields % 4)) - 1
        words += fields + 1
        words[0] += np.array([10000, 0, 41, 0, 9022, 17, 321, 0], dtype=np.uint32)
        np.cumsum(words, dtype=np.uint32, axis=0, out=words)
    return words


def restore_planes(xp, data, rows):
    # Reverse the plane layout, then integrate each field with uint32 wraparound.
    lanes = data.reshape(8, 4, rows).transpose(2, 0, 1).copy()
    deltas = lanes.reshape(-1).view(xp.uint32).reshape(rows, 8)
    return xp.cumsum(deltas, axis=0, dtype=xp.uint32)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4194304, help="rows per dataset, eight uint32 fields per row")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--peak-hbm-gb-s", type=float, help="published decimal GB/s for this exact model")
    parser.add_argument("--output", type=Path, default=Path("gpu-results.json"))
    args = parser.parse_args()
    if not 0 < args.rows <= (2**32-1)//32:
        parser.error("rows must be positive and fit the kernel's 32-bit byte offsets")
    if args.warmups < 1 or args.repeats < 1:
        parser.error("positive warm-up and repeat counts required")
    if args.peak_hbm_gb_s is not None and not 0 < args.peak_hbm_gb_s < float("inf"):
        parser.error("peak bandwidth must be finite and positive")
    return args


def measure_dataset(cp, nvcomp, kernel, stream, args, kind):
    cpu_words = fixture(args.rows, kind)
    digest = hashlib.sha256(memoryview(cpu_words)).hexdigest()
    gpu_words = cp.asarray(cpu_words)
    raw = gpu_words.view(cp.uint8).reshape(-1)
    byte_count = raw.nbytes
    planes = cp.empty_like(raw)
    copied = cp.empty_like(raw)
    codec = nvcomp.Codec(algorithm="LZ4", cuda_stream=stream.ptr)
    block = (32, 8, 1)
    grid = ((args.rows + 31)//32, 1, 1)

    def transform():
        kernel(grid, block, (gpu_words, planes, np.uint32(args.rows)), stream=stream)

    def copy_rows():
        cp.copyto(copied, raw)

    def kernel_ms(operation):
        first, last = cp.cuda.Event(), cp.cuda.Event()
        first.record(stream)
        operation()
        last.record(stream)
        last.synchronize()
        return cp.cuda.get_elapsed_time(first, last)

    # Make sure the shared kernel and the independent GPU inverse agree before timing.
    transform()
    if not cp.array_equal(restore_planes(cp, planes, args.rows), gpu_words).item():
        raise RuntimeError("preflight CUDA transform/inverse check failed")
    stream.synchronize()
    sampled = []
    for iteration in range(args.warmups + args.repeats):
        # Counterbalance the two encoders and the two bandwidth probes by order.
        order = ("row_lz4", "delta_planes_lz4")
        probes = (("transform", transform), ("device_copy", copy_rows))
        if iteration % 2:
            probes = probes[::-1]
            order = order[::-1]
        probe_ms = {name: kernel_ms(op) for name, op in probes}
        observations = {}
        for method in order:
            start = perf_counter_ns()
            if method == "delta_planes_lz4":
                transform()
                source = planes
            else:
                source = raw
            encoded = codec.encode(nvcomp.as_array(source, cuda_stream=stream.ptr))
            stream.synchronize()
            # The returned CUDA array shape describes encoded bytes, not reserved capacity.
            interface = encoded.__cuda_array_interface__
            stored = int(np.prod(interface["shape"])) * np.dtype(interface["typestr"]).itemsize
            encode_ms = (perf_counter_ns() - start) / 1e6
            start = perf_counter_ns()
            decoded = codec.decode(encoded)
            decoded_bytes = cp.asarray(decoded).view(cp.uint8).reshape(-1)
            if method == "delta_planes_lz4":
                restored = restore_planes(cp, decoded_bytes, args.rows)
            else:
                restored = decoded_bytes.view(cp.uint32).reshape(args.rows, 8)
            stream.synchronize()
            decode_ms = (perf_counter_ns() - start) / 1e6
            if not cp.array_equal(restored, gpu_words).item():
                raise RuntimeError(f"round-trip mismatch for {kind}/{method}")
            observations[method] = {"encode_ms": encode_ms, "decode_ms": decode_ms, "stored_bytes": stored}
            del restored, decoded_bytes, decoded, encoded
        if iteration >= args.warmups:
            sampled.append({"probe_ms": probe_ms, "encode_order": order, "codecs": observations})
    summary = {}
    for name in ("row_lz4", "delta_planes_lz4"):
        obs = [row["codecs"][name] for row in sampled]
        lengths = {o["stored_bytes"] for o in obs}
        if len(lengths) != 1:
            raise RuntimeError(f"encoded buffer length varied for {name}")
        stored = lengths.pop()
        summary[name] = {"ratio": byte_count / stored, "stored_bytes": stored,
                         "encode_input_GB_s": byte_count / (median(o["encode_ms"] for o in obs) * 1e6),
                         "decode_output_GB_s": byte_count / (median(o["decode_ms"] for o in obs) * 1e6)}
    for name in ("transform", "device_copy"):
        ms = median(row["probe_ms"][name] for row in sampled)
        gb_s = 2 * byte_count / (ms * 1e6)
        summary[name] = {"median_ms": ms, "logical_read_write_GB_s": gb_s}
        if args.peak_hbm_gb_s is not None:
            summary[name]["logical_percent_of_spec_peak"] = 100 * gb_s / args.peak_hbm_gb_s
    return {"raw_bytes": byte_count, "fixture_sha256": digest, "trials": sampled, "summary": summary}


def main():
    args = arguments()
    import cupy as cp
    from nvidia import nvcomp
    kernel_path = Path(__file__).with_name("delta_planes_kernel.cuh")
    source = kernel_path.read_bytes()
    kernel = cp.RawKernel(source.decode(), "delta_planes", options=("-std=c++17",))
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    cuda_major = cp.cuda.runtime.runtimeGetVersion()//1000
    stream = cp.cuda.Stream(non_blocking=True)
    result = {"schema": 1, "gpu": props["name"].decode(), "sm": device.compute_capability,
              "l2_bytes": props["l2CacheSize"], "device_memory_bytes": props["totalGlobalMem"],
              "cuda_driver": cp.cuda.runtime.driverGetVersion(), "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
              "cupy": cp.__version__, "nvcomp": importlib.metadata.version(f"nvidia-nvcomp-cu{cuda_major}"),
              "numpy": np.__version__, "python": platform.python_version(), "rows": args.rows,
              "seed": 616, "repeats": args.repeats, "warmups": args.warmups,
              "kernel_sha256": hashlib.sha256(source).hexdigest(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "peak_hbm_GB_s": args.peak_hbm_gb_s, "datasets": {}}
    with stream:
        for kind in ("counters", "random"):
            result["datasets"][kind] = measure_dataset(cp, nvcomp, kernel, stream, args, kind)
    # Only publish a complete run with all per-trial equality checks passed.
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: d["summary"] for k, d in result["datasets"].items()}, indent=2))


if __name__ == "__main__":
    main()
