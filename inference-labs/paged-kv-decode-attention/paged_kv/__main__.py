"""Run the CPU correctness check or a paired CUDA microbenchmark."""

import argparse
import json
import math
import platform

import numpy as np

from .reference import (
    SUPPORTED_HEAD_DIMS,
    SUPPORTED_PAGE_SIZES,
    build_plan,
    fixture,
    materialized_reference,
    split_reference,
)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:DEVICE")
    parser.add_argument("--backend", choices=("auto", "triton", "torch"), default="auto")
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--query-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, choices=SUPPORTED_HEAD_DIMS, default=64)
    parser.add_argument("--page-size", type=int, choices=SUPPORTED_PAGE_SIZES, default=16)
    parser.add_argument("--length", type=int, default=259, help="longest sequence in the batch")
    parser.add_argument("--pages-per-split", type=int)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--compare-sdpa", action="store_true", help="time paged gather + PyTorch SDPA on CUDA")
    parser.add_argument("--peak-gbps", type=float, help="device's advertised peak bandwidth in decimal GB/s")
    args = parser.parse_args()
    if args.peak_gbps is not None and (not math.isfinite(args.peak_gbps) or args.peak_gbps <= 0):
        parser.error("peak bandwidth must be positive and finite")
    if args.device == "cpu" and (args.compare_sdpa or args.peak_gbps is not None):
        parser.error("CUDA is required for comparative timing and effective bandwidth")
    if args.batch < 1 or args.query_heads < 1 or args.kv_heads < 1:
        parser.error("batch, query heads and KV heads must be positive")
    if args.query_heads % args.kv_heads:
        parser.error("query heads must be divisible by KV heads")
    if not 0 <= args.length <= args.page_size * 32 * 128:
        parser.error("length exceeds the supported split layout")
    if args.warmup < 1 or args.iterations < 1:
        parser.error("warmup and iterations must be positive")
    if args.device == "cpu" and args.backend != "auto":
        parser.error("CPU mode runs both NumPy implementations")
    return args


def run_cpu(query, key, value, plan):
    oracle = materialized_reference(query, key, value, plan)
    actual = split_reference(query, key, value, plan)
    np.testing.assert_allclose(actual, oracle, atol=1e-12, rtol=1e-12)
    return {
        "validation": "NumPy float64 split/reference parity passed",
        "max_abs_error": float(np.max(np.abs(actual - oracle))),
        "numpy_version": np.__version__,
    }


def timing_summary(samples):
    p50, p95 = np.percentile(samples, (50, 95))
    return {"p50_ms": float(p50), "p95_ms": float(p95), "samples_ms": samples}


def logical_kv_bytes(plan, element_size):
    """Count live K and V per request once, including a prefix shared between requests."""
    return 2 * int(plan.lengths.sum()) * plan.kv_heads * plan.head_dim * element_size


def bandwidth_summary(samples, byte_count, peak_gbps):
    timing = timing_summary(samples)
    elapsed_ms = timing["p50_ms"]
    gbps = byte_count / (elapsed_ms * 1e6) if elapsed_ms > 0 else None
    timing["logical_kv_gbps_at_p50"] = gbps
    if peak_gbps is not None:
        timing["logical_kv_pct_of_peak"] = 100 * gbps / peak_gbps if gbps is not None else None
    return timing


def run_cuda(args, query, key, value, table, lengths):
    import torch

    from .runtime import bind, resolve_attention, torch_materialized, torch_sdpa

    if not torch.cuda.is_available():
        raise SystemExit("CUDA benchmarking requires a CUDA-enabled PyTorch installation and a device.")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("GPU benchmarking supports cuda or cuda:DEVICE.")
    properties = torch.cuda.get_device_properties(device)
    dtype = getattr(torch, args.dtype)
    plan = build_plan(
        table, lengths, key.shape, query.shape,
        pages_per_split=args.pages_per_split,
        sm_count=properties.multi_processor_count,
    )
    q, k, v = (torch.from_numpy(tensor).to(device=device, dtype=dtype) for tensor in (query, key, value))
    bound = bind(plan, device)
    implementation, backend, reason = resolve_attention(q, k, v, bound, args.backend)
    implementations = {"torch_materialized": torch_materialized}
    if args.compare_sdpa:
        implementations["torch_gather_sdpa"] = torch_sdpa
    if backend == "triton":
        implementations["triton_split_kv"] = implementation

    # Account for input quantization before judging the implementation.
    oracle = materialized_reference(
        *(tensor.float().cpu().numpy() for tensor in (q, k, v)), plan,
    )
    expected = torch.from_numpy(oracle).to(device=device, dtype=torch.float32)
    tolerance = 0.002 if args.dtype == "float16" else 0.01
    max_abs_errors = {}
    with torch.cuda.device(device), torch.inference_mode():
        for name, operation in implementations.items():
            result = operation(q, k, v, bound).float()
            torch.testing.assert_close(result, expected, atol=tolerance, rtol=tolerance)
            max_abs_errors[name] = (result - expected).abs().max().item()
            for _ in range(args.warmup):
                operation(q, k, v, bound)
        torch.cuda.synchronize(device)
        samples = {name: [] for name in implementations}
        order = list(implementations)
        for iteration in range(args.iterations):
            names = order if iteration % 2 == 0 else reversed(order)
            for name in names:
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                implementations[name](q, k, v, bound)
                stop.record()
                stop.synchronize()
                samples[name].append(start.elapsed_time(stop))

    versions = {"torch": torch.__version__, "torch_cuda": torch.version.cuda}
    if backend == "triton":
        import triton

        versions["triton"] = triton.__version__
    return plan, {
        "device_name": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "sm_count": properties.multi_processor_count,
        "dtype": args.dtype,
        "validation": "CUDA backends passed against NumPy float64 oracle",
        "max_abs_error": max_abs_errors,
        "selected_backend": backend,
        "fallback_reason": reason,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "versions": versions,
        "logical_kv_bytes_per_step": logical_kv_bytes(plan, q.element_size()),
        "user_supplied_peak_gbps": args.peak_gbps,
        "device_time": {
            name: bandwidth_summary(values, logical_kv_bytes(plan, q.element_size()), args.peak_gbps)
            for name, values in samples.items()
        },
    }


def main():
    args = options()
    query, key, value, table, lengths = fixture(
        args.batch, args.query_heads, args.kv_heads,
        args.head_dim, args.page_size, args.length, args.seed,
    )
    if args.device == "cpu":
        plan = build_plan(table, lengths, key.shape, query.shape, pages_per_split=args.pages_per_split)
        results = run_cpu(query, key, value, plan)
    else:
        plan, results = run_cuda(args, query, key, value, table, lengths)
    print(json.dumps({
        "device": args.device,
        "seed": args.seed,
        "lengths": lengths.tolist(),
        "query_shape": query.shape,
        "physical_cache_shape": key.shape,
        "pages_per_split": plan.pages_per_split,
        "splits": plan.splits,
        "split_scratch_bytes": plan.scratch_bytes,
        "python": platform.python_version(),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
