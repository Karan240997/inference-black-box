"""Compare a cuTile factor-risk GEMM with matched-precision cuBLAS."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics

import numpy as np

from reference import covariance_check, make_case


def check_result(result, rounded_reference, full_reference, error_scale):
    """Compare the kernel to FP64 on identical operands, then include input rounding."""
    result = result.astype(np.float64)
    error = result - rounded_reference
    if not np.all(np.abs(error) <= 2e-4 * error_scale + 1.e-4):
        raise RuntimeError("A portfolio P&L is outside the FP32 accumulation tolerance")
    return {
        "fp64_same_operands_relative_frobenius": float(np.linalg.norm(error) / np.linalg.norm(rounded_reference)),
        "fp64_same_operands_max_absolute_usd": float(np.max(np.abs(error))),
        "fp64_original_inputs_relative_frobenius": float(np.linalg.norm(result-full_reference) / np.linalg.norm(full_reference)),
    }


def run_case(cp, ct, kernel, shape, seed, repetitions, launches):
    from cupy_backends.cuda.libs import cublas
    runtime = cp.cuda.runtime
    m, k, n = shape
    host_a, host_b, _ = make_case(m, k, n, seed)
    a16, b16 = host_a.astype(np.float16), host_b.astype(np.float16)
    a64, b64 = a16.astype(np.float64), b16.astype(np.float64)
    rounded_reference = a64 @ b64
    full_reference = host_a.astype(np.float64) @ host_b.astype(np.float64)
    error_scale = np.abs(a64) @ np.abs(b64)
    a, b = cp.asarray(a16), cp.asarray(b16)
    c = cp.empty((m,n), dtype=cp.float32)
    blas_c = cp.empty_like(c)
    grid = ((m+31)//32, (n+63)//64, 1)
    stream = cp.cuda.get_current_stream()
    handle = cp.cuda.get_cublas_handle()
    cublas.setStream(handle, stream.ptr)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    alpha, beta = np.array(1,dtype=np.float32), np.array(0,dtype=np.float32)

    def run_tile():
        ct.launch(stream, grid, kernel, (a, b, c))

    def run_blas():
        # Row-major C = A B is column-major C.T = B.T A.T on the same buffers.
        cublas.gemmEx(handle, cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_N, n, m, k,
                      alpha.ctypes.data, b.data.ptr, runtime.CUDA_R_16F, n,
                      a.data.ptr, runtime.CUDA_R_16F, k, beta.ctypes.data,
                      blas_c.data.ptr, runtime.CUDA_R_32F, n,
                      cublas.CUBLAS_COMPUTE_32F, cublas.CUBLAS_GEMM_DEFAULT)

    calls = {"cutile":run_tile, "cublas":run_blas}
    outputs = {"cutile":c, "cublas":blas_c}
    # Two independent numerical gates bracket the timed trials.
    checks = {}
    for name, fn in calls.items():
        fn()
        checks[name] = check_result(cp.asnumpy(outputs[name]), rounded_reference, full_reference, error_scale)
        for _ in range(10):
            fn()
    stream.synchronize()
    raw = []
    for trial in range(repetitions):
        order = ("cutile", "cublas") if trial%2==0 else ("cublas","cutile")
        sample = {}
        for name in order:
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record(stream)
            for _ in range(launches):
                calls[name]()
            end.record(stream)
            end.synchronize()
            sample[name] = float(cp.cuda.get_elapsed_time(start,end))/launches
        raw.append(sample)
    for name in calls:
        check_result(cp.asnumpy(outputs[name]), rounded_reference, full_reference, error_scale)
    return {"shape_m_k_n": list(shape), "seed":seed, "inner_launches":launches,
            "trials_ms_per_launch":raw, "numerical_checks":checks,
            "median_ms_per_launch":{name:statistics.median(t[name] for t in raw) for name in calls}}


def main():
    import cupy as cp
    import cuda.tile as ct
    from cupy_backends.cuda.libs import cublas
    from tile_pnl import scenario_pnl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("gpu_results.json"))
    args = parser.parse_args()
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    names = ("tile_pnl.py", "reference.py", "benchmark.py")
    report = {
        "schema": 1, "gpu":props["name"].decode(), "cuda_driver":cp.cuda.runtime.driverGetVersion(),
        "cuda_runtime":cp.cuda.runtime.runtimeGetVersion(),
        "cublas":cublas.getVersion(cp.cuda.get_cublas_handle()),
        "cuda_tile":importlib.metadata.version("cuda-tile"), "cupy":cp.__version__, "numpy":np.__version__,
        "kernel_inputs":"FP16", "accumulation_and_output":"FP32", "stored_units":"USD",
        "source_sha256":{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names},
        "covariance_check":covariance_check(),
        "cases":[run_case(cp,ct,scenario_pnl,shape,616,20,10) for shape in
                 [(17,9,5), (257,35,67), (4096,128,256)]],
    }
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for case in report["cases"]:
        print(case["shape_m_k_n"], case["median_ms_per_launch"], case["numerical_checks"]["cutile"])


if __name__=="__main__":
    main()
