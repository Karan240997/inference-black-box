# Fused FP16 bias + ReLU in CUDA C++

This public CUDA implementation is a 2026 re-implementation of the bias–ReLU fusion experiment. The timing harness, host reference and current verification results below apply to this version.

A feed-forward projection produces a row-major matrix. Each row needs the same bias vector and a ReLU. Two separate kernels write the bias-adjusted activation to scratch and read it back for ReLU. The fused kernel applies both operations before writing the output.

| Start here | What to inspect |
| --- | --- |
| [CUDA implementation](bias_relu.cu) | Fused path and two-kernel control. Both operate on the same FP16 inputs. |
| [Launch interface](bias_relu.cuh) | Matrix shape, caller-owned allocations and stream. |
| [Validation and benchmark](benchmark.cpp) | Host reference, device parity checks and paired CUDA-event timings. |

## How much traffic does fusion remove?

At 2,048 rows and a feed-forward width of 8,192, the intermediate contains 16,777,216 half-precision elements, or 32 MiB. Avoiding one full write and one full read saves **64 MiB of logical activation traffic per call**. Both paths still read the input and bias and write the output. Cache hits, memory transactions and scheduling affect the bytes that reach DRAM and the elapsed device time.

This experiment compares one custom launch with two custom launches; either path starts after the matrix multiplication. A library GEMM with a fused epilogue has a different baseline.

## Build and run

From this directory, use a C++17-capable CUDA toolkit. The following build targets A100 (compute capability 8.0). Set the architecture flag for the device running the experiment.

```sh
nvcc -O3 -std=c++17 -arch=sm_80 bias_relu.cu benchmark.cpp -o bias_relu_bench
./bias_relu_bench --cpu-check
./bias_relu_bench --check
./bias_relu_bench --bench
```

The host reference check runs on a CPU machine with a CUDA build environment. The last two commands require a compatible NVIDIA GPU and driver. The benchmark allocates both paths up front and gates timing on agreement with the reference. Device timings and speedups are currently unmeasured.

## Current verification

CUDA 13.1.115 compiled the kernel offline for SM80, SM90 and SM100. The SM80 vectorized PTX contains packed half-precision addition and NaN-propagating maximum in the same kernel. The executable passed ten host FP16 known-answer cases. GPU correctness fixtures and timing remain available to run on hardware.

The implementation uses aligned `__half2` loads and stores for even row widths and a scalar fallback for odd widths or offset pointers. The device checks include numerical edge cases, misaligned views and a shape larger than the grid's row limit. After parity checks on the actual workload, the benchmark warms each path 20 times, alternates the order across 100 matched samples, and reports median and p95 microseconds alongside the GPU and driver versions.

### Why the correctness check fills the output first

Before each path, the check fills the final output buffer with a finite negative
FP16 value. ReLU can produce zero, positive values, or NaN, so any unchanged lane
fails comparison with the host reference. An all-ones fill is itself NaN and
would hide an unwritten lane where NaN is expected. The host check verifies that
control and still accepts a real NaN with a different bit pattern. This guards
the final output buffer, not writes to the unfused intermediate, and does not
indicate a known missing store in either kernel.
