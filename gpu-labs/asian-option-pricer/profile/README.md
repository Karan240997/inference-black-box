# Does the pricer benefit from higher occupancy?

The 128-thread launch let the A100 hold more active warps. The 512-thread launch finished the kernel sooner in every one of the 12 paired rounds. For this FP64 Asian option pricer, choosing the launch with the highest theoretical occupancy would have selected the slowest of the three configurations tested.

## What the launch changed

The probe takes the path loop and payoff reduction directly from the [CUDA pricer](../gpu.cu) and specializes its block width. The number of paths (4,194,304), monitoring dates (252), cuRAND Philox seed (616), and total grid threads (221,184) stay fixed. Each path therefore retains its random stream. The number of blocks and the size of each shared-memory reduction change with the launch width. Changing the reduction order affected the reported prices by less than 0.000000001 across the sweep.

| Threads per block | Grid blocks | Static shared memory per block | Resident blocks per SM | Theoretical occupancy | Kernel median, ms | Range across 12 trials, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1,728 | 4 KiB | 7 | 43.75% | 14.722 | 14.690–17.287 |
| 256 | 864 | 8 KiB | 3 | 37.50% | 14.499 | 14.468–14.597 |
| 512 | 432 | 16 KiB | 1 | 25.00% | 14.356 | 14.277–14.397 |

NVIDIA's Nsight Compute Occupancy Calculator identified registers as the limiting resource at each width. The compiler used 68 registers per thread for all three kernels and reported zero spill loads or stores. With 256 threads per block, three resident blocks correspond to 24 of the SM's 64 available warps. The CUDA runtime occupancy API independently returned the same resident block counts. These are launch configuration limits. Actual resident warps, instruction throughput, and stall reasons require hardware counters. The Runpod host returned `ERR_NVGPUCTRPERM` to the separate Nsight Compute CLI collection. [Calculator API](https://docs.nvidia.com/nsight-compute/OccupancyCalculatorPythonInterface/) · [Ampere hardware limits](https://docs.nvidia.com/cuda/ampere-tuning-guide/)

## How to read the timings

The device was an A100-SXM4-80GB with 108 SMs. A CUDA event immediately before launch and another after the kernel timed simulation, block reduction, and writing the block totals. Host allocations, copying the totals, and final host reduction fall outside that interval. The earlier [scaling study](../../../docs/asian-option-pricing-scaling.md) timed an entire pricing call.

The test exercised all six launch orders once as warm-up and twice for measurement. Against the original 256-thread width, the 512-thread launch saved a median **0.154 ms** within paired rounds (range 0.126–0.219 ms). The single 17.287 ms observation at 128 threads is retained in the data. This experiment isolates the effect of launch shape on this workload; it does not establish which GPU instructions account for the difference. [Raw observations, compiler resource report and calculator output](launch-results.json)

## Reproduce

From this directory, use a machine with a CUDA toolkit, cuRAND headers, an NVIDIA driver, and one visible compatible GPU:

```sh
python run_profile.py
python verify_launch.py
```

The capture detects the first visible GPU architecture, compiles three specializations, and records per-round prices and timings. The Nsight Compute calculator is used when its Python module is available. To expose a nonstandard installation, add its `extras/python` directory to `PYTHONPATH`. The verifier also runs on a CPU from a repository checkout. It checks the source hashes, thread and block geometry, balanced launch ordering, prices across all 36 timed launches, and the storage occupied by each block's four FP64 payoff totals per thread.

Keep any existing report before repeating the capture if you want to compare runs; the capture writes `launch-results.json` in this directory.
