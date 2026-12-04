# Arithmetic Asian option pricing on CPU and CUDA

For a one-year arithmetic-average Asian call, **4,194,304 FP64 paths × 252 observations** took **15.65 ms on one A100 and 8.19 ms on two**. Each device simulated a disjoint range of paths. Adding the second GPU preserved the draws and cut wall time by 47.6%.

## Results and timing boundaries

One host supplied an AMD EPYC 7742 and two NVIDIA A100-SXM4-80GB GPUs. Both protocols used the same contract, path count and seed (616). Each time below covers the complete pricing call, including allocation, random-number generation, simulation, copying block totals back, final aggregation and teardown.

| Question | Measurement | Interpretation |
| --- | --- | --- |
| How did the fixed workload scale? | 1 A100 **15.65 ms**, 2 A100s **8.19 ms** | **1.91×**, or 95.5% two-GPU efficiency. Four blocks in 1–2–2–1 order, each with 10 warm-ups and 11 timed calls. Each device count uses the median of its two block medians. |
| How did the two implementations compare? | 16 OpenMP threads **1,917.10 ms**, 1 A100 **21.82 ms** | **87.9×** in a separate comparison with one warm-up and three timed calls per configuration. CPU used SplitMix64 with Box–Muller; CUDA used cuRAND Philox. |
| Did they price the same contract? | CPU **5.29715 ± 0.00378**, CUDA **5.30143 ± 0.00378** | Each ± is one sampling standard error. The two independent estimates differ by **0.80 combined standard errors**. One and two GPUs returned the same printed prices. |

The two adjacent scaling comparisons gave 1.83× and 1.99×. A separate kernel-only sweep found that 512 threads per block reduced median CUDA-event time to 14.36 ms versus 14.72 ms at 128 threads, even as theoretical occupancy fell. The host denied Nsight Compute hardware-counter access. The sweep reports the occupancy **calculator** result and actual CUDA-event timings. [Raw wall times and prices](evidence/a100-results.json) · [Scaling walkthrough](../../docs/asian-option-pricing-scaling.md) · [Launch study and raw trials](profile/)

## How one path becomes a price

The workload starts at a spot and strike of 100 with a 3% annual rate, 20% volatility and zero dividends. Each geometric Brownian path keeps a running sum over the 252 observations after time zero. The Asian payoff uses their arithmetic mean. A second payoff uses the final spot for a European call with a known Black–Scholes value.

```mermaid
flowchart TD
    P["Global path IDs and seed"] --> A["GPU 0: simulate its path range"]
    P --> B["GPU 1: simulate its path range"]
    A --> R["Copy per-block discounted payoff sums and squared sums"]
    B --> R
    R --> H["Host: estimate price and sampling error"]
    H --> C["Check the European estimate against Black–Scholes"]
```

Each GPU path ID selects a Philox subsequence independently of device assignment. Host workers launch both GPUs concurrently and merge block totals, so the GPUs exchange no path data. The CPU implementation assigns 1,024-path blocks to OpenMP workers. [CUDA source](gpu.cu) · [CPU source](cpu.cpp)

## Verify without a GPU

From this directory, Python 3 can recalculate the recorded medians, prices and launch-width results and check the measured source hashes:

```bash
python3 evidence/verify_results.py --source-dir .
python3 profile/verify_launch.py
```

To run the CPU implementation, use Linux, CMake 3.18+ and a C++17 compiler with OpenMP:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
OMP_NUM_THREADS=4 build/option_pricer --paths 65536 --steps 64 --seed 616
```

The self-test checks a zero-volatility path, a single monitoring date at maturity and a European price against Black–Scholes.

## Repeat the hardware experiment

Use an NVIDIA CUDA toolkit with cuRAND headers and a driver that supports your boards. Select the appropriate target architecture. SM80 is the target for A100. The following Bash commands build a single binary for both backends and collect matched, unprofiled timings. Keep the node allocation, visible device order and versions fixed. `--host-tag` is a run label you choose locally.

```bash
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-gpu -j
bin=./build-gpu/option_pricer
export OMP_NUM_THREADS=16 OMP_DYNAMIC=false
out=$(mktemp -d)
cfg=(--paths 4194304 --steps 252 --seed 616 --measurement timing --host-tag fixed-node)
for backend in cpu cuda; do "$bin" --backend "$backend" --self-test; done
"$bin" --backend cuda --devices 2 --self-test
"$bin" --backend cpu "${cfg[@]}" --warmups 1 --repeats 3 > "$out/cpu.json"
for n in 1 2; do
    "$bin" --backend cuda --devices "$n" "${cfg[@]}" --warmups 1 --repeats 3 > "$out/gpu$n.json"
done
python3 compare.py "$out/cpu.json" "$out/gpu1.json" "$out/gpu2.json"
i=0
for n in 1 2 2 1; do
    i=$((i+1))
    "$bin" --backend cuda --devices "$n" "${cfg[@]}" --warmups 10 --repeats 11 > "$out/block-$i.json"
done
python3 - "$out" <<'PY'
import json, math, statistics, sys
from pathlib import Path
blocks = [json.loads((Path(sys.argv[1]) / f"block-{i}.json").read_text()) for i in range(1, 5)]
assert [b["devices"] for b in blocks] == [1, 2, 2, 1]
for b in blocks:
    assert b["european_within_five_se"] and len(b["elapsed_seconds"]) == 11
    for key in ("asian_price", "european_price"):
        assert math.isclose(b[key], blocks[0][key], rel_tol=1e-9)
t = [statistics.median(b["elapsed_seconds"]) for b in blocks]
speedup = statistics.median([t[0],t[3]]) / statistics.median([t[1],t[2]])
print("Block medians, ms:", [round(1000*x, 3) for x in t])
print("Adjacent speedups:", t[0]/t[1], t[3]/t[2])
print("Two-GPU speedup:", speedup, "efficiency:", speedup/2)
PY
```

Each measurement covers a complete pricing call, including RNG, path evolution, allocation, launch, device-to-host transfer of block sums, final aggregation and teardown. The timed repeats reuse the seed. To isolate the pricing kernel, `python3 add_events.py . ../asian-option-pricer-events` creates a separate source tree instrumented with CUDA events. Build it with the same options, run the one-GPU case with one warm-up and seven repeats, and discard the first stderr event marker. Each remaining marker pairs with the same-position wall-time sample in stdout.
