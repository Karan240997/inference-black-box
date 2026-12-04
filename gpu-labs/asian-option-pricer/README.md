# Arithmetic Asian option pricing on CPU and CUDA

Price an arithmetic-average Asian call with FP64 Monte Carlo. The C++17/OpenMP and CUDA implementations run the same financial model. The timing harness reports every measured call, the estimated price, its standard error, and a European Black–Scholes control.

On one host with an AMD EPYC 7742 and two 80 GB A100 SXM4 GPUs, moving from one GPU to two reduced the full call from **15.65 ms to 8.19 ms** for 4,194,304 paths and 252 monitoring dates. The longer repeat used four blocks in one-, two-, two-, one-GPU order. The full numerical and timing analysis includes a shorter experiment that initially gave a higher speedup. [Benchmark walkthrough](../../docs/asian-option-pricing-scaling.md) · [Machine-readable evidence](evidence/a100-results.json)

## Run the CPU checks

Use Linux, CMake 3.18+ and a C++17 compiler supporting OpenMP. From this directory:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
OMP_NUM_THREADS=4 build/option_pricer --paths 65536 --steps 64 --seed 616
python3 evidence/verify_results.py --source-dir .
```

The self-test exercises a deterministic zero-volatility payoff, one observation at maturity and the European call's analytic price. The verifier independently recomputes the published statistics from recorded data and checks the measured source hashes. It runs without a GPU.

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

## Model and implementation

The path follows geometric Brownian motion with zero dividends, constant interest rate and volatility. Monitoring occurs after every step and includes maturity. The initial spot is excluded. Each path retains only its current spot and running sum. The terminal spot supplies the European control.

OpenMP uses deterministic 1,024-path blocks with per-path SplitMix64 and Box–Muller draws. CUDA assigns each global path ID a cuRAND Philox subsequence. Each device simulates a disjoint path range, reduces the payoff sums and squared sums within each 256-thread block, and returns block totals to the host. The GPU sample remains fixed when the number of devices changes. CPU and CUDA use different draws, so their means are checked using the combined sampling error. [CPU implementation](cpu.cpp) · [CUDA implementation](gpu.cu)

[Launch-width study](profile/) compares the 128-, 256- and 512-thread variants using hardware timings and the Nsight Compute Occupancy Calculator.
