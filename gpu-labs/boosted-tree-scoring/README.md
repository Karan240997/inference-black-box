# When does a GPU help score a tree ensemble?

A batch risk calculation can hold its inputs on the GPU between stages. An individual scoring request often starts on a CPU and needs its result back there. This experiment measures both paths with the same XGBoost model and reports how the answer changes with batch size.

## What changed with batch size

On one A100-SXM4-80GB and an AMD EPYC 7742 with XGBoost limited to four CPU threads, the CPU finished first at 1 and 256 scenarios. The GPU finished first at 8,192 and 65,536. The tested sizes bound the crossover on this host; they do not locate it exactly.

| Scenarios | CPU, ms | GPU resident, ms | GPU host round trip, ms | CPU time / GPU round-trip time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.217 | 1.370 | 1.451 | 0.15× |
| 256 | 0.391 | 1.334 | 1.422 | 0.27× |
| 8,192 | 2.468 | 1.321 | 1.421 | 1.74× |
| 65,536 | 17.564 | 1.377 | 1.571 | 11.18× |

At 65,536 scenarios, the A100 scored the batch 11.18× faster including both transfers, and 12.76× faster when data stayed on the device. With one row, the round trip took 1.451 ms against 0.217 ms on the CPU. The maximum absolute difference between CPU and GPU outputs was 0.00171 basis points of par. Both engines served the same approximation: held-out CPU predictions differed from the analytic target by 45.37 basis points of par on average. That approximation error is separate from the much smaller backend numerical difference. [Raw trials and environment](a100-trees.json)

## Workload

Generate five FP32 features per scenario: tenor, base interest rate, base credit spread, rate shock and spread shock. For a synthetic zero-coupon bond, let `T` be the tenor in years, `y` the initial continuously compounded yield and `d` the total additive shock, with yields expressed as decimals. The regression target is the decline in price expressed in basis points of face value:

```text
loss_bp_of_par = 10000 × exp(−y × T) × (1 − exp(−d × T))
```

The seeded generator makes 49,152 training rows and a disjoint holdout of 65,536 rows. One CPU training run builds 96 histogram-based boosted regression trees with a maximum depth of four. Two instances of the same serialized booster serve the CPU and GPU paths. The target has a direct analytic solution. It gives the inference test a reproducible reference without requiring customer records or market data. The holdout mean absolute error characterizes the tree approximation on this fixture.

## Timing and parity

For each prefix of 1, 256, 8,192 and 65,536 holdout rows, the harness checks GPU predictions against the four-thread CPU result (`atol=0.001` basis points of par, `rtol=1e-6`). It warms each path four times and records 15 host wall-clock samples per path, rotating order so each path occupies each position five times.

| Path | Input → result | What the timer includes |
| --- | --- | --- |
| CPU | NumPy → NumPy | XGBoost in-place prediction with four threads |
| GPU, resident | CuPy → CuPy | In-place prediction and device synchronization, with inputs already on the GPU |
| GPU, host round trip | NumPy → NumPy | Input copy to the GPU, in-place prediction, output copy back and device synchronization |

Input generation, training, model loading, correctness checks and warm-up occur outside the timed regions. GPU operations synchronize at the timing boundaries. Reusing the same batches and the library memory pools describes warm, repeated inference. For requests that arrive on a CPU and need their predictions there, compare CPU with the complete round trip. For an adjacent GPU stage, use the resident column. The results describe parallel inference. The trees were trained on a CPU.

## Reproduce

Use a CUDA-capable Linux machine with a driver and CuPy package compatible with its CUDA toolkit. This example uses CUDA 13 and pins the XGBoost version. The full benchmark uses the CUDA-enabled XGBoost wheel:

```sh
python -m pip install 'xgboost==3.1.3' cupy-cuda13x
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python score.py --output my-results.json
python verify.py my-results.json
```

A CPU-only environment can check data generation, training, serialization and inference with the matching CPU wheel:

```sh
python -m pip install 'xgboost-cpu==3.1.3'
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python score.py --cpu-check
```

Each report records the source, input and model SHA-256 digests, GPU/CPU model, CUDA and library versions, raw per-path samples, maximum absolute prediction differences, and medians. The verifier regenerates the holdout input, checks the source hash and timing order, and recomputes all twelve medians. [XGBoost GPU support](https://xgboost.readthedocs.io/en/release_3.1.0/gpu/index.html)
