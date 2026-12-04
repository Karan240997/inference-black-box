# Valuing factor shocks across portfolios with cuTile

A batch of 4,096 scenarios for 256 portfolios produced 1,048,576 dollar P&L estimates. On one A100-SXM4-80GB, the matrix multiply took **14.01 µs with cuTile** and **13.78 µs with cuBLAS** using the same FP16 operands and FP32 accumulation.

How much would each portfolio gain or lose under each set of factor moves? This lab prices a synthetic **first-order change in value**. An exposure of +$200 per basis point gains $2,000 when that factor rises 10 bp. Multiple factors contribute additively. Negative sensitivities can offset the gains.

## From correlated shocks to dollars

Let `S` contain one scenario per row and one factor per column, measured in basis points. Let `W` contain the portfolios’ signed sensitivities in dollars per basis point. The rectangular matrix product `P = S @ W` returns dollars of P&L for every scenario and portfolio. The largest input models 4,096 scenarios, 128 factors, and 256 portfolios. The resulting matrix contains 1,048,576 dollar values.

```mermaid
flowchart TD
    Z["Gaussian draws and factor covariance"] --> S["Cholesky transform: shocks in bp"]
    S --> G["Device GEMM: shocks × sensitivities"]
    W["Signed exposures in USD/bp"] --> G
    G --> P["Scenario P&L in USD"]
    P --> E["Compare against FP64 reference products"]
```

For the fixture, factor standard deviations range from 10 to 30 bp and factor correlation decays with separation. A Cholesky factor `L` maps independent Gaussian draws `Z` into correlated shocks `S = Z @ L.T`, where `L @ L.T = Σ`. Under this linear model the population covariance of portfolio P&L is `W.T @ Σ @ W`, in squared dollars. A second calculation forms `B = L.T @ W` and checks `B.T @ B` against the quadratic form. A separate simulation with 65,536 scenarios, 16 factors and eight portfolios checks sample covariance against the analytic population result. This sampling error is distinct from the arithmetic error of the GPU kernel. All inputs are generated; this model omits options convexity and trade-level repricing.

## Results on one A100-SXM4-80GB

For the largest case, the fixed cuTile kernel took 1.7% longer than the cuBLAS median on preallocated, device-resident operands. Their 5th-to-95th percentile ranges across the 20 timing blocks overlapped (13.72–14.43 µs for cuTile and 13.40–14.28 µs for cuBLAS). For this shape, cuBLAS is a sound baseline to keep. These are isolated matrix-multiply timings. Scenario generation, data transfer, and other pricing steps would increase application latency.

| Scenarios × factors × portfolios | cuTile median µs | cuBLAS median µs | cuTile relative error, same operands |
| --- | ---: | ---: | ---: |
| 17 × 9 × 5 | 8.35 | 12.25 | 6.44 × 10⁻⁸ |
| 257 × 35 × 67 | 8.58 | 12.04 | 8.82 × 10⁻⁸ |
| 4,096 × 128 × 256 | 14.01 | 13.78 | 2.04 × 10⁻⁷ |

The last column is the Frobenius norm of the error divided by that of an FP64 product computed on the same rounded inputs. For the largest case, switching the FP64 reference back to the original FP32 inputs raised relative error to **2.79 × 10⁻⁴**. Input precision contributed much more to the overall discrepancy than mixed-precision accumulation. The largest same-input absolute discrepancy across 1,048,576 outputs was $0.319.

### Sampling error in portfolio risk

A separate CPU check draws 65,536 scenarios for 16 factors and eight portfolios. The sample covariance is compared with the analytic `W.T @ Σ @ W`, using the relative Frobenius norm. Each seed generates its own exposures and shocks:

| Seed | 616 | 1235 | 9917 |
| --- | ---: | ---: | ---: |
| Relative covariance error | 1.277% | 0.826% | 0.645% |

The [GPU report](gpu_results.json) records seed 616. The [CPU reference tests](test_reference.py) exercise all three seeds. This error comes from sampling a finite number of scenarios. The kernel error column above compares matrix products with identical inputs.

## How the implementations are compared

The cuTile Python kernel maps one 32-by-64 scenario/portfolio output tile to each block. It advances through the factor dimension in tiles of 32 and computes `ct.mma` with FP16 inputs and FP32 accumulation. Zero padding handles a partial final factor tile; bounds-checked stores handle partial scenario and portfolio tiles. Two small cases have independently varying tails.

The baseline calls NVIDIA cuBLAS GEMMEx with the same FP16 operands and FP32 compute/output types. Both kernels reuse preallocated, device-resident buffers on one stream. Ten warm-up calls per method precede 20 alternating-order timing blocks. A CUDA-event span covers ten launches per method per block; the reported median uses elapsed stream time divided by ten. This interval can include GPU idle gaps between launches for small matrices. Data generation, transfers, JIT compilation and host-side validation happen outside it. cuBLAS selects its default algorithm; the cuTile implementation uses a single fixed tile configuration.

The CPU reference accumulates in FP64. One check feeds it the exact FP16-representable inputs that both GPU kernels saw. The second uses the original FP32 inputs, so the reported residual includes input-precision loss. Before and after timing, each GPU result must satisfy an entrywise tolerance of `2e-4 * (abs(S16) @ abs(W16)) + 1e-4` dollars, with the comparison computed in FP64. The absolute product in this bound keeps near-cancellation cases meaningful.

## Reproduce

Run from this directory. Start on any CPU with Python 3.12 and NumPy to verify the committed A100 report, run the four reference tests, and print the three covariance errors:

```sh
python -m pip install numpy
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_reference.py
python verify_results.py gpu_results.json
OPENBLAS_NUM_THREADS=1 python - <<'PYTHON'
from reference import covariance_check
for seed in (616, 1235, 9917):
    print(covariance_check(seed=seed))
PYTHON
```

For the GPU benchmark, use a CUDA-13-compatible host with cuBLAS. Offline compilation for SM80 and SM100 also works on a CPU-only host with the compiler packages:

```sh
python -m pip install 'cuda-tile==1.8.1' 'cuda-toolkit[tileiras,nvvm,nvcc]==13.2.2'
python compile_kernel.py --target sm_80 --output sm80.cubin
python compile_kernel.py --target sm_100 --output sm100.cubin

python -m pip install 'cupy-cuda13x==14.2.0'
OPENBLAS_NUM_THREADS=1 python benchmark.py --output my-gpu-results.json
python verify_results.py my-gpu-results.json
```

[Tile kernel](tile_pnl.py) · [Timing harness](benchmark.py) · [NVIDIA cuTile quickstart](https://docs.nvidia.com/cuda/cutile-python/quickstart.html) · [Matrix multiply-accumulate](https://docs.nvidia.com/cuda/cutile-python/generated/cuda.tile.mma.html) · [cuBLAS GEMMEx](https://docs.nvidia.com/cuda/cublas/#cublasgemmex)
