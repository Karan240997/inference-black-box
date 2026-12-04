# What a second A100 buys for 4.19 million Monte Carlo paths

The first three timed calls suggested that two GPUs could finish an option-pricing calculation 2.21× as fast as one. That was surprising enough to repeat the experiment. I kept the path set fixed, warmed each configuration ten times, and reversed the order halfway through. **The full pricing call took 15.65 ms on one A100 and 8.19 ms on two, a 1.91× speedup.** The two adjacent comparisons gave 1.83× and 1.99×. I would use 1.91× to describe this machine and workload.

## Which work can a second GPU take?

An arithmetic Asian call pays according to the average price of an asset over a set of dates. I priced a one-year contract with a starting spot and strike of 100, a 3% annual interest rate, 20% volatility and zero dividends. Each of the 4,194,304 paths advances a geometric Brownian motion through 252 equally spaced observations. The path accumulates the spot *after* each step, so today's spot is excluded. At maturity it pays the positive part of the average minus the strike. Discounting and averaging those payoffs gives the price estimate.

The important partition is the **path**. A CUDA thread needs only the current spot and a running sum for each path it handles. Each global path ID selects its own cuRAND Philox subsequence, so moving half the paths to GPU 2 preserves the draws. Each 256-thread block returns payoff sums and squared sums for the Asian call and a companion European call. Host workers launch both devices concurrently and merge those partial totals. No path history or inter-GPU collective is needed. [CUDA and OpenMP implementations](../gpu-labs/asian-option-pricer/)

## One machine, two timing protocols

The host had an AMD EPYC 7742 and two NVIDIA A100-SXM4-80GB GPUs. All runs used FP64 and seed 616. The implementation used C++17, GCC 13.3.0, OpenMP and CUDA 13.2 targeting SM80. Each timer surrounded the pricing function, including allocation, random-number generation, simulation, transfer of block totals, host reduction and teardown. Process startup and validation were outside the timed region.

| Configuration | One warm-up, three timed calls | Ten warm-ups, eleven timed calls per GPU block |
| --- | ---: | ---: |
| CPU, 4 OpenMP threads | 7.671 s | — |
| CPU, 16 OpenMP threads | 1.917 s | — |
| One A100 | 21.82 ms | 15.65 ms |
| Two A100s | 9.87 ms | 8.19 ms |

The short protocol reports each configuration's median. Against the **16-thread** CPU implementation, one GPU was 87.9× faster and two were 194.2× faster under this protocol. The CPU uses per-path SplitMix64 and Box–Muller with scalar math. These ratios compare the two implementations, including their random-number generators.

For the longer GPU run, the four block medians in execution order were **15.27, 8.33, 8.06 and 16.02 ms**, using one, two, two and one GPU respectively. Taking the median block time at each width gives 1.91× speedup and **95.5% strong-scaling efficiency** (speedup divided by two). Reversing the order exposed the spread. This run did not isolate a cause for the short protocol's higher estimate.

## Did the faster implementation price the same contract?

With a single observation at maturity, the Asian and European payoffs must agree. With zero volatility, every path follows the same deterministic curve. Both tests passed at each GPU count and on the CPU. For the full workload, the European control has a Black–Scholes price of **9.413403**. The CPU estimated **9.406983** and CUDA estimated **9.417518**, each within one sampling standard error.

The Asian call estimates were **5.297148 ± 0.003782** on CPU and **5.301428 ± 0.003785** on CUDA (one standard error). Their difference is 0.80 combined standard errors. One and two GPUs returned the same printed Asian and European prices. Repeated calls reuse the seed to measure timing variability. Sampling errors come from the payoff distribution across paths.

## How much of a call ran inside the kernel?

In a separate one-GPU build, CUDA events bracketed the simulation kernel. Across seven measured calls the median kernel time was **17.67 ms**, and the instrumented host call had a median of **18.17 ms**. Computing kernel time divided by host time *within each call*, then taking the median of those seven fractions, gave **94.5%**. The two standalone medians need not come from representative paired measurements, so their quotient answers a different question.

Nsight Systems traced one kernel at **1.163 ms** in a separate 262,144-path profiling run. Nsight Compute reported insufficient permission to read hardware counters, leaving achieved occupancy, memory throughput and stall behavior unmeasured. A [second access check on a separate 80 GB A100](../gpu-labs/asian-option-pricer/evidence/counter-access-2026-12-04.json) passed the CUDA pricer self-tests and again returned `ERR_NVGPUCTRPERM`. Neither run yielded achieved occupancy, FP64 hardware throughput or a measured roofline position. The raw samples, price checks and recorded profiler output accompany the experiment. [Benchmark evidence](../gpu-labs/asian-option-pricer/evidence/)

## Does greater theoretical occupancy predict a faster pricing kernel?

A [controlled launch-width study](../gpu-labs/asian-option-pricer/profile/) runs the same path set with 128, 256 and 512 threads per block. The Nsight Compute Occupancy Calculator predicts register-limited residency in all three cases. The 512-thread configuration has the lowest theoretical occupancy (25%) and the shortest median kernel time (14.36 ms) in this run. The raw trials include the 36 CUDA-event measurements and pricing checks.
