# Inference Black Box

Replay a serving incident, reproduce a GPU benchmark, or inspect a hardware synthesis report. The [incident console](https://inference-black-box-demo.saikondapalli24.chatgpt.site/) simulates request scheduling on a fixed trace. The GPU projects below use separately recorded A100 runs. Each project links its inputs, measurement boundary and verification code.

## Start with an experiment

| Engineering question | Read first | What the result establishes |
| --- | --- | --- |
| Does a second GPU help price one option? | [Monte Carlo Asian option pricer](gpu-labs/asian-option-pricer/) · [scaling analysis](docs/asian-option-pricing-scaling.md) | On 4,194,304 FP64 paths × 252 dates, median batch time fell from 15.65 ms on one A100 to 8.19 ms on two (1.91×). |
| How closely does a tiled portfolio calculation track a library GEMM? | [cuTile portfolio scenarios](gpu-labs/cutile-scenario-pnl/) | For 4,096 scenarios × 128 factors × 256 portfolios, cuTile took 14.01 µs and cuBLAS took 13.78 µs on one A100 at matched precision. |
| When does it pay to move tree scoring to the GPU? | [Boosted-tree bond scenarios](gpu-labs/boosted-tree-scoring/) | At 65,536 scenarios, the A100 took 1.57 ms including transfers versus 17.56 ms on four CPU threads. The CPU won at one scenario. |
| Can a reversible transform help a fast compressor? | [Lossless counter compression](inference-labs/lossless-ingestion/) · [A100 trials](inference-labs/lossless-ingestion/GPU_BENCHMARK.md) | On 128 MiB of counters, the transform raised nvCOMP LZ4's ratio from 1.00:1 to 6.91:1. Encoding rose from 6.09 to 6.81 GB/s, while decoding and restoring the input fell from 48.79 to 9.17 GB/s. |
| Can two RTL implementations be compared safely? | [Read-only Yosys MCP tools](developer-tools/rtl-synthesis-mcp/) · [CI workflow](.github/workflows/rtl-synthesis.yml) | Yosys proved the two 8-bit adders equivalent across all nine output bits. The chosen synthesis flow produced 49 versus 37 generic cells. |
| Can a serving policy improve p95 while fewer requests get a token? | [Operator walkthrough](docs/REPLAY_DEMO.md) · [offline console](web/index.html) | Under simulated worker loss, deadline-aware scheduling served fewer first tokens overall (42 vs. 46) but delivered more on time (42 vs. 17 of 72 offers). |
| Can a stop arrive before a response is cut off? | [Offline transport report](web/transport-report.html) · [reproduction](docs/stream-probe.md#verify-the-transport-boundary-on-a-real-socket) | Five of six loopback requests showed text; only one completed. A stop did not turn a short HTTP body into success. |

For PyTorch export, attention, quantization, training and CUDA kernel examples, use the [model inference lab index](inference-labs/). The [PyTorch export tutorial](docs/pytorch-export-shape-contracts.md) follows one decoder from shape constraints through eager fallback and rollback. The companion [Dispute Evidence Agent](https://github.com/Karan240997/dispute-evidence-agent) demonstrates deterministic LangGraph evaluation on synthetic cases without a generative LLM.

## Run the scheduler replay

Open the [hosted console](https://inference-black-box-demo.saikondapalli24.chatgpt.site/), or clone this repository and open `web/index.html` in a browser. Select **Worker loss**, compare the two on-time counts, then open **Request Inspector** for a request whose outcomes differ. The bundled fixture works offline.

From the repository root, use Python 3.12 to run the unit suite and rebuild both browser fixtures in a temporary directory.

```sh
python3 -m unittest discover -s tests -v
out=$(mktemp -d)
python3 -m inference_black_box export --output "$out/replays.json" --js-output "$out/replays.js"
cmp "$out/replays.json" web/replays.json
cmp "$out/replays.js" web/replays.js
```

### How the policies are compared

```mermaid
flowchart TD
    trace["Same arrivals, service times and worker outages"] --> fifo["FIFO with a bounded queue"]
    trace --> deadline["Deadline admission and aging"]
    fifo --> events["Lifecycle events for each request and attempt"]
    deadline --> events
    events --> reducer["Reducer applies the same replay cutoff"]
    reducer --> offered["On time / all offered"]
    reducer --> sample["First-token p95 / requests with a token"]
```

Seed 23, inclusive cutoff at 2,800 ms. The number in parentheses is the p95 sample size.

| Scenario | FIFO on time / offered | Deadline on time / offered | FIFO p95 | Deadline p95 |
| --- | ---: | ---: | ---: | ---: |
| Steady | 39/40 | 39/40 | 232 ms (39) | 232 ms (39) |
| Burst | 27/72 | 45/72 | 667 ms (51) | 402 ms (45) |
| Burst + worker loss | 17/72 | 42/72 | 896 ms (46) | 415 ms (42) |

The deadline policy expires 17 already-admitted requests in the outage case. Dropping requests changes who enters the latency percentile. The [walkthrough and replay methodology](docs/REPLAY_DEMO.md) cover tenant breakdowns, retry rules, estimate error and optional Kafka recovery. A separate [streaming probe](docs/stream-probe.md) shows how an early hidden text chunk can hide slow visible output, and a local HTTP fixture detects a short response even after a stop event.

## Reproduce a result

| Evidence | What runs locally or in CI | When hardware is needed |
| --- | --- | --- |
| [Scheduler replay](.github/workflows/verify.yml) | Unit tests and byte-for-byte regeneration of the browser fixtures. | Python alone runs the scheduler. The optional receipt-recovery experiment uses a local Kafka broker and SQLite. |
| [Inference and numerical labs](.github/workflows/inference-labs.yml) | CPU reference tests, offline CUDA compilation and checks on committed A100 observations. See each project's README for its command and dependencies. | Collecting new GPU timings requires a compatible device. Two-GPU scaling requires two GPUs. |
| [RTL synthesis and MCP](.github/workflows/rtl-synthesis.yml) | Rebuild the pinned Yosys snapshot, compare it to the committed JSON, then run seven evidence tests and one live MCP client test. | Yosys and the MCP client run on CPU. The reported cell counts describe the specified synthesis flow. |

Hardware timings, calculated memory traffic, CPU parity tests and simulated request outcomes answer different questions. Each linked lab specifies which it reports.
