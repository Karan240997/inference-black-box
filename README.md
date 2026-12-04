# Inference Black Box

A reproducible inference-incident replay lab. Compare how **FIFO** and **deadline-aware admission** behave under the same request trace, then inspect which requests were served, delayed, expired or retried.

**The incident replay is a simulation.** It does not run a model, use a GPU, or benchmark a production inference server. The optional Kafka check runs a real broker and SQLite against the simulated trace. The browser replays those generated results, not a live Kafka stream.

## GPU numerical computing

The [CUDA and OpenMP option pricer](gpu-labs/asian-option-pricer/) includes source, numerical controls and reproducible hardware timings. [What a second A100 buys for 4.19 million Monte Carlo paths](docs/asian-option-pricing-scaling.md) explains why an initial 2.21× speedup became 1.91× in longer counterbalanced runs.

The [lossless telemetry ingestion lab](inference-labs/lossless-ingestion/) compares three C++ codecs on structured counters and random inputs. Its [A100 comparison](inference-labs/lossless-ingestion/GPU_BENCHMARK.md) measures the same nvCOMP LZ4 codec with and without a CUDA preconditioner, including the cost of restoring the full input.

The [cuTile scenario P&L lab](gpu-labs/cutile-scenario-pnl/) evaluates a million portfolio outcomes with a tiled matrix product. It compares the A100 implementation against cuBLAS at matched precision and checks how Cholesky-correlated shocks map to portfolio covariance.

The [boosted-tree scoring lab](gpu-labs/boosted-tree-scoring/) compares the same 96-tree model on four CPU threads and an A100. Batch size and data transfers change which path is fastest for synthetic bond shocks.

## Developer tools

The [RTL synthesis report server](developer-tools/rtl-synthesis-mcp/) gives an MCP client two read-only tools for comparing Yosys results. It checks that the RTL and synthesis inputs still match the recorded reports before returning a cell-count difference.

## Model inference experiments

[How to ship a PyTorch export when prompts change shape](docs/pytorch-export-shape-contracts.md) follows a decoder from export to serving, with architecture diagrams, runnable mask failures, and a rollback decision.

| Engineering question | Implementation | Reproduced result |
| --- | --- | --- |
| What does fusing the bias and ReLU operations save? | [Fused bias–ReLU CUDA kernel source](inference-labs/fused-bias-relu/bias_relu.cu) · [Build and benchmark](inference-labs/fused-bias-relu/) | For a 2,048 × 8,192 FP16 activation, fusion removes one 32 MiB intermediate write and one 32 MiB read. This is a traffic calculation. The benchmark measures latency on the caller’s GPU. |
| Which requests can safely use an exported decoder? | [Export Guard · PyTorch](inference-labs/export-guard/) | Strict export succeeded for five one-layer Hugging Face configurations. Reloaded FP32 outputs matched eager across 20 held-out model/shape pairs on CPU. |
| How can a decode kernel attend to scattered KV pages? | [Paged KV decode · Triton](inference-labs/paged-kv-decode-attention/) | Two stages divide the KV history and merge softmax partials. Ten CPU tests exercise the reference path, including empty sequences and invalid active pages. |
| Can calibration reduce error from groupwise INT4? | [Activation-aware scaling · NumPy](inference-labs/quantization-study/) | Held-out normalized output error fell 45–52% across three synthetic linear layers. Calibration and evaluation use separate inputs. |
| How much residual storage does sequence sharding save? | [Tensor + sequence parallelism · NumPy](inference-labs/tp-sp-activation-study/) | At 1,024 tokens the input residual shrank from 512 to 256 KiB per rank on two CPU processes. All nine cases matched the dense reference within tolerance. |
| Does a layout change help denoising? | [Conditional U-Net · Diffusers](inference-labs/diffusion-layout/) | Over six CPU seeds, a four-step trajectory took 16.90 ms median in the baseline layout and 17.19 ms in channels-last. |

[Run the experiments and inspect their evidence](inference-labs/).

## Replay it

[Open the hosted incident replay](https://inference-black-box-demo.saikondapalli24.chatgpt.site/), or use the fully offline version below.

1. Open [the operator console](web/index.html) after cloning. Everything for the browser demo is bundled locally; no account or network is needed.
2. Choose **Worker loss**. The same 72 requests hit both schedulers, and worker 0 drops offline for 900 ms during the burst.
3. Compare the P95 population and offered-request denominator before choosing a policy. Then inspect queue age or filter for a tenant. A rejected request gets no token and never appears in P95.

Rebuild the data and run the checks (Python 3.12 verified):

```sh
python3 -m unittest discover -s tests -v
python3 -m inference_black_box export
```

To vary the seed without overwriting the browser defaults:

```sh
python3 -m inference_black_box export --seed 71 --output /tmp/replay-71.json --js-output /tmp/replay-71.js
```

## What the baseline cases say

Seed 23, identical arrivals and replay cutoff (2,800 ms) per scenario:

| Scenario | FIFO on time / offered | Deadline on time / offered | FIFO P95 (token sample) | Deadline P95 (token sample) |
| --- | ---: | ---: | ---: | ---: |
| Steady | 39/40 | 39/40 | 232 ms (39) | 232 ms (39) |
| Burst | 27/72 | 45/72 | 667 ms (51) | 402 ms (45) |
| Burst + worker loss | 17/72 | 42/72 | 896 ms (46) | 415 ms (42) |

During worker loss, standard-tenant attainment changes from 14/57 to 34/57; premium changes from 3/15 to 8/15. The deadline policy expires 17 already-admitted requests before service. Its aggregate P95 improvement by itself is not evidence of better service: it omits failed first-token attempts and all requests with no token. The offered denominator and per-tenant outcomes expose that trade-off.

A regression fixture demonstrates the opposite ranking: P95 150 ms with only 2 of 4 requests receiving an on-time token, versus P95 190 ms with 3 of 4 on time. A better-looking latency percentile can coincide with worse overall service.

## Where the policy loses

The paired sensitivity runner scales estimated prefill and leaves actual service duration and arrivals unchanged. This isolates one admission error from the load itself:

```sh
python3 -m inference_black_box.bench --scenario worker_loss --seeds 50
python3 -m inference_black_box.bench --scenario baseline --seeds 50 --estimate-bps 10000 13000 20000
```

Across worker-loss seeds 0–49, the median improvement in on-time first tokens over FIFO was 30.56 percentage points with a 30% low estimate, 34.72 with exact estimates, and 33.33 with a 30% high estimate. The 30% low estimate also allowed 129 late first tokens in aggregate. Under steady traffic, exact estimates matched FIFO in all 50 seeds. At 30% above actual, the deadline policy lost 20 seeds and tied 30 because forecasts can reject feasible requests. These are paired treatments in one fixture family, not production effect estimates or independent statistical replicates.

## Incident: A better p95 hid unserved requests

A worker outage interrupts requests before and after the first visible token. A blind restart can duplicate user-visible output, while a p95 calculated only over visible tokens can improve simply because more requests disappear from the sample.

**Decision:** Separate attempt identity from request identity, retry once only before first token, and report on-time outcomes against all offered requests. Preserve no-token, expired, failed-stream, and still-queued states rather than treating them as successes. A cutoff test guards against accidentally importing a future token.

Kafka receipt replay is a separate guarantee: durable progress can be ahead of the broker acknowledgement after a crash. Offset retries cannot inflate the event-time projection, and conflicting bytes fail closed. This is a local Kafka and SQLite experiment, not a claim about GPU serving or cross-system exactly-once delivery.

## New: replay a streaming latency trap

Run `python3 -m inference_black_box.stream_probe` to see an offline SSE fixture
where first-text p95 improves but visible latency and completion get worse.
The [stream probe runbook](docs/stream-probe.md) explains the deadlines and
failure cases. This is separate from the hosted scheduler demo.

## How it works

```text
seeded arrivals + service times + worker incidents
     ├── FIFO + bounded wait queue
     └── deadline order + admission check + aging, same queue bound
           ↓ immutable lifecycle events (event clock + sequence identity)
     event-time reducer → per-tenant outcomes and queue age → generated browser fixture
           ↑
     optional Kafka receipt journal with crash replay and identity validation
```

* **Policy.** FIFO starts pending requests in arrival order. The deadline policy prunes requests that cannot reach first token in time and otherwise dispatches earliest deadline first. Once a waiting request reaches the aging threshold, the oldest feasible promoted request goes first. This is not a per-tenant reservation or a fairness guarantee. The work-conserving dispatch runs after all events at a shared timestamp. A worker occupies one slot from start through decode completion.
* **Interruption.** Worker loss invalidates the active attempt. Before first token, one retry is allowed through the same bounded queue. After a token is visible, a lost stream fails rather than silently restarting and duplicating visible output. Stale emissions from an abandoned attempt are ignored.
* **Receipt model.** The transport offset is separate from logical event sequence. Duplicate bytes at an existing offset are accepted as retries; the same logical event may arrive at a later offset without inflating metrics. Changed bytes at either identity cause a rollback. A read against an incomplete transport prefix raises an error instead of pretending it is complete.
* **Event-time view.** The reducer sorts by event time and sequence after deduplication, applies an inclusive cutoff and verifies state transitions. The transport high-water mark controls input completeness, not the as-of clock. Queue age is cutoff minus original arrival for any request still queued; it is not a full queue-residency histogram. P95 uses nearest rank over requests with a first visible token, with no sample reported as unavailable.
* **Deadline convention.** Arrival to first generated token, including any retry, is the time-to-first-token measurement. At the exact deadline counts as on time. A stream can hit first-token SLO and subsequently fail completion; those must be evaluated separately. An unresolved request at the cutoff remains in the offered denominator. Queue-depth time points show state after all same-timestamp transitions and can hide intermediate peaks.

## Optional real Kafka proof

Install the pinned client in a separate environment, then run the check against a disposable **local** Kafka broker with topic creation and deletion enabled. This was built for a single local replica and partition, not a shared cluster.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-kafka.txt
.venv/bin/python -m inference_black_box.kafka_probe check --bootstrap 127.0.0.1:9092
```

The check writes the synthetic trace out of event order, adds a duplicate at a new offset, commits an initial Kafka prefix, then kills its consumer process after SQLite's second commit and before Kafka's next offset acknowledgement. The recovery process checks the broker offset, reconsumes the unacknowledged range, advances the broker offset, and compares the entire recovered projection with the direct simulator result. The command prints the evidence and removes its temporary database and random-named topic. This is at-least-once transport plus an idempotent output sink, not a cross-system exactly-once transaction.

## Limits and production follow-up

Prefill lengths are exact in this synthetic experiment. A real admission controller needs a measured estimate (with calibration/under-estimation tests), capacity proof with concurrent token batching and KV-cache constraints, rate limits and per-tenant service guarantees, and a side-by-side test under equivalent load. This lab has one-dimensional worker slots, no autoscaler, one Kafka partition, and no authentication/production persistence. Upgrade next to observable, real model-serving adapters rather than interpreting the illustrative deltas as deployment guarantees.
