# Inference Black Box: operator walkthrough

The replay console answers an operational question: under the same traffic and
worker schedule, which policy actually delivers a first generated token by each
request's deadline? It is a simulated incident, not a benchmark of an LLM.

## Run the console

Open `web/index.html` in a browser. The generated `web/replays.js` asset supports
offline use, so there is no package install, cloud account, CDN, or API key to
show the demo. In an HTTP deploy, `web/` is the static document root. The console
can also read the identically generated `replays.json` over HTTP when the classic
script is unavailable.

## Four-minute walkthrough

1. **Start with Worker loss.** Both schedulers see 72 requests, the same seed,
   three workers, and the same simulated outage from 910 to 1,810 ms. Ask the
   audience which policy performed better from p95 alone.
2. **Read the denominator.** In this recorded run FIFO p95 is 896 ms over 46
   token-producing requests; deadline-aware p95 is 415 ms over 42. The latter
   still produced *fewer* first tokens total. On-time delivery was 17/72 versus
   42/72. The trade-off is serving fewer requests late versus using capacity for
   work still able to meet its deadline.
3. **Scrub the shaded outage interval.** The cards always measure the whole
   replay through 2,800 ms. The current-time counts, plot highlight, and event
   lists move with the scrubber. Change **Plot** to **Queue depth** to see
   waiting requests while the outage is in progress; in-flight work is excluded.
4. **Open the Request Inspector.** Select **Different outcomes** and a tenant.
   Pick a request and compare its arrival, deadline, first-token time and all
   recorded scheduling events on both sides. A late token and no token are
   separately labeled; neither counts as on time.
5. **Run the controls.** Traffic burst isolates the overload without worker
   loss. Steady traffic is the control: for this seed both policies deliver
   39/40 on time and show the same first-token p95. The comparison is scenario
   evidence, not a claim that one policy universally wins.

![Worker-loss replay of 72 offers. FIFO delivered 17 on time and 29 late, with 26 receiving no token by the cutoff. Deadline-aware admission delivered 42 on time and zero late, leaving 30 without a token.](images/worker-loss-outcomes.svg)

Counts come from the [seed-23 browser fixture](../web/replays.json) at the 2,800 ms cutoff. A token delivered late still enters the p95 sample.

## Use in review

- **If p95 goes down, ask who disappeared from its denominator.** Use offered
  attainment, cohort outcomes, counts, and oldest waiting age alongside p95.
- **If one tenant improves, ask what happened to the other tenant.** Compare
  within-cohort on-time totals, not just the aggregate.
- **If the queue empties, ask how.** A start, rejection, and an expiry all
  change queue/traffic signals differently. Request traces explain the difference.
- **If the aggregate looks healthy, inspect failure/retry scenarios.** The
  queue age at the cutoff does not measure the largest age during the incident;
  the status and event views disclose what is still unresolved.
- **What to measure next:** real worker service distributions and token counts,
  per-tenant offered load and latency windows, retry behavior at the real
  transport boundary, and timeout/rejection error budgets. This console does
  not claim production speed, GPU utilization, or cloud deployment.

## Browser regression

Install Playwright and its Chromium, then run `python tests/browser_smoke.py`
from the repository. The test disables networking and exercises the bundled
app at desktop and mobile widths. Set `CHROMIUM_BINARY` to an existing Chromium
executable if the runner uses one, or `SCREENSHOT_DIR` to a preexisting directory
to capture the tested pages.

## Scheduling and measurement rules

- Both schedulers have the same bounded queue and worker slots. FIFO starts requests in arrival order. The deadline policy admits work predicted to reach a first token in time, orders feasible requests by deadline, and promotes the oldest feasible request once it reaches the aging threshold. A worker remains occupied until decode completes. Dispatch follows all events at the same timestamp.
- An interrupted attempt may retry once through the queue before a first visible token. After that token, losing a worker marks a failed stream. Request IDs group attempts, and stale emissions from an abandoned attempt cannot create another visible token.
- The reducer deduplicates events and applies an inclusive event-time cutoff. On-time delivery includes a token exactly at the deadline. P95 uses nearest rank among requests with a first token; a request still queued stays in offered load. Oldest waiting age is measured at the cutoff. A stream can meet its first-token deadline and later fail.
- In the seed-23 worker-loss case, FIFO versus deadline scheduling delivered on-time tokens to 14/57 versus 34/57 standard requests and 3/15 versus 8/15 premium requests. A regression fixture reverses the percentile ranking: p95 of 150 ms with 2/4 on time, versus 190 ms with 3/4 on time. Check the denominator before picking a policy.

### Sensitivity to early service estimates

Run these commands from the repository root. Each pair shares arrivals and actual service durations. Only the estimate available at admission changes.

```sh
python3 -m inference_black_box.bench --scenario worker_loss --seeds 50
python3 -m inference_black_box.bench --scenario baseline --seeds 50 --estimate-bps 10000 13000 20000
```

| Worker-loss seeds 0–49 | Median change in on-time first tokens vs. FIFO |
| --- | ---: |
| Prefill underestimated by 30% | +30.56 percentage points |
| Exact estimate | +34.72 percentage points |
| Prefill overestimated by 30% | +33.33 percentage points |

With the low estimate, the deadline policy delivered 129 late first tokens across the 50 outage seeds. In steady traffic, exact estimates tied FIFO in all 50 seeds. With estimates 30% too high, deadline admission lost 20 seeds and tied 30. These paired simulations test sensitivity within one fixture family. Real serving would also need calibrated service distributions, concurrent batching, KV-cache limits and tenant-level SLOs.

### Audit the queue-aging trade-off

Compare the admitted-work dispatch thresholds without changing traffic, worker
loss, or estimator precision. At 0 ms every feasible queued request is ranked
by ingress age. At 2,801 ms, no request can age into promotion within this
2,800-ms replay. FIFO is the unchanged control.

```sh
python3 -m inference_black_box.bench --scenario worker_loss --seeds 50 --estimate-bps 10000 --aging-ms 0 240 2801
```

| Aging threshold | Standard on time / offered | Premium on time / offered | Peak queued age, standard / premium |
| --- | ---: | ---: | ---: |
| 0 ms | 1,670 / 2,691 | 369 / 909 | 450 / 244 ms |
| 240 ms (default) | 1,595 / 2,691 | 472 / 909 | 443 / 242 ms |
| 2,801 ms (no promotion within replay) | 1,565 / 2,691 | 530 / 909 | 468 / 240 ms |
| FIFO control | 647 / 2,691 | 185 / 909 | 1,009 / 957 ms |

Compared with no promotion, the default serves 30 more standard requests on
time, but 58 fewer premium requests. That trade-off disappears in the median
paired change versus FIFO, which is identical for these two thresholds. Peak
queued age is time since original ingress sampled at queue departure or the
cutoff, including expired and retrying requests. It is **not** cumulative time
spent in the queue or the age of the oldest request at the end only. Rejected
requests never enter the queue, but remain in every on-time denominator.
Aging cannot rescue an infeasible deadline, create worker slots, or guarantee
bounded waits; choose a policy against both tenants' SLOs using a real workload
before rollout. No scheduler default or browser fixture changes here.

### Set an explicit gate before comparing policies

Apply illustrative floors of 58% standard and 51% premium on-time first
tokens out of offered requests, and caps of 450 ms and 250 ms on their
respective peak queued ingress ages. These are example review thresholds,
not proposed production SLOs.

```sh
python3 -m inference_black_box.bench --scenario worker_loss --seeds 50 --estimate-bps 10000 \
  --tenant-gate standard:5800:450 --tenant-gate premium:5100:250 --aging-ms 0 240 2801
```

| Aging | Standard | Premium | Decision |
| --- | --- | --- | --- |
| 0 ms | Pass | On-time miss: 369 / 909 | Hold |
| 240 ms | Pass | Pass | Pass this replay |
| 2,801 ms | Queue cap miss: 468 > 450 ms | Pass | Hold |

Use one gate per tenant in `TENANT:MIN_ON_TIME_BPS:MAX_QUEUE_MS` format.
Threshold comparisons are inclusive and use exact offered counts, not rounded
percentages. A tenant with no eligible observations for a measure cannot pass
it. The gate evaluates the deadline candidate; FIFO remains a reference. The
floor is pooled within each tenant over the chosen seeds, not a guarantee on
every seed. Gate results are diagnostic by default. Add `--require-pass` to
return exit 1 if any selected configuration fails; JSON still goes to stdout.
To enforce a single choice, select one aging threshold and one estimate.
Omitting the gate retains the original benchmark output.

### Optional Kafka and SQLite recovery check

Use a disposable local Kafka broker with topic creation and deletion enabled. The probe creates and removes its own topic and temporary database. From the repository root:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-kafka.txt
.venv/bin/python -m inference_black_box.kafka_probe check --bootstrap 127.0.0.1:9092
```

The probe delivers synthetic events out of order and duplicates one at a new offset. It kills the consumer after SQLite's second commit but before its Kafka offset acknowledgment. On restart, it reconsumes that prefix and compares the entire projection to the direct simulator result. Duplicate bytes are idempotent, conflicting bytes roll back, and an incomplete prefix cannot be read as complete. This exercises at-least-once delivery to an idempotent sink on a single local partition. The browser continues to use the generated fixture.

For the independent experiment that separates first text from first **visible** text, see the [streaming probe](stream-probe.md).
