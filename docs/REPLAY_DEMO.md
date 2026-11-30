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
