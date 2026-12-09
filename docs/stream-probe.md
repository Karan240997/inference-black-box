# Streaming incident: a faster first chunk kept users waiting

## Reproduce

```sh
python3 -m inference_black_box.stream_probe
python3 -m unittest discover -s tests -v
```

Two fixture paths receive the same four offers at elapsed times 0, 20, 40 and
60 ms, each evaluated from its own offer clock. The deadlines are inclusive:
first visible text at 150 ms and a successful completion at 300 ms.

| Fixture | p95 first text (n) | p95 first visible (n) | Both deadlines / offered |
| --- | ---: | ---: | ---: |
| Early hidden text | 110 ms (3) | 210 ms (3) | 1/4 |
| Earlier visible text | 150 ms (4) | 150 ms (4) | 3/4 |

In the second fixture, the last request reaches visible text at 150 ms but
finishes at 310 ms. It misses the joint objective. A separate control releases
text at 85 ms and receives a provider error; it also never completes. Rejects
remain in offered load but are not assigned an artificial latency.

## What the adapter does

The adapter feeds raw byte fragments through SSE frame parsing. UTF-8, LF, CR,
CRLF, multiline data fields, comments and an incomplete final frame have
explicit tests. Time is attributed to the chunk in which a frame can be
dispatched, not to the first byte of that frame. Frames have a size limit.
The normalized JSON contract has metadata, hidden reasoning, visible text,
explicit successful or length-limited terminal events, and provider errors.
Reject, cancel and transport error are distinct transport outcomes. Clean EOF
alone is not a success. Output includes timing and bounded outcome labels,
not text. The recording clock is monotonic and never resets at stream start.

## Operator decision

Compare both deadlines across the whole offer population before changing a
routing policy. “First text” here means the first nonempty reasoning **or**
visible delta, not the first socket byte, token, nor browser paint. Production
verification needs a real parser for the selected provider, client release
instrumentation, fixed inputs and load, and independent failure attribution.
This command uses an offline, synthetic normalized protocol and does not
exercise a provider SDK, retries, Kafka, a GPU, or the hosted console.

[WHATWG SSE framing](https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream)

### Diagnose an offered request that missed

The CLI partitions every offer into exactly one `deadline_outcomes` bucket.
No visible answer takes precedence over no completion; only completed answers
can be late on one or both deadlines. The separate `terminal_statuses`
histogram distinguishes rejects, transport/provider errors, cuts and normal
stops without inventing completion times.

| Synthetic policy | On time | No visible answer | Visible, no completion | Visible late only | Completion late only | Both late |
|---|---:|---:|---:|---:|---:|---:|
| Early hidden | 1 | 1 | 0 | 2 | 0 | 0 |
| Earlier visible | 3 | 0 | 0 | 0 | 1 | 0 |

The second policy's late stop is a different investigation from the first
policy's two late visible outputs. First look at post-first-output work for
the former, and wait to visible text for the latter. The buckets identify the
symptom, not whether the root cause sits in the queue, model, or transport.
Completion here means the fixture's successful protocol stop, not HTTP EOF
or UI paint. No live model or hardware runs are implied.

### Verify the transport boundary on a real socket

```sh
python3 -m inference_black_box.loopback_probe
```

This starts a temporary localhost HTTP/1.1 server and sends six independent
offers through it. The server emits synthetic SSE, not model output. The
client deliberately reads in small fragments and separately verifies the
declared HTTP body length. It attributes visible text to incremental receipt
and keeps that observation even when the response cannot count as complete.

| Response | Classification | Counts as complete? |
| --- | --- | --- |
| Visible text, stop, complete body | completed | Yes |
| HTTP 503, before text | rejected | No |
| Visible text, clean body EOF, no stop | incomplete | No |
| Visible text, body shorter than declared | transport_error | No |
| Visible text and stop, body shorter than declared | transport_error | No |
| Visible text, explicit error, complete body | provider_error | No |

The stop time remains the protocol timestamp, but is only accepted after
the HTTP body passes the length check. In a rollout, keep both signals:
visible output can be fast even if users receive an interrupted answer.
Payloads and absolute request identifiers do not enter the report. This
fixture verifies fixed-length loopback HTTP only; it does not cover HTTP/2,
chunked framing, client cancellation, live providers, model latency or the
hosted console. The displayed wall times are not a speed benchmark.

Open `web/transport-report.html` directly from a checkout for the offline
operator view. Regenerate it with `python3 -m inference_black_box.transport_report
> web/transport-report.html` from the repository root. The report omits elapsed
timings so CI can compare it byte for byte.
