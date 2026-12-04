# Reading RTL synthesis evidence through MCP

An engineer changes an adder, then asks an assistant whether the new RTL uses fewer cells. An old report can contain a perfectly plausible answer for the wrong revision. This local MCP server compares two fixed RTL experiments only when their recorded source and flow fingerprints match the files on disk. Its two tools read a precomputed report. A separate command runs synthesis and publishes a new snapshot.

## Measured example

[Two combinational Verilog implementations](rtl/adders.v) add two unsigned 8-bit inputs and return a 9-bit result. One uses the Verilog addition operator. The other spells out a ripple-carry chain. Yosys 0.71, revision `b4c586fd3`, synthesized each top with the same generic [flow](flow.ys). Its SAT-based [equivalence check](equiv.ys) proved all nine output bits equivalent.

| Top | AND cells | OR cells | XOR cells | Generic cells |
| --- | ---: | ---: | ---: | ---: |
| Addition operator | 23 | 11 | 15 | 49 |
| Ripple carry | 15 | 7 | 15 | 37 |

The ripple implementation used eight fewer AND cells and four fewer OR cells. Its XOR count stayed at 15. The comparison returns these signed differences in `ripple_minus_operator_by_type`, including any cell type that appears in only one report. The differences sum to the change in total generic cells. Area, delay and power would require a target cell library and constraints. Both implementations are educational fixtures. The [evidence snapshot](evidence.json) includes the cell histograms, design statistics, Yosys revision, input hashes and proof outcome.

## Run the two-tool demo

From this directory with Python 3.12, install the official MCP Python SDK. The checked-in snapshot lets you run the demo without a synthesis tool or model API key.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

The [client](demo.py) starts the [server](server.py) over stdio, negotiates the MCP session, enumerates its tools, and calls them for structured results. A compatible MCP host can launch the same server with the virtual environment's Python executable and the absolute path to `server.py`.

| Tool | Arguments | Output |
| --- | --- | --- |
| `inspect_synthesis` | `{"experiment":"operator"}` or `{"experiment":"ripple"}` | Freshness, tool revision, generic cell counts and report hash |
| `compare_adders` | `{}` | Total and per-type cell-count differences (ripple minus operator) and proven output-bit count, or a withheld comparison |

## Regenerate and test a bad change

```sh
python -m pip install yowasp-yosys==0.71.0.0.post1285
python capture.py --yosys yowasp-yosys
YOSYS=yowasp-yosys python -m unittest -v
```

Native Yosys also works via `--yosys yosys`. The capture command hashes the staged RTL and both Yosys scripts, reads `stat -json` for each top, and replaces the previous receipt after `equiv_status -assert` passes. It strips the compiler build path from the Yosys banner. Different tool revisions or passes can produce different generic cell counts.

The [tests](test_reports.py) exercise an actual MCP client plus missing, stale and modified reports. One deliberately inverts the carry output in a temporary checkout and reruns synthesis. Equivalence fails, the old receipt stays byte-for-byte intact, and a comparison against the changed RTL is withheld. This last test requires Yosys. Other checks use the checked-in capture.

The source/flow fingerprint detects stale inputs. The report digest detects accidental edits. Both assume a trusted local checkout. The server accepts only the two experiment names and exposes no shell or synthesis command. This project implements an independent hardware-tool integration. Model reasoning, LLM cost, multi-day agent planning and production EDA operation were outside this experiment.
