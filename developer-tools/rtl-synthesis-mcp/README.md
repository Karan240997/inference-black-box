# Comparing RTL synthesis reports through MCP

Two Verilog adders compute the same nine-bit result. Does writing out the carry chain change what Yosys synthesizes? The [MCP server](server.py) lets a client inspect the two designs and compare their generic cells. It checks that the reports still match the RTL and synthesis scripts on disk before returning a difference.

## Read the result

Both designs add two unsigned eight-bit inputs. Yosys 0.71 (`b4c586fd3`) ran the same [synthesis flow](flow.ys) on each [adder](rtl/adders.v). The [equivalence check](equiv.ys) proved that all nine output bits agree for every input pair.

| Generic Yosys cell | Addition operator | Explicit ripple carry | Ripple minus operator |
| --- | ---: | ---: | ---: |
| AND | 23 | 15 | −8 |
| OR | 11 | 7 | −4 |
| XOR | 15 | 15 | 0 |
| **Total** | **49** | **37** | **−12** |

The ripple design used 12 fewer generic cells in this flow. All of the difference came from AND and OR cells. Estimating physical area, timing or power would require a target technology and constraints. The [recorded results](evidence.json) include the histograms, tool revision, input hashes and proof outcome.

## Follow a tool call

```mermaid
flowchart TD
    A["RTL and two Yosys scripts"] --> B["capture.py: synthesize and prove equivalence"]
    B -->|"Proof passes"| C["evidence.json"]
    D["MCP client over stdio"] --> E["Read-only Python server"]
    C --> E
    A -->|"Current file hashes"| E
    E -->|"Fresh reports and nine proven bits"| F["Return total and per-type differences"]
    E -->|"Stale inputs or incomplete evidence"| G["Withhold comparison"]
```

Only [capture.py](capture.py) launches Yosys. A failed proof keeps the previous snapshot intact. On a client request, [reports.py](reports.py) checks the input hashes and report digests. These checks assume a trusted local checkout. Both reports must be fresh, use the same generator and have a passing nine-bit equivalence result for the comparison to proceed.

| MCP tool | Input | What the client receives |
| --- | --- | --- |
| `inspect_synthesis` | `{"experiment":"operator"}` or `{"experiment":"ripple"}` | For a fresh report, the top module, tool revision, cell histogram and report hash. Otherwise a status such as `stale`. |
| `compare_adders` | `{}` | For the checked-in pair, `status: comparable`, a total difference of `-12`, signed per-type differences and nine proven bits. When checks fail, a `withheld` status and the reason or input states. |

## Reproduce the comparison

From the repository root, use Python 3.12 to start the [demo client](demo.py). It launches the server over stdio, initializes a session, lists both tools and calls each one. This path uses the checked-in capture and runs without an LLM or a Yosys installation.

```sh
cd developer-tools/rtl-synthesis-mcp
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

To repeat the full verification from the same directory and environment, install the Yosys version used by CI. The diff checks that regeneration yields the committed snapshot.

```sh
python -m pip install yowasp-yosys==0.71.0.0.post1285
python capture.py --yosys yowasp-yosys
git diff --exit-code -- evidence.json
YOSYS=yowasp-yosys python -m unittest -v
```

## How the change was developed and verified

Codex helped write the regression test for a cell type present in only one design, then extend the comparison to report per-type changes. The fixture asks for differences of `A: −5`, `B: 0` and `C: +1`. Against the [earlier implementation](https://github.com/Karan240997/inference-black-box/blob/eaac8f94a53282812493593c6cac594b9678aed4/developer-tools/rtl-synthesis-mcp/reports.py), the test fails because the per-type field is absent. The [implementation and test change](https://github.com/Karan240997/inference-black-box/commit/7bc35090a95a808cf0376ba4be521f6d80b3e9a2) computes the difference across the union of cell types and verifies that those differences sum to the total.

The [GitHub Actions workflow](../../.github/workflows/rtl-synthesis.yml) runs on pushes and pull requests that touch this project or its workflow. It regenerates the snapshot, checks it for drift, and runs all **eight tests**. The [recorded CI job](https://github.com/Karan240997/inference-black-box/actions/runs/47287455054/job/144887473202) passed both regeneration and the full suite.

| [Test suite](test_reports.py) | Count | What it checks |
| --- | ---: | --- |
| Snapshot and comparison tests | 6 | Missing snapshot, missing variant, changed report, changed flow, incomplete proof and per-type differences. |
| Failed synthesis proof | 1 | Inverting the carry bit in a temporary checkout makes equivalence fail. The prior snapshot remains byte-for-byte intact and the comparison is withheld. Requires Yosys. |
| Live MCP client session | 1 | Starts the server, lists and calls both tools, checks their structured outputs and exercises invalid, stale and missing inputs. |
