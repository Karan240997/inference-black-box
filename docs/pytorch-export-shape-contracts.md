# How to ship a PyTorch export when prompts change shape

By Sai Karan Kondapalli

A GPT-2 request arrives with eight token IDs and seven attention-mask entries. Both tensors fit comfortably inside a 64-token limit. Should the service run the graph, switch to eager PyTorch, or send the request back? Now consider a harder case. The mask has the right length, but the tokenizer has marked every padding position as a real token. A graph can reproduce eager execution exactly and still give the caller the wrong result.

I used two small CPU experiments to work through those decisions. One turns a decoder into a versioned serving bundle with explicit input limits. The other exports five Hugging Face architectures, then exercises their token and mask inputs. The most revealing result came from deliberately breaking the mask: the exported BERT graph and eager PyTorch agreed exactly on the malformed input, even as the hidden states at real tokens changed.

## How the artifact reaches a worker

In the first experiment the model is a one-block causal decoder with a 128-token vocabulary. It takes a single tensor of token IDs. I chose this small fixture so a developer can exercise the entire release path on a laptop, including a failed replacement. The diagram follows the implementation in the pinned [bundle builder](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/export_guard/bundle.py).

```mermaid
flowchart TD
    weights["Decoder and eager weights"] --> capture["Strict export with symbolic shapes"]
    capture --> saved["Save and reload graph"]
    weights --> reference["Reload eager weights"]
    saved --> compare{"Output and shape checks pass?"}
    reference --> compare
    compare -->|Yes| promote["Replace the bundle atomically"]
    compare -->|No| retain["Keep the previous bundle"]
    capture -->|Constraint failure| retain
```

The builder declares two symbolic dimensions: batch 2–4 and sequence length 4–64. It captures at (3, 34), serializes the graph, and reloads it. It also reloads the eager weights into a fresh model. It compares logits and expected output shape at all four corners of the range plus the capture point. Testing after the round trip exercises the bytes a worker will actually load. The resulting manifest records the PyTorch build, CPU device, input dtype, shape contract, ATen operators, parity results, and SHA-256 hashes of the graph and weights.

Only after those checks pass does the builder assemble a temporary ZIP next to the destination and publish it with `os.replace`. A new reader sees a complete bundle. A worker that already loaded a graph keeps its in-memory model. Fleet rollout, draining workers and switching them back to a prior release require a separate deployment mechanism.

### A candidate that ought to fail

The regression test changes the model: once the sequence exceeds 32 tokens, the new branch adds one to every logit. At the capture length of 34, tracing takes the longer-sequence path. PyTorch produces a guard requiring at least 33 tokens. The declared contract still promises to serve a four-token request, so strict export raises a constraint violation. Accepting the suggested range would remove lengths 4–32 from the exported path. The service could still admit those shapes through eager execution.

The test first publishes a working bundle, attempts the failing build at the same path, and compares the existing bytes before and after. They matched. For this change I would hold the candidate, then either rewrite the branching operation for export or give the narrower graph an explicit routing contract and retest both sides of the boundary at lengths 32 and 33. The sample loader reconstructs a fixed decoder class. A real change to its forward pass also needs a versioned eager implementation, so a fallback request gets the intended model behavior. [Constraint-failure test](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/tests/test_export_guard.py)

## What the worker does with a real shape

The serving policy admits some shapes outside the exported graph's bounds. That gives an occasional single-item request a path through the same weights in eager mode. The routing diagram shows the decision for the one-input decoder. The two-input Hugging Face experiment below uses a separate harness. [Request contract](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/export_guard/contract.py) · [Runtime](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/export_guard/bundle.py)

```mermaid
flowchart TD
    input["Token ID tensor"] --> tensor{"Valid rank, dtype and device?"}
    tensor -->|No| reject["Reject request"]
    tensor -->|Yes| bounds{"Positive shape within serving limits?"}
    bounds -->|No| reject
    bounds -->|Yes| vocab{"Token IDs in vocabulary?"}
    vocab -->|No| reject
    vocab -->|Yes| range{"Shape in export range?"}
    range -->|Yes| exported["Run the exported graph"]
    range -->|No| eager["Run eager with the same weights"]
```

| Batch × tokens | Observed decision | What the caller receives |
| --- | --- | --- |
| 4 × 64 | Exported graph at the upper boundary | Logits of shape (4, 64, 128) |
| 1 × 40 | Eager, because batch 1 is below the exported minimum | Logits of shape (1, 40, 128) |
| 8 × 96 | Eager at the outer serving limit | Logits of shape (8, 96, 128) |
| 9 × 96 | Reject before model execution | A serving-limit error |

An exported-graph exception propagates. Catching every exception and retrying in eager mode would hide a bad release and put extra compute on a busy worker. For this sample the runtime also checks artifact hashes and the exact PyTorch build. It assumes a trusted artifact source. A production release can add provenance verification before a worker opens the bundle.

## Five model families and two ways to break a request

The second experiment captures five randomly initialized, one-layer Hugging Face models. Both inputs receive the same symbolic batch and sequence axes. Sharing the axes expresses a relationship: within one request, the attention mask must describe the same number of examples and positions as the token IDs. The capture uses eager attention, seed 616, and shape (2, 16). Decoder caching is disabled. [Experiment code](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/hf-matrix/matrix.py) · [PyTorch dynamic dimensions](https://docs.pytorch.org/docs/2.7/export.html)

| Output compared after save and reload | Models | Held-out shapes, batch × tokens | Largest absolute FP32 difference |
| --- | --- | --- | --- |
| Final hidden states | BERT, RoBERTa, DistilBERT | 1 × 8, 3 × 12, 4 × 32, 2 × 64 | 0.0 |
| Vocabulary logits | OPT, GPT-2 | Same four shapes | 0.0 |

All 20 comparisons reproduced on CPU. The comparison checks every output element using absolute and relative tolerances of `1e-5`. DistilBERT also emitted a lifted-tensor warning during reload. I would retain that warning with the test result and compare it after a framework upgrade. [Recorded matrix](https://github.com/Karan240997/inference-black-box/blob/64d3bc0049246de9bc2fdc822eee65b6cf670ae6/inference-labs/export-guard/hf-matrix/results.json)

I ran two additional controls on the in-memory exported modules.

**Failure 1. A mask that is too short.** A one-item GPT-2 batch with eight tokens and an eight-entry mask returned logits of shape (1, 8, 257). Removing the last mask entry yielded `Expected input at *args[1].shape[1] to be equal to 8, but got 7`. The right response at an endpoint is to reject the input and identify the mismatched field. Changing execution mode cannot supply the missing mask entry.

**Failure 2. A mask that passes every shape check.** I took a right-padded BERT batch of shape (3, 12), kept its token IDs fixed, and changed three padding entries in the attention mask to ones. Here are the largest absolute differences in the final hidden states, measured **only at real token positions**.

| Comparison | Observed difference |
| --- | ---: |
| Eager vs. exported BERT, both given the same wrong mask | 0.0 |
| Exported BERT, correct mask vs. wrong mask | 0.00349635 |

This is a deterministic counterexample for this fixture. The change has no downstream accuracy interpretation for random weights. It does tell us why backend parity alone cannot certify a tokenizer or collator. I would retain a golden input containing raw text, expected token IDs, and the expected mask. That test belongs upstream of either execution path. For a production padding check, compare outputs at real tokens with a correctly masked reference.

## Reproduce the release checks

Use Linux, Git and Python 3.12. The following reproduces this article's run with CPU PyTorch 2.7.1 and Transformers 4.49.0. The lab README also documents a separate PyTorch 2.8.0 run of the one-input decoder. Each bundle requires the exact PyTorch build used to create it. Model weights and input data are generated locally.

```bash
git clone https://github.com/Karan240997/inference-black-box.git
cd inference-black-box
git checkout 64d3bc0049246de9bc2fdc822eee65b6cf670ae6
cd inference-labs/export-guard
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install transformers==4.49.0
python -m export_guard demo --bundle artifacts/tiny-decoder.zip
python -m unittest discover -s tests -v
cd hf-matrix
python matrix.py
python - <<'PY'
import json
from pathlib import Path
result = json.loads(Path("results.json").read_text())
models = result["models"]
assert set(models) == {"BERT", "RoBERTa", "DistilBERT", "OPT", "GPT-2"}
for name, record in models.items():
    assert record["status"] == "pass", (name, record)
    assert len(record["max_abs_error_by_shape"]) == 4, name
print("Passed all 20 held-out comparisons.")
PY
```

The bundle demo reproduced zero maximum absolute logit error on its five inputs. All eight bundle tests passed, including the intentional capture failure. The matrix script records individual model failures in `results.json` and can still exit normally. The final assertions turn a missing or failed family into a failing release check.

<details>
<summary>Run both mask failures from the hf-matrix directory</summary>

```bash
python - <<'PY'
import torch
from matrix import FirstOutput, build_models, inputs

torch.set_num_threads(1)

def capture(family):
    torch.manual_seed(616)
    model_class, config = build_models()[family]
    config._attn_implementation = "eager"
    model = FirstOutput(model_class(config)).eval()
    axes = {
        0: torch.export.Dim("batch", min=1, max=8),
        1: torch.export.Dim("sequence", min=4, max=64),
    }
    program = torch.export.export(model, inputs(2, 16),
                                  dynamic_shapes=(axes, axes), strict=True)
    return model, program.module()

with torch.no_grad():
    bert, graph = capture("BERT")
    tokens, mask = inputs(3, 12)
    exposed = torch.ones_like(mask)
    real = mask.bool()
    correct = graph(tokens, mask)[real]
    wrong = graph(tokens, exposed)[real]
    eager_wrong = bert(tokens, exposed)[real]
    print("padding positions exposed:", (mask != exposed).sum().item())
    print("eager vs export, same wrong mask:", (eager_wrong - wrong).abs().max().item())
    print("correct vs wrong mask:", (correct - wrong).abs().max().item())

    _, graph = capture("GPT-2")
    tokens, mask = inputs(1, 8)
    print("valid GPT-2 output shape:", tuple(graph(tokens, mask).shape))
    try:
        graph(tokens, mask[:, :-1])
    except RuntimeError as error:
        print(error)
    else:
        raise AssertionError("Expected a mask length mismatch")
PY
```

</details>

## What would justify shipping on a GPU?

I would approve this CPU artifact as a reference implementation for input routing and output checks. A production GPU engine changes the questions. Lowering the graph with Torch-TensorRT introduces a target engine, precision and supported shape profiles. TensorRT-LLM adds serving decisions such as prefill scheduling and KV-cache allocation. Both GPU paths need separate measurements. [TensorRT-LLM attention and batching](https://nvidia.github.io/TensorRT-LLM/features/attention.html) · [Compiling an exported program with Torch-TensorRT](https://docs.pytorch.org/TensorRT/user_guide/compilation/dynamo_export.html)

| Production decision | Experiment I would run | Evidence that changes the decision |
| --- | --- | --- |
| Is the engine correct for the deployed model? | Pin checkpoint, tokenizer, GPU architecture, build versions, precision and shape profile. Replay held-out prompts at boundaries, with left and right padding where supported. Check first-step logits and a short cached decode against eager. | Hold the release for new correctness failures. Record precision-specific tolerances and investigate disagreements near the top token before changing them. |
| Is the faster path helping users? | Replay the same arrival times and prompt/output lengths against baseline and candidate. Warm both engines. Count errors, timeouts and completions. Report p50/p95 time to first token, inter-token latency, output tokens/s and peak device memory by length and route. | A traffic mix dominated by short prompts can hide slow long prompts. Inspect each group and the overall result at the same offered load before increasing traffic. |
| Does it deliver work efficiently? | Read cumulative GPU energy at the start and end of the steady-state window on supported hardware. Convert the difference from mJ to joules and divide completed output tokens by those joules. Compute cost per million output tokens separately from elapsed time and the instance rate. [NVIDIA energy counter](https://docs.nvidia.com/fleet-intel/latest/data-collection-rationale/) | A lower-power run that misses the latency objective is a different operating point. Compare efficiency only for runs meeting the same service objective and accounting boundary. |
| Can the release be reversed? | Keep the previous immutable engine and tokenizer pair addressable. Shadow or canary the candidate. Monitor graph errors, fallback fraction, queue wait and user-visible latency by bundle version. | Stop the rollout and route new traffic to the previous pair if agreed limits are crossed. Drain in-flight requests before retiring a worker. |

For the original eight-token request, the decision is simple: send a precise error for a seven-entry mask. The more expensive mistake is accepting a well-shaped mask that changes what the model sees. A release decision needs evidence about both.
