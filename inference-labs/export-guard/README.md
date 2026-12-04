# Export Guard

**Gate a decoder export before promoting it to a serving process.** Export Guard captures a small PyTorch decoder with symbolic batch and sequence dimensions, tests the serialized graph against eager execution, and serves the result with explicit fallback and rejection rules.

A graph can capture successfully at the example shape and still specialize a branch that breaks production traffic. This project records the shape contract next to the captured ATen operations and verifies a reloaded bundle at all four shape corners and an interior point. The failure test adds a sequence-length branch and checks that Dynamo's constraint violation leaves the previously published artifact intact.

| What to look at | What it shows |
| --- | --- |
| [Bundle builder](export_guard/bundle.py) | Strict capture, FX operator inventory, symbolic constraints, checkpoint round trip, numerical gate, atomic promotion |
| [Request contract](export_guard/contract.py) | Independent batch and sequence bounds, with a larger bounded eager region |
| [Regression tests](tests/test_export_guard.py) | Constraint failure, corruption, version mismatch, contract enforcement, and route accuracy |
| [Active GitHub Actions workflow](../../.github/workflows/inference-labs.yml) | The `export` job runs the decoder tests and demo. The `model-fixtures` job reruns the five-family matrix on CPU. The [standalone workflow template](.github/workflows/check.yml) travels with the lab. |

## Hugging Face coverage

Read [How to ship a PyTorch export when prompts change shape](../../docs/pytorch-export-shape-contracts.md) to reproduce the five-model comparison and see how a malformed mask can pass an eager-versus-export parity check.

The [five-family capture matrix](hf-matrix/) runs strict export and round-trip numerical checks for three encoders and two causal decoders. All five one-layer configurations passed. Across 20 held-out model/shape pairs, the maximum FP32 CPU error was zero. [Recorded results](hf-matrix/results.json)

## Run the demo

On Linux with Python 3.12, install the pinned CPU PyTorch build. The demo uses synthetic tokens and local weights.

```sh
cd inference-labs/export-guard
python -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
python -m export_guard demo --bundle artifacts/tiny-decoder.zip
python -m unittest discover -s tests -v
```

The demo's JSON includes the FX operator inventory, symbolic constraints, per-shape error, and selected route. Use `python -m export_guard inspect --bundle artifacts/tiny-decoder.zip` to see the published manifest.

## Verification results

A local run with PyTorch 2.8.0+cpu captured `aten.scaled_dot_product_attention.default` with symbolic batch `[2, 4]` and sequence `[4, 64]`. Eager and serialized graph logits had a maximum absolute difference of **0.0 across the five gate inputs** at the tested FP32 settings. The test case at shape `(2, 29)` exercises a further interior point.

| Demo input | Route | Result |
| --- | --- | --- |
| Batch 4, sequence 64 | Exported graph | Logits of shape `[4, 64, 128]` |
| Batch 1, sequence 40 | Eager fallback | Logits of shape `[1, 40, 128]` |
| Batch 8, sequence 96 | Eager fallback | Logits of shape `[8, 96, 128]` |
| Batch 9, sequence 96 | Reject | Serving limit enforced before model execution |

Run the capture-failure case with dynamic-shape diagnostics enabled.

```sh
TORCH_LOGS=+dynamic python -m unittest discover -s tests -k capture_constraint_failure -v
```

The branch splits the declared sequence range at 32. Strict capture errors because the trace takes one side of that branch. Selecting a narrower range or using explicit exportable control flow requires an updated serving contract and parity verification. Here the failed candidate leaves the current bundle intact.

## Design choices

- **Publish one tested bundle.** The graph, eager weights, and manifest move together with a same-directory atomic rename after round-trip checks. SHA-256 detects damaged payloads. The runtime accepts trusted build outputs and requires the exact PyTorch build version recorded in the manifest.
- **Route before running a model.** Within the graph contract, runtime selects the exported graph. Other admissible shapes use the same checkpoint in eager mode. Oversize, empty, invalid-dtype, and invalid-token requests fail before model execution. Unexpected graph failures propagate to the caller.
- **Capture and runtime lowering have separate roles.** This version exercises graph capture and the reloaded `ExportedProgram.module()` path. For a GPU target, use a separate AOTInductor or Torch-TensorRT compile step and extend the manifest with driver, architecture, toolchain, dtype, and shape-profile requirements. Re-run parity and collect cold-start latency, steady-state p95, and peak memory on each target before promotion. [AOTInductor](https://docs.pytorch.org/docs/2.8/torch.compiler_aot_inductor.html) · [Torch-TensorRT](https://docs.pytorch.org/TensorRT/user_guide/compilation/dynamo_export.html)

Verification covers CPU FP32 graph parity and request routing for a randomly initialized one-block prefill fixture. See the capture and serialization reference. [PyTorch export documentation](https://docs.pytorch.org/docs/2.8/export.html)

## Related deployment work

[Baseten's TensorRT-LLM Engine Builder](https://www.baseten.co/blog/automatic-llm-optimization-with-tensorrt-llm-engine-builder/) and [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) illustrate deployment automation around supported checkpoints and runtimes. This independent project tests the PyTorch shape-contract and artifact-promotion problem on CPU.
