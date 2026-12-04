# Inference engineering labs

Choose a deployment decision below. Run commands from the linked lab directory after installing its documented dependencies. The [PyTorch export walkthrough](../docs/pytorch-export-shape-contracts.md) is a worked example of when to promote an artifact and when to keep an eager fallback.

| Decision | Evidence and its scope | First check |
| --- | --- | --- |
| [Promote an exported decoder](export-guard/) | Shape constraints, eager parity and artifact integrity. The [Hugging Face matrix](export-guard/hf-matrix/) tests four held-out shapes each for BERT, RoBERTa, DistilBERT, OPT and GPT-2 on CPU. | `python -m unittest discover -s tests -v` |
| [Fuse bias addition and ReLU](fused-bias-relu/) | For a 2,048 × 8,192 FP16 activation, fusion removes a 32 MiB write and a 32 MiB read. This is calculated intermediate traffic. The [harness](fused-bias-relu/benchmark.cpp) measures latency on a GPU. | Build per the lab instructions. Use `./bias_relu_bench --cpu-check` for host checks or `--check` on a GPU. |
| [Split a paged decode across blocks](paged-kv-decode-attention/) | Two [Triton kernels](paged-kv-decode-attention/paged_kv/kernels.py) combine FP32 softmax partials. [Reference tests](paged-kv-decode-attention/tests/test_reference.py) cover empty sequences and page boundaries. | `python -m paged_kv --length 259 --pages-per-split 2` |
| [Calibrate groupwise INT4](quantization-study/) | [Seed-level results](quantization-study/results.json) show a 45–52% reduction in normalized output error on held-out activations across three synthetic layers. | `OPENBLAS_NUM_THREADS=1 python study.py` |
| [Shard the residual stream](tp-sp-activation-study/) | [Two-process results](tp-sp-activation-study/results.json) show the 1,024-token input residual falling from 512 to 256 KiB per rank. All nine cases matched the dense MLP within tolerance. | `OPENBLAS_NUM_THREADS=1 python study.py` |
| [Choose a denoiser layout](diffusion-layout/) | [Paired CPU timings](diffusion-layout/results.json) over six seeds gave 16.90 ms for baseline versus 17.19 ms for channels-last on a four-step trajectory. | `python study.py` |
| [Compress an input stream](lossless-ingestion/) | [60 CPU trials](lossless-ingestion/results.csv) compare bitpacking and DEFLATE. The [separate A100 study](lossless-ingestion/GPU_BENCHMARK.md) includes both encoding and exact restoration for a 128 MiB input. | `python check_gpu_results.py evidence/a100-nvcomp.json` checks saved observations on CPU. |

The [active repository workflow](../.github/workflows/inference-labs.yml) shows the dependency versions and which checks run on CPU. The [Monte Carlo](../gpu-labs/asian-option-pricer/), [cuTile](../gpu-labs/cutile-scenario-pnl/) and [boosted-tree](../gpu-labs/boosted-tree-scoring/) labs cover quantitative GPU workloads.
