# Inference engineering labs

These small experiments address six decisions an inference engineer faces when deploying a model. Each directory includes the implementation, a reproducible check, and the limits of its results.

| Decision | Evidence to inspect | Run from the project directory |
| --- | --- | --- |
| [Fuse bias addition with ReLU](fused-bias-relu/) | [CUDA C++ kernel](fused-bias-relu/bias_relu.cu) and [parity and timing harness](fused-bias-relu/benchmark.cpp) compare one launch with two separate operations. | Build with the [lab instructions](fused-bias-relu/) and run `./bias_relu_bench --check` on a CUDA GPU. |
| [Promote a graph or keep eager fallback](export-guard/) | [Eight regression tests](export-guard/tests/test_export_guard.py) exercise shape constraints, parity and artifact integrity for one decoder. | `python -m unittest discover -s tests -v` after installing CPU PyTorch |
| [Partition paged decode across thread blocks](paged-kv-decode-attention/) | [Triton kernels](paged-kv-decode-attention/paged_kv/kernels.py) use per-split FP32 softmax state. [Reference tests](paged-kv-decode-attention/tests/test_reference.py) cover page boundaries and empty sequences. | `python -m paged_kv --length 259 --pages-per-split 2` after installing NumPy |
| [Select channel scaling for groupwise INT4](quantization-study/) | [Seed-level results](quantization-study/results.json) retain the baseline and calibrated errors on held-out inputs. | `OPENBLAS_NUM_THREADS=1 python study.py` after installing NumPy |
| [Partition the residual stream across ranks](tp-sp-activation-study/) | [Two-process measurements](tp-sp-activation-study/results.json) report each input and output residual and check parity against a dense MLP. | `OPENBLAS_NUM_THREADS=1 python study.py` after installing NumPy |
| [Choose a layout for a conditional denoiser](diffusion-layout/) | [Paired timings and numerical drift](diffusion-layout/results.json) across six CPU runs on a small randomly initialized model. | `python study.py` with CPU PyTorch and Diffusers |

[Hugging Face capture matrix](export-guard/hf-matrix/) extends the graph-export study to BERT, RoBERTa, DistilBERT, OPT and GPT-2. The harness checks four held-out shapes per model.

The GPU path includes optional parity checks and a CUDA-event timing harness. Published measurements include CPU numerics and timing, interpreter verification and offline code generation. On-device timings require a physical GPU.

## Input preparation

[Lossless telemetry ingestion](lossless-ingestion/) compares frame-local bitpacking with DEFLATE on original rows and on delta byte planes. Rebuild the CPU tests, inspect all 60 CPU trials, or [compare nvCOMP pipelines on one A100](lossless-ingestion/GPU_BENCHMARK.md) using the measured 128 MiB device workload.
