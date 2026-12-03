# Paged KV Decode Attention Lab

A two-stage Triton kernel for single-token grouped-query attention directly over a paged KV cache. It parallelizes long-context decode over KV ranges and merges FP32 softmax partials without gathering a contiguous cache or writing an attention-score matrix to device memory.

| What to review | Where |
| --- | --- |
| Paged loads, tail masks, running softmax and merge | [kernels.py](paged_kv/kernels.py) |
| Page-table validation, GQA mapping and an independent FP64 oracle | [reference.py](paged_kv/reference.py) |
| Shape and GPU capability checks with an explicit PyTorch route | [runtime.py](paged_kv/runtime.py) |
| CUDA-event benchmark with a correctness gate | [CLI](paged_kv/__main__.py) |
| Ragged lengths, max-shift stability, stale page IDs and profile bounds | [CPU tests](tests/test_reference.py) and [CUDA tests](tests/test_cuda.py) |
| GPU code generation without a device | [Offline compiler](paged_kv/compile_kernels.py) |

## Run the verified path

Python 3.10 or later and NumPy are sufficient for the reference checks. Run the following commands from the repository root.

```bash
cd inference-labs/paged-kv-decode-attention
python -m pip install .
python -m unittest discover -s tests -v
python -m paged_kv --length 259 --pages-per-split 2
```

On Python 3.12.16 with NumPy 2.3.5, ten NumPy reference tests passed. Two additional tests verify PyTorch SDPA parity and the logical bandwidth calculation. The seeded demo checks logical lengths **259, 129 and 0**, eight query heads, two KV heads, and nine splits. Maximum absolute error between the NumPy split computation and the FP64 materialized oracle was **2.22e-16**.

## Compile and interpret without a GPU

Triton 3.4.0 produced **12 CUDA binaries** offline. Both kernels compiled for **SM80, SM90 and SM100** with FP16 (D=64, 16-token pages, 9 splits) and BF16 (D=128, 32-token pages, 128 splits). The compilation report includes SHA-256 hashes of the generated binaries. Triton's CPU interpreter also passed output checks against the FP64 oracle for empty, ragged and partially filled caches. These results cover compilation and interpreter execution. Physical GPU parity and performance remain unmeasured.

```bash
python -m pip install 'triton==3.4.0'
python -m paged_kv.compile_kernels
# Install CPU PyTorch 2.8 for this optional test.
TRITON_INTERPRET=1 python -m unittest discover -s tests -p test_triton_interpreter.py -v
```

## Measure on CUDA

Use Linux with an NVIDIA GPU of compute capability 8.0 or later, a compatible CUDA-enabled [PyTorch build](https://pytorch.org/get-started/locally/), and its compatible Triton package. The CLI records the stack versions and device compute capability. Explicit `--backend triton` causes unsupported inputs to fail before benchmarking. Auto mode reports why it selected the materialized PyTorch route.

```bash
python -m unittest discover -s tests -p test_cuda.py -v
mkdir -p reports
python -m paged_kv --device cuda --backend triton --dtype bfloat16 \
  --batch 1 --query-heads 32 --kv-heads 8 --head-dim 128 \
  --length 8192 --pages-per-split 8 --iterations 100 --compare-sdpa > reports/decode.json
```

The harness first checks both CUDA outputs against an FP64 NumPy oracle computed from the rounded inputs. It then warms both backends, alternates run order and records CUDA events around each invocation. It emits raw samples, p50/p95 device time, maximum absolute error and split scratch bytes. Host setup, metadata upload and compilation happen before measurement. The eager baseline gathers logical K/V once per KV head and uses grouped matmul and softmax in FP32. Its timings answer the cost of materialization in this lab. With `--compare-sdpa`, the third timed path gathers the same paged cache and handles ragged padding before calling PyTorch SDPA. Its timing includes the gather and padding. Pass `--peak-gbps` with the specific device's documented decimal GB/s to add a logical-throughput percentage. Logical KV bytes count K and V once per active token and KV head per request. Shared prefixes count once per request. Q/output tensors, metadata and rereads are excluded. Only hardware profiling can establish actual DRAM traffic.

## Design and limits

The query is a single decode token per live sequence. Inputs are `Q[B, Hq, D]`, `K/V[P, Hkv, page_size, D]`, per-request sequence lengths, and a logical-to-physical page table. The scheduler can share read-only prefix pages between requests. Page IDs and lengths are validated on the host. Cache and metadata ownership remain with the caller until attention completes on the active stream.

1. **Read physical KV pages in parallel.** Each program owns one request, query head and split. Lanes load consecutive elements along the head dimension. Logical positions are checked before loading so lanes beyond the end of the sequence never read a partially filled page.
2. **Keep the softmax state in FP32.** Each split retains its maximum logit, rescaled sum of exponentials and rescaled value numerator. When a later page raises the maximum, both running sums are multiplied by `exp(old_max - new_max)`. The merge uses the same recurrence across splits and returns zeros for an empty request.
3. **Trade parallelism for merge traffic.** Longer ranges reduce launch and scratch overhead. Smaller ranges expose additional CTAs when a batch has few query heads. Each split writes `4 * (D + 2)` scratch bytes per request and query head. The CUDA planner uses SM count as a starting point and accepts an explicit split size for profiling.

The CUDA entry point accepts contiguous FP16 or BF16 tensors, page sizes 16 and 32, and head dimensions 32, 64 or 128. Active Q/K/V data and scaled logits must be finite. The production gaps are packed GQA loads for KV reuse, a short-context single-kernel path, CUDA Graph-safe workspace reuse, and direct integration with a changing device-side page table. This lab implements decode attention only. Prefill, KV allocation and eviction, distributed sharding, FP8 and end-to-end serving latency require separate work.

## Arithmetic intensity of single-token decode

For sequence length `L` and head dimension `D`, QK and PV together use about `4 × L × D` FLOPs per query head, counting a multiply-add as two FLOPs. With 32 query heads and eight KV heads, a perfect reuse of each FP16 K and V element across its four associated queries gives `(32 × 4LD) / (8 × 4LD) = 4` FLOP per KV byte. If every query rereads its own full K and V history from DRAM, the ratio is 1 FLOP per KV byte. These are analytical bounds for KV traffic under those two reuse assumptions. Softmax, page-table reads, Q and output traffic, mask overhead and split workspace are excluded.

The CUDA-event harness compares the Triton implementation with an explicit PyTorch gather/matmul reference and optional gather-plus-SDPA path. Each path uses the same paged inputs and passes its own correctness check before timing. An on-device roofline also needs measured DRAM bytes from a hardware profiler.

## Compare GPU generations

Run the same seeded shape and split-size sweep on Ampere A100, Hopper H100 and Blackwell B200 if available. Capture model-independent kernel behavior before adding serving traffic.

| Experiment | Sweep | Evidence to collect |
| --- | --- | --- |
| Low-batch decode | B=1 and 2, context 128 through 8,192, split size 2/4/8/16 | Both stage durations, launch overhead, achieved occupancy |
| Ragged decode | B=16, varying history length up to 8,192 | Page tail behavior, inactive splits, p95 device time |
| KV reuse | Keep Q heads fixed, switch KV head count 32/8/1 | DRAM bytes, L2 hit rate and the impact of rereading shared KV per Q head |
| Merge pressure | D=64 and 128, split size 1/2/8 at a fixed length | Registers per thread, local-memory traffic and split scratch bytes |

Use Nsight Systems for timeline boundaries and Nsight Compute for selective kernel counters. Compare layouts on the same clock/power settings and record driver versions, process sharing and any profiler replay overhead.

```bash
nsys profile -t cuda -o reports/timeline \
  python -m paged_kv --device cuda --backend triton --length 8192 --iterations 10
ncu --kernel-name 'regex:.*(_paged_partials|_merge_partials).*' --launch-count 4 \
  --set basic -o reports/split-kv \
  python -m paged_kv --device cuda --backend triton --length 8192 --iterations 3
```

References [Triton language and compiler](https://github.com/triton-lang/triton), [Triton fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html), [NVIDIA Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html).

## Research references

The logical-to-physical KV page mapping follows the idea described by Kwon et al. in [PagedAttention](https://arxiv.org/abs/2309.06180). Splitting the KV range and merging independently normalized partials follows the technique described in [Flash-Decoding](https://pytorch.org/blog/flash-decoding/). [vLLM](https://github.com/vllm-project/vllm) and [FlashAttention](https://github.com/Dao-AILab/flash-attention) are upstream references. This lab is a standalone implementation and checks operator correctness, offline code generation and a profiling procedure.
