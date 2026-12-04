# A100 benchmark: CUDA delta byte planes with nvCOMP LZ4

[Lab overview and CPU baselines](README.md) · [Recorded A100 trials](evidence/a100-nvcomp.json) · [Benchmark runner](gpu_nvcomp.py)

Each timestamp contains eight 32-bit integers. This experiment asks whether rearranging the device-resident input before compression repays the extra work. Both encoders use NVIDIA's nvCOMP LZ4 codec. The transformed path first differences adjacent counter samples in each field and moves like byte positions together. Its decoder reverses the plane layout and computes eight unsigned prefix sums to reconstruct the rows.

```mermaid
flowchart TD
    A["Device-resident rows"] --> B["nvCOMP LZ4"]
    A --> C["CUDA delta and byte planes"]
    C --> D["nvCOMP LZ4"]
    B --> E["LZ4 decode"]
    D --> F["LZ4 decode and inverse transform"]
    E --> G["Check every output word"]
    F --> G
```

## What changed on one A100

Each input contained 4,194,304 rows (128 MiB), about three times the A100's 40 MiB L2 cache. An A100-SXM4-80GB ran the shared CUDA transform and nvCOMP 6.1.0.15. Each dataset had three warm-ups and seven timed repetitions per pipeline. All **28 timed round trips** (two datasets × two pipelines × seven repetitions) and all 12 warm-up round trips recovered every input word. The standalone CUDA executable also passed its eight comparisons with an independent CPU implementation, including partially filled tiles.

| Input | Device pipeline | Stored bytes | Raw / stored | Encode, GB/s | Decode and restore, GB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Counters | Direct nvCOMP LZ4 | 134,029,814 | 1.0014× | 6.09 | 48.79 |
| Counters | Delta byte planes + nvCOMP LZ4 | 19,423,619 | 6.9100× | 6.81 | 9.17 |
| Random | Direct nvCOMP LZ4 | 134,791,234 | 0.9957× | 5.54 | 34.61 |
| Random | Delta byte planes + nvCOMP LZ4 | 134,791,226 | 0.9957× | 5.54 | 16.04 |

On counters, organizing the deltas into byte planes reduced the output from 134.0 MB to 19.4 MB and modestly raised encode throughput. Restoring the original rows reduced decode throughput from 48.79 to 9.17 GB/s. On random words, the transform saved eight bytes, and both outputs exceeded the raw input. Choosing a layout therefore depends on the counter structure and how often downstream consumers need to decode it.

### When does the smaller stream pay for the slower read?

Consider reading a compressed counter stream from storage or another device, then restoring it on the A100. The transformed stream saves **114,606,195 transferred bytes**, but its median decode takes **14.64 ms** versus **2.75 ms** for direct LZ4. In a simple serial model, read time is stored bytes divided by effective transfer bandwidth, plus decode time. Dividing the saved bytes by the extra 11.89 ms puts the break-even bandwidth at **9.64 GB/s**. Below that rate the smaller stream wins in this model. Above it the faster direct decode wins. The benchmark timed device-resident decoding. Actual transfers, I/O overhead and concurrent transfer/decode would require a separate measurement.

### Isolated kernel bandwidth

| Isolated operation on counters | Median CUDA event time | Logical read + write | Fraction of catalog bandwidth |
| --- | ---: | ---: | ---: |
| Delta/byte-plane transform | 0.2710 ms | 990.5 GB/s | 48.6% |
| Same-size device copy | 0.1682 ms | 1,596.0 GB/s | 78.3% |

At this size the transform reached 62.1% of the measured copy rate. Those two rows count one logical read and one logical write per original byte. The full codec rates in the first table count each raw byte once and include synchronized API time. [Raw seven-trial results and software versions](evidence/a100-nvcomp.json)

## Reproduce

From the repository root, enter `inference-labs/lossless-ingestion`. Use an NVIDIA GPU with a compatible driver and CUDA Toolkit, including NVRTC. Install the CUDA-major-matched CuPy and nvCOMP Python packages. For CUDA 13:

```sh
python -m pip install cupy-cuda13x==14.2.0 nvidia-nvcomp-cu13==6.1.0.15
python gpu_nvcomp.py --rows 4194304 --warmups 3 --repeats 7 --output gpu-results.json
```

To validate the published summaries on a CPU, install NumPy and run:

```sh
python check_gpu_results.py evidence/a100-nvcomp.json
```

Expected output: `Verified two datasets × 7 trials, all stored sizes, rates and source digests.` The checker regenerates both source inputs, checks the runner and kernel hashes, and recomputes medians, ratios and transfer rates from the recorded trials.

For the NVIDIA A100 80GB **SXM** add `--peak-hbm-gb-s 2039` to report logical read/write throughput as a percent of that SKU's published peak. The PCIe variant has a different peak. [NVIDIA hardware specifications](https://www.nvidia.com/en-us/data-center/a100/)

For the original CPU input length use `--rows 131085`, equivalent to 4,194,720 bytes. The two hosts produce identical rows from MT19937 seed 616. The GPU codec receives one array and manages its own chunks. The CPU lab explicitly frames every 4,096 rows and uses DEFLATE or its custom bitpacker. Their framing overhead and default codec settings differ.

## Timing boundaries

- **Full encode and decode:** Synchronized host wall time around each native nvCOMP call, including Python, internal output allocation and codec metadata. The transformed encode includes its CUDA kernel; transformed decode includes the inverse layout and column-wise prefix sums. Input upload, initial setup, bitstream file I/O, output download and the equality test are outside timing. The reported GB/s uses original uncompressed bytes and decimal units. The ratio uses the actual length of the returned nvCOMP bitstream.
- **Transform and copy:** Paired CUDA events bracket the transform alone and a separate same-size device copy. The transform's logical effective bandwidth is `2 × input bytes / elapsed seconds` for one complete read and one write. Actual HBM traffic can differ due to caches, prior-row rereads and write transactions. The percentage uses the SKU's catalog peak. It is a normalized logical rate, not a memory-controller counter.
- **Corpus and order:** Counters and uniformly random words are generated separately. Each iteration alternates the order of the two encoders and the two event probes. The default 128 MiB input exceeds a full A100's 40 MiB L2. Repeated trials reuse device buffers. Default results retain seven observations per method and dataset following three warm-ups.
- **Validation and output:** Every decode, including warm-ups, checks every word against the original GPU buffer. The JSON output contains each measured iteration, software and hardware versions, dataset and source hashes, and medians. A failed comparison aborts the run before that invocation writes a result file.

The standalone `delta_planes.cu` verifier and the Python runner both use [the same CUDA C++ kernel](delta_planes_kernel.cuh). The verifier compares against an independent host reference at eight lengths, including partial tiles. [NVIDIA nvCOMP Python API](https://docs.nvidia.com/cuda/nvcomp/py_api.html)
