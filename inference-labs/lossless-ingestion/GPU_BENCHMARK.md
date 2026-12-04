# How to compare a CUDA preconditioner with nvCOMP LZ4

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

## Reproduce

Use an NVIDIA GPU with a compatible driver and CUDA Toolkit, including NVRTC. Install the CUDA-major-matched CuPy and nvCOMP Python packages. For CUDA 13:

```sh
python -m pip install cupy-cuda13x nvidia-nvcomp-cu13
python gpu_nvcomp.py --rows 4194304 --warmups 3 --repeats 7 --output gpu-results.json
```

For the NVIDIA A100 80GB **SXM** add `--peak-hbm-gb-s 2039` to report logical read/write throughput as a percent of that SKU's published peak. The PCIe variant has a different peak. [NVIDIA hardware specifications](https://www.nvidia.com/en-us/data-center/a100/)

For the original CPU input length use `--rows 131085`, equivalent to 4,194,720 bytes. The two hosts produce identical rows from MT19937 seed 616. The GPU codec receives one array and manages its own chunks. The CPU lab explicitly frames every 4,096 rows and uses DEFLATE or its custom bitpacker. Their framing overhead and default codec settings differ.

## Timing boundaries

- **Full encode and decode:** Synchronized host wall time around each native nvCOMP call, including Python, internal output allocation and codec metadata. The transformed encode includes its CUDA kernel; transformed decode includes the inverse layout and column-wise prefix sums. Input upload, initial setup, bitstream file I/O, output download and the equality test are outside timing. The reported GB/s uses original uncompressed bytes and decimal units. The ratio uses the actual length of the returned nvCOMP bitstream.
- **Transform and copy:** Paired CUDA events bracket the transform alone and a separate same-size device copy. The transform's logical effective bandwidth is `2 × input bytes / elapsed seconds` for one complete read and one write. Actual HBM traffic can differ due to caches, prior-row rereads and write transactions. The percentage uses the SKU's catalog peak. It is a normalized logical rate, not a memory-controller counter.
- **Corpus and order:** Counters and uniformly random words are generated separately. Each iteration alternates the order of the two encoders and the two event probes. The default 128 MiB input exceeds a full A100's 40 MiB L2. Repeated trials reuse device buffers. Default results retain seven observations per method and dataset following three warm-ups.
- **Validation and output:** Every decode, including warm-ups, checks every word against the original GPU buffer. The JSON output contains each measured iteration, software and hardware versions, dataset and source hashes, and medians. A failed comparison aborts the run before that invocation writes a result file.

The standalone `delta_planes.cu` verifier and the Python runner both use [the same CUDA C++ kernel](delta_planes_kernel.cuh). The verifier compares against an independent host reference at eight lengths, including partial tiles. [NVIDIA nvCOMP Python API](https://docs.nvidia.com/cuda/nvcomp/py_api.html)
