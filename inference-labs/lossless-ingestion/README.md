# Lossless compression for an eight-channel telemetry feed

A collector receives eight 32-bit counters per timestamp. Compressing those words in arrival order makes small increments hard for a byte-oriented codec to exploit. This lab tests two reversible alternatives: group the bytes of field-by-field deltas, or pack each field's deltas into a fixed number of bits. Every measured decode must reconstruct every input word, including counters that wrap around.

| What matters to the collector | Observed result on synthetic counters | Evidence |
| --- | --- | --- |
| Smallest CPU encoding | Delta byte planes + DEFLATE stored **324,902 bytes** out of 4,194,720 (12.91×). Direct DEFLATE stored 1,881,500 bytes (2.23×). | [CPU trials](results.csv) |
| Fastest single-worker CPU encoding | Bitpacking encoded **2,555 MiB/s** at 10.63×. Byte planes + DEFLATE encoded 130 MiB/s at 12.91×. | [Median calculation](summarize.py) |
| Device-resident compression on one A100 | Adding delta byte planes to nvCOMP LZ4 shrank the stored stream **from 134.0 MB to 19.4 MB** on 128 MiB of input. Encode rose from 6.09 to 6.81 GB/s. Decode and reconstruction fell from 48.79 to 9.17 GB/s. | [GPU comparison and timing boundaries](GPU_BENCHMARK.md) |

Both experiments include uniformly random 32-bit words as a control. Every CPU and GPU pipeline expanded that input. The CPU and GPU runs use different input sizes, framing and codecs, so their rates serve separate comparisons.

## Check the published results

From the repository root, run these commands with Python 3 and NumPy. The GPU report can be checked on a CPU.

```sh
cd inference-labs/lossless-ingestion
python3 summarize.py < results.csv
python3 check_gpu_results.py evidence/a100-nvcomp.json
```

The CPU summarizer groups 60 observations by input, codec and worker count. The GPU checker verifies the report against the source and fixture hashes, raw sizes, and seven trials per dataset. To collect fresh measurements, use the [CPU build instructions](#reproduce-on-a-cpu) or the [GPU environment and command](GPU_BENCHMARK.md#reproduce).

## Where the bytes go

```mermaid
flowchart TD
    A["Eight interleaved uint32 fields"] --> B["Split into independent 4,096-row frames"]
    B --> C["Serialize row bytes"]
    B --> D["Delta per field, split into byte planes"]
    B --> E["Store first value and bit width per field"]
    C --> F["DEFLATE level 1"]
    D --> F
    E --> G["Pack subsequent deltas into fixed-width bits"]
    F --> H["Decode each frame and compare all 32-bit values"]
    G --> H
```

The first path preserves row order. The second takes differences down each field and lays out the low bytes of successive differences together, then the next byte, and so on. For slowly changing counters, upper byte planes contain long runs of zeroes. The third path chooses one bit width for each field in each frame. It emits the initial word plus the packed differences, with no DEFLATE pass. Using unsigned arithmetic makes counter wraparound reversible. A single large jump can force a wide encoding for its entire field in that frame.

## CPU measurements

Each input has 131,085 rows of eight fields, or 32 full frames and a 13-row tail. Each frame includes the mode and row count. The byte totals include codec headers and padding. Callers supply frame lengths separately. Network, file, transport framing, and device transfers are outside the experiment.

| Input | Stored representation | Stored bytes | Raw / stored | CPU encode, MiB/s | CPU decode, MiB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Counters | Row bytes + DEFLATE | 1,881,500 | 2.23× | 59.6 | 306.6 |
| Counters | Delta byte planes + DEFLATE | 324,902 | 12.91× | 130.3 | 357.9 |
| Counters | Delta bitpacking | 394,739 | 10.63× | 2,554.7 | 5,156.3 |
| Random | Row bytes + DEFLATE | 4,196,368 | 0.9996× | 47.2 | 1,405.3 |
| Random | Delta byte planes + DEFLATE | 4,196,368 | 0.9996× | 42.8 | 475.4 |
| Random | Delta bitpacking | 4,195,149 | 0.9999× | 778.8 | 1,408.4 |

Values in the table are single-worker medians over five measured repetitions. The counter generator adds a small field-specific step and jitter. The control draws independent pseudorandom 32-bit values. Both use MT19937 seed 616. Cases run in shuffled order after one warm-up each, with a full word-for-word comparison after every decode. The raw CSV also records four-worker runs. With four workers, median bitpack encode/decode on counters reached 4,889.6/7,497.5 MiB/s. Threads are created per pass and process independent frames. Timings use input MiB divided by elapsed wall time, including encoding/decoding and worker overhead.

The byte-plane path saved another 69,837 bytes over bitpacking on counters, while its single-worker encode throughput was much lower. A collector constrained by storage and a collector constrained by CPU time can reasonably make different choices. On random data, even the smallest output was larger than the input. A practical adaptive codec could store such frames verbatim. A separate experiment would be needed to measure selection overhead.

The host reported AMD EPYC 9V74 with nine logical CPUs visible to this process. The build used GCC 14.2.0 and zlib 1.3.1 on Linux x86-64. The 4 MiB input is reused and can fit in cache. The timing figures describe this in-memory workload. Measuring a larger-than-cache stream, a device-to-host link or a storage/network bottleneck requires a different experiment.

## Reproduce on a CPU

From the lab directory above, use a C++17 compiler and zlib development headers (zlib 1.2.9 or newer for `uncompress2`). Python 3 is needed only for the CSV summary.

```sh
mkdir -p build
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -pthread benchmark.cpp -lz -o build/benchmark
./build/benchmark --test
./build/benchmark > build/my-results.csv
python3 summarize.py < build/my-results.csv
```

The correctness suite covers 63 pattern/length combinations, all 33 bit widths from 0 to 32, one byte-layout fixture, and 12 malformed frames. Cases include wraparound, constant fields, random values and partial blocks. The stored [raw CPU trials](results.csv) contain 60 observations across two datasets, three representations, two worker counts, and five repetitions.

## CUDA implementation

The [CUDA kernel](delta_planes_kernel.cuh) and its [standalone verifier](delta_planes.cu) implement and check the delta/byte-plane transform. A block loads 32 rows of eight fields into shared memory. After a block barrier, each warp reads one field, differences adjacent samples, and writes 32 contiguous bytes at a time into each byte plane. The first row of a tile reads its predecessor from global memory when needed. The final tile handles partial rows.

The device-check executable compiled for `sm_80`, `sm_90`, and `sm_100`; it subsequently passed all eight device/CPU checks on an A100-SXM4-80GB. The [nvCOMP study](GPU_BENCHMARK.md) reports full-pipeline timings, an event-timed kernel comparison with a device copy, and exact validation on 128 MiB inputs. Build the standalone verifier with:

```sh
mkdir -p build
nvcc -std=c++17 -O3 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 \
  delta_planes.cu -o build/delta_planes
./build/delta_planes
```

The CUDA test compares every output byte against an independent host reference for sizes from one through 4,096 rows, including tile boundaries. It runs the transform only. [benchmark.cpp](benchmark.cpp) runs the three CPU codecs. [gpu_nvcomp.py](gpu_nvcomp.py) runs the direct and transformed nvCOMP pipelines on the GPU.
