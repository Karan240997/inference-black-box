# Lossless compression for an eight-channel telemetry feed

A collector receives eight 32-bit counters at each timestamp. Should it compress the rows as they arrive, or rearrange them first? On a deterministic 4,194,720-byte counter stream, conventional DEFLATE stored 1,881,500 bytes. Encoding the differences between adjacent samples in the fewest bits needed per field stored 394,739 bytes. On uniformly random integers, the same bitpacker expanded the input by 429 bytes. The shape of the data determines which result is relevant.

This lab implements a CPU encoder and decoder in C++17 and a CUDA C++ transform for device-resident records. [The A100 benchmark](GPU_BENCHMARK.md) compares direct nvCOMP LZ4 against the same codec after the transform. On 128 MiB of structured counters, the stored size fell from 134,029,814 bytes to 19,423,619, while decode and reconstruction slowed from 48.79 to 9.17 GB/s. The table below records the separate CPU experiments.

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

## Results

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

Install a C++17 compiler and zlib development headers (zlib 1.2.9 or newer for `uncompress2`). Python 3 is needed only for the CSV summary.

```sh
mkdir -p build
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -pthread benchmark.cpp -lz -o build/benchmark
./build/benchmark --test
./build/benchmark > build/my-results.csv
python3 summarize.py < build/my-results.csv
```

The correctness suite covers 63 pattern/length combinations, all 33 bit widths from 0 to 32, one byte-layout fixture, and 12 malformed frames. Cases include wraparound, constant fields, random values and partial blocks. The stored [raw CPU trials](results.csv) contain 60 observations across two datasets, three representations, two worker counts, and five repetitions.

## What the CUDA kernel does

The optional [CUDA implementation](delta_planes.cu) covers the delta/byte-plane transform. A block loads 32 rows of eight fields into shared memory. After a block barrier, each warp reads one field, differences adjacent samples, and writes 32 contiguous bytes at a time into each byte plane. The first row of a tile reads its predecessor from global memory when needed. The final tile handles partial rows.

The device-check executable compiled for `sm_80`, `sm_90`, and `sm_100`; it subsequently passed all eight device/CPU checks on an A100-SXM4-80GB. The [nvCOMP study](GPU_BENCHMARK.md) reports full-pipeline timings, an event-timed kernel comparison with a device copy, and exact validation on 128 MiB inputs. Build the standalone verifier with:

```sh
mkdir -p build
nvcc -std=c++17 -O3 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 \
  delta_planes.cu -o build/delta_planes
./build/delta_planes
```

The CUDA test compares every output byte against an independent host reference for sizes from one through 4,096 rows, including tile boundaries. It runs the transform only. The encoder and decoder in the main benchmark run entirely on the CPU.
