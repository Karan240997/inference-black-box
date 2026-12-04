"""Create a standalone single-GPU timing build from the supplied pricer sources."""

import argparse
from pathlib import Path
import shutil


SOURCES = ("CMakeLists.txt", "main.cpp", "cpu.cpp", "model.hpp", "gpu.cu", "compare.py")
START = """    struct ScopedEvent {
        cudaEvent_t value = nullptr;
        ~ScopedEvent() { if (value != nullptr) cudaEventDestroy(value); }
    };
    ScopedEvent start_event, stop_event;
    const bool time_single_gpu = first == 0 && count == config.paths;
    if (time_single_gpu) {
        check(cudaEventCreate(&start_event.value), "create start event");
        check(cudaEventCreate(&stop_event.value), "create stop event");
        check(cudaEventRecord(start_event.value, 0), "record start event");
    }
"""
STOP = r'''    if (time_single_gpu) {
        check(cudaEventRecord(stop_event.value, 0), "record stop event");
        check(cudaEventSynchronize(stop_event.value), "synchronize stop event");
        float kernel_ms = 0.0f;
        check(cudaEventElapsedTime(&kernel_ms, start_event.value, stop_event.value), "measure pricing kernel");
        std::fprintf(stderr, "CUDA_KERNEL_MS=%.9g\n", static_cast<double>(kernel_ms));
    }
'''


def replace_once(code, needle, replacement):
    if code.count(needle) != 1:
        raise ValueError(f"expected precisely one source anchor: {needle.strip()!r}")
    return code.replace(needle, replacement, 1)


def instrument(src, dest):
    src, dest = src.resolve(), dest.resolve()
    if src == dest or src in dest.parents or dest in src.parents:
        raise ValueError("source and destination must be separate directory trees")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("destination must be absent or empty")
    for filename in SOURCES:
        if not (src / filename).is_file():
            raise ValueError(f"source file missing: {filename}")
    gpu = (src / "gpu.cu").read_text()
    gpu = replace_once(gpu, "#include <cstdint>\n", "#include <cstdint>\n#include <cstdio>\n")
    launch = "    simulate<<<block_count, threads_per_block>>>(\n"
    gpu = replace_once(gpu, launch, START + launch)
    check_launch = '    check(cudaGetLastError(), "simulate launch");\n'
    gpu = replace_once(gpu, check_launch, check_launch + STOP)
    dest.mkdir(parents=True, exist_ok=True)
    for filename in SOURCES:
        if filename == "gpu.cu":
            (dest / filename).write_text(gpu)
        else:
            shutil.copy2(src / filename, dest / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        instrument(args.source, args.destination)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
