// Inspect and time the existing simulate kernel at three compiled block sizes.
#include "../model.hpp"
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernel_variants.cuh"

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Probe {
    Config config{4194304, 616, 252, 100.0, 100.0, .03, .20, 1.0};
    cudaDeviceProp gpu{};
    Moments *device_sums{};
    cudaEvent_t start{}, stop{};

    Probe() {
        check_cuda(cudaGetDeviceProperties(&gpu, 0));
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_sums), 16 * gpu.multiProcessorCount * sizeof(Moments)));
        check_cuda(cudaEventCreate(&start));
        check_cuda(cudaEventCreate(&stop));
    }
    ~Probe() {
        cudaEventDestroy(stop);
        cudaEventDestroy(start);
        cudaFree(device_sums);
    }

    template<unsigned block_size> void describe() {
        cudaFuncAttributes fn{};
        int active_blocks = 0;
        check_cuda(cudaFuncGetAttributes(&fn, simulate<block_size>));
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, simulate<block_size>, block_size, 0));
        std::printf("{\"type\":\"config\",\"threads\":%u,\"registers_per_thread\":%d,"
                    "\"static_shared_bytes\":%zu,\"local_bytes_per_thread\":%zu,"
                    "\"max_resident_blocks_per_sm\":%d,\"grid_blocks\":%d}\n",
                    block_size, fn.numRegs, fn.sharedSizeBytes, fn.localSizeBytes,
                    active_blocks, gpu.multiProcessorCount * 2048 / block_size);
    }
    template<unsigned block_size> void simulate_once(bool measured, int round) {
        const int blocks = gpu.multiProcessorCount * 2048 / block_size;
        const double dt = config.years / config.steps;
        const double drift = (config.rate - .5 * config.volatility * config.volatility) * dt;
        const double diffusion = config.volatility * std::sqrt(dt);
        const double discount = std::exp(-config.rate * config.years);
        check_cuda(cudaEventRecord(start));
        simulate<block_size><<<blocks, block_size>>>(config, 0, config.paths, drift, diffusion, discount, device_sums);
        check_cuda(cudaGetLastError());
        check_cuda(cudaEventRecord(stop));
        check_cuda(cudaEventSynchronize(stop));
        float ms = 0;
        check_cuda(cudaEventElapsedTime(&ms, start, stop));
        std::vector<Moments> sums(blocks);
        check_cuda(cudaMemcpy(sums.data(), device_sums, sums.size() * sizeof(Moments), cudaMemcpyDeviceToHost));
        Moments totals{};
        for (const auto &r : sums) accumulate(totals, r);
        double asian = totals.asian_sum / config.paths;
        double european = totals.euro_sum / config.paths;
        if (!std::isfinite(asian) || !std::isfinite(european) || !(ms > 0)) {
            throw std::runtime_error("invalid price or kernel timing");
        }
        if (measured) {
            std::printf("{\"type\":\"trial\",\"round\":%d,\"threads\":%u,\"kernel_ms\":%.9g,"
                        "\"asian_price\":%.15g,\"european_price\":%.15g}\n", round, block_size, ms, asian, european);
        }
    }
    void run(int threads, bool measured, int round) {
        switch (threads) {
            case 128: simulate_once<128>(measured, round); break;
            case 256: simulate_once<256>(measured, round); break;
            case 512: simulate_once<512>(measured, round); break;
            default: throw std::runtime_error("unexpected launch width");
        }
    }
};

int main(int argc, char** argv) {
    try {
        Probe p;
        if (argc == 2 && std::string(argv[1]) == "--single") {
            p.run(256, false, 0);
            return 0;
        }
        std::printf("{\"type\":\"device\",\"name\":\"%s\",\"cc_major\":%d,\"cc_minor\":%d,"
                    "\"sm_count\":%d,\"warp_size\":%d,\"max_threads_per_sm\":%d,\"max_shared_per_sm\":%zu,"
                    "\"paths\":4194304,\"steps\":252,\"seed\":616}\n",
                    p.gpu.name, p.gpu.major, p.gpu.minor, p.gpu.multiProcessorCount, p.gpu.warpSize,
                    p.gpu.maxThreadsPerMultiProcessor, p.gpu.sharedMemPerMultiprocessor);
        p.describe<128>(); p.describe<256>(); p.describe<512>();
        // All six permutations of launch order occur equally often.
        std::array<int,3> widths{128,256,512};
        for (int i=0; i<18; ++i) {
            for (const int t : widths) p.run(t, i>=6, i-6);
            if (!std::next_permutation(widths.begin(), widths.end())) widths = {128,256,512};
        }
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
