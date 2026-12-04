#include "model.hpp"
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr unsigned threads_per_block = 256;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__host__ __device__ void accumulate(Moments& target, const Moments& source) {
    target.asian_sum += source.asian_sum;
    target.asian_sq += source.asian_sq;
    target.euro_sum += source.euro_sum;
    target.euro_sq += source.euro_sq;
}

__global__ void simulate(Config config, std::uint64_t first, std::uint64_t count,
                         double drift, double diffusion, double discount, Moments* blocks) {
    const std::uint64_t first_local = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    Moments total{};
    for (std::uint64_t local = first_local; local < count;) {
        curandStatePhilox4_32_10_t state;
        // Partition paths, not draws: the same path keeps its stream across GPU counts.
        curand_init(config.seed, first + local, 0, &state);
        double spot = config.spot;
        double sum = 0.0;
        int remaining = config.steps;
        while (remaining > 0) {
            const double2 normals = curand_normal2_double(&state);
            spot *= exp(drift + diffusion * normals.x);
            sum += spot;
            --remaining;
            if (remaining > 0) {
                spot *= exp(drift + diffusion * normals.y);
                sum += spot;
                --remaining;
            }
        }
        const double asian = discount * fmax(sum / config.steps - config.strike, 0.0);
        const double euro = discount * fmax(spot - config.strike, 0.0);
        total.asian_sum += asian;
        total.asian_sq += asian * asian;
        total.euro_sum += euro;
        total.euro_sq += euro * euro;
        if (count - local <= stride) {
            break;
        }
        local += stride;
    }
    // Every lane reaches every barrier. Inactive tail lanes contribute zero.
    __shared__ Moments shared[threads_per_block];
    shared[threadIdx.x] = total;
    __syncthreads();
    for (unsigned offset = threads_per_block / 2; offset != 0; offset /= 2) {
        if (threadIdx.x < offset) {
            accumulate(shared[threadIdx.x], shared[threadIdx.x + offset]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        blocks[blockIdx.x] = shared[0];
    }
}

struct DeviceBuffer {
    Moments* data = nullptr;
    ~DeviceBuffer() { if (data != nullptr) cudaFree(data); }
};

Moments run_device(Config config, int device, std::uint64_t first, std::uint64_t count) {
    check(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
    const std::uint64_t needed = 1 + (count - 1) / threads_per_block;
    const int block_count = static_cast<int>(std::min<std::uint64_t>(needed, 8 * props.multiProcessorCount));
    const double dt = config.years / config.steps;
    const double drift = (config.rate - 0.5 * config.volatility * config.volatility) * dt;
    const double diffusion = config.volatility * std::sqrt(dt);
    const double discount = std::exp(-config.rate * config.years);
    std::vector<Moments> partials(block_count);
    DeviceBuffer device_buffer;
    const std::size_t bytes = partials.size() * sizeof(Moments);
    check(cudaMalloc(reinterpret_cast<void**>(&device_buffer.data), bytes), "cudaMalloc");
    simulate<<<block_count, threads_per_block>>>(
        config, first, count, drift, diffusion, discount, device_buffer.data);
    check(cudaGetLastError(), "simulate launch");
    // Synchronous download also waits for this worker's kernel and surfaces asynchronous errors.
    check(cudaMemcpy(partials.data(), device_buffer.data, bytes, cudaMemcpyDeviceToHost), "download moments");
    Moments sum{};
    for (const auto& part : partials) {
        accumulate(sum, part);
    }
    return sum;
}
} // namespace

Moments price_gpu(const Config& config, int devices) {
    int visible = 0;
    check(cudaGetDeviceCount(&visible), "cudaGetDeviceCount");
    if (devices < 1 || devices > visible || static_cast<std::uint64_t>(devices) > config.paths) {
        throw std::invalid_argument("requested GPU count exceeds visible devices or path count, or is below one");
    }
    if (config.steps < 1) {
        throw std::invalid_argument("monitoring steps must be positive");
    }
    const std::uint64_t base = config.paths / devices;
    const std::uint64_t extra = config.paths % devices;
    std::vector<std::future<Moments>> workers;
    std::uint64_t first = 0;
    for (int device = 0; device < devices; ++device) {
        const std::uint64_t count = base + (static_cast<std::uint64_t>(device) < extra ? 1 : 0);
        workers.emplace_back(std::async(std::launch::async, run_device, config, device, first, count));
        first += count;
    }
    Moments sum{};
    for (auto& worker : workers) {
        accumulate(sum, worker.get());
    }
    return sum;
}
