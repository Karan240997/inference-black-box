#include "bias_relu.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Half = __half;

// Repeating this byte makes finite negative half 0xbcbc, outside the ReLU output domain.
constexpr unsigned short kOutputPoisonByte = 0xbc;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value), "create timing event"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

struct DeviceBuffer {
    Half* base{};
    Half* ptr{};
    explicit DeviceBuffer(size_t elements, size_t offset = 0) {
        check(cudaMalloc(reinterpret_cast<void**>(&base), (elements + offset) * sizeof(Half)), "allocate device buffer");
        ptr = base + offset;
    }
    ~DeviceBuffer() { cudaFree(base); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

Half half(float value) { return __float2half_rn(value); }

// Convert the stored half inputs to host FP32, then round the sum back to binary16
// before applying ReLU. This path does not call either GPU implementation.
Half oracle(Half input, Half bias) {
    const Half sum = half(__half2float(input) + __half2float(bias));
    const float rounded = __half2float(sum);
    return (std::isnan(rounded) || rounded > 0) ? sum : half(0.0f);
}

bool same(Half actual, Half expected) {
    return __half_as_ushort(actual) == __half_as_ushort(expected) ||
           (std::isnan(__half2float(actual)) && std::isnan(__half2float(expected)));
}

void check_host_oracle() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float min_half = std::ldexp(1.0f, -24);
    struct Case { float input, bias, expected; };
    const Case cases[] = {
        {-2, 1, 0}, {2, -1, 1}, {-0.0f, -0.0f, 0.0f}, {-2, 2, 0},
        {1, std::ldexp(1.0f, -11), 1}, {1, std::ldexp(1.0f, -10), 1.0009765625f},
        {min_half, min_half, 2 * min_half}, {65504, 65504, inf},
        {inf, -inf, nan}, {nan, 1, nan},
    };
    for (const Case& c : cases)
        if (!same(oracle(half(c.input), half(c.bias)), half(c.expected)))
            throw std::runtime_error("host oracle failed known-answer case");
    std::cout << "Host FP16 oracle: 10 known-answer cases passed.\n";
    const Half fill = __ushort_as_half(static_cast<unsigned short>(
        (kOutputPoisonByte << 8) | kOutputPoisonByte));
    const Half legacyFill = __ushort_as_half(0xffff);
    const Half storedNaN = __ushort_as_half(0x7e01);
    const Half expectedNaN = oracle(half(inf), half(-inf));
    const float fillValue = __half2float(fill);
    if (!std::isfinite(fillValue) || fillValue >= 0 || same(fill, expectedNaN) ||
        !same(legacyFill, expectedNaN) || !same(storedNaN, expectedNaN))
        throw std::runtime_error("output poison failed skipped-store control");
    std::cout << "Output poison rejects an unwritten NaN lane and accepts a stored NaN.\n";
}

void require_status(cudaError_t actual, cudaError_t expected, const char* label) {
    if (actual != expected) throw std::runtime_error(std::string("unexpected status: ") + label);
}

void check_empty_and_invalid(cudaStream_t stream) {
    for (const auto dims : {std::make_pair(0, 17), std::make_pair(3, 0),
                            std::make_pair(-1, 4), std::make_pair(2, -1), std::make_pair(2, 4)}) {
        const auto [r, c] = dims;
        const auto expected = (r == 0 || c == 0) ? cudaSuccess : cudaErrorInvalidValue;
        require_status(bias_relu::launch_fused(nullptr, nullptr, nullptr, r, c, stream),
                       expected, "fused dimensions/null");
        require_status(bias_relu::launch_unfused(nullptr, nullptr, nullptr, nullptr, r, c, stream),
                       expected, "unfused dimensions/null");
    }
}

struct Fixture {
    int rows, cols;
    std::vector<Half> input, bias;
    DeviceBuffer x, b, scratch, out;
    const cudaStream_t stream;

    Fixture(int r, int c, cudaStream_t st, bool edge_cases, size_t offset = 0)
        : rows(r), cols(c), input(static_cast<size_t>(r) * c), bias(c),
          x(input.size(), offset), b(c, offset), scratch(input.size(), offset), out(input.size(), offset), stream(st) {
        std::mt19937 gen(19);
        std::uniform_int_distribution<int> dist(-2048, 2048);
        for (auto& v : input) v = half(static_cast<float>(dist(gen)) / 203.0f);
        for (auto& v : bias) v = half(static_cast<float>(dist(gen)) / 503.0f);
        if (edge_cases && cols >= 7) {
            const float inf = std::numeric_limits<float>::infinity();
            const float xs[] = {-0.0f, 1.0f, -2.0f, inf, 65504, std::ldexp(1.0f, -24), 1.0f};
            const float bs[] = {-0.0f, std::ldexp(1.0f,-11), 2.0f, -inf, 65504, 0.0f,
                                std::numeric_limits<float>::quiet_NaN()};
            for (int j = 0; j < 7; ++j) { input[j] = half(xs[j]); bias[j] = half(bs[j]); }
        }
        check(cudaMemcpyAsync(x.ptr, input.data(), input.size()*sizeof(Half), cudaMemcpyHostToDevice, stream),
              "copy input");
        check(cudaMemcpyAsync(b.ptr, bias.data(), bias.size()*sizeof(Half), cudaMemcpyHostToDevice, stream),
              "copy bias");
        check(cudaStreamSynchronize(stream), "finish fixture setup");
    }

    void launch(bool fused) {
        if (fused) check(bias_relu::launch_fused(x.ptr, b.ptr, out.ptr, rows, cols, stream), "launch fused");
        else check(bias_relu::launch_unfused(x.ptr, b.ptr, scratch.ptr, out.ptr, rows, cols, stream),
                   "launch unfused");
    }

    void verify() {
        std::vector<Half> result(input.size());
        for (bool fused : {false, true}) {
            // Poison output before each path so an unwritten lane cannot match, even for expected NaNs.
            check(cudaMemsetAsync(out.ptr, kOutputPoisonByte, result.size()*sizeof(Half), stream),
                  "poison output");
            launch(fused);
            check(cudaMemcpyAsync(result.data(), out.ptr, result.size()*sizeof(Half), cudaMemcpyDeviceToHost, stream),
                  "read result");
            check(cudaStreamSynchronize(stream), "finish correctness run");
            for (size_t i = 0; i < result.size(); ++i)
                if (!same(result[i], oracle(input[i], bias[i % cols])))
                    throw std::runtime_error(std::string(fused ? "fused" : "unfused") +
                        " mismatch at flat index " + std::to_string(i) + " of " +
                        std::to_string(rows) + "x" + std::to_string(cols));
        }
    }
};

float time_us(Fixture& fixture, bool fused, Event& start, Event& stop) {
    check(cudaEventRecord(start.value, fixture.stream), "record start");
    fixture.launch(fused);
    check(cudaEventRecord(stop.value, fixture.stream), "record stop");
    check(cudaEventSynchronize(stop.value), "synchronize stop");
    float ms{};
    check(cudaEventElapsedTime(&ms, start.value, stop.value), "elapsed time");
    return 1000.0f * ms;
}

double quantile(const std::vector<float>& sorted, double p) {
    const double at = (sorted.size() - 1) * p;
    const size_t lo = static_cast<size_t>(at);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (at - lo) * (sorted[hi] - sorted[lo]);
}

void benchmark(cudaStream_t stream) {
    Fixture workload(2048, 8192, stream, false);
    workload.verify();
    for (int i = 0; i < 20; ++i) { workload.launch(false); workload.launch(true); }
    check(cudaStreamSynchronize(stream), "warm-up");
    Event start, stop;
    std::vector<float> fused, unfused;
    for (int i = 0; i < 100; ++i) {
        const bool first = i % 2 == 0;
        for (bool use_fused : {first, !first})
            (use_fused ? fused : unfused).push_back(time_us(workload, use_fused, start, stop));
    }
    std::cout << "2048x8192, dtype=FP16, warmups_per_path=20, paired_samples=100, unit=us\n";
    for (auto* samples : {&unfused, &fused}) {
        std::sort(samples->begin(), samples->end());
        std::cout << (samples == &fused ? "fused" : "unfused") << " p50=" << quantile(*samples, .5)
                  << " p95=" << quantile(*samples, .95) << '\n';
    }
    std::cout << "unfused_p50 / fused_p50=" << quantile(unfused,.5) / quantile(fused,.5) << '\n';
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode != "--cpu-check" && mode != "--check" && mode != "--bench") {
        std::cerr << "Usage: bias_relu_bench --cpu-check | --check | --bench\n";
        return EXIT_FAILURE;
    }
    try {
        check_host_oracle();
        if (mode == "--cpu-check") return EXIT_SUCCESS;
        int device{}, runtime{}, driver{};
        check(cudaGetDevice(&device), "get active GPU");
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, device), "get GPU properties");
        check(cudaRuntimeGetVersion(&runtime), "get runtime");
        check(cudaDriverGetVersion(&driver), "get driver");
        std::cout << std::fixed << std::setprecision(3) << "GPU=" << props.name << " sm="
                  << props.major << props.minor << " CUDA runtime=" << runtime << " driver=" << driver << '\n';
        Stream stream;
        check_empty_and_invalid(stream.value);
        for (const auto dims : {std::make_pair(1,1), std::make_pair(2,7), std::make_pair(3,257),
                                std::make_pair(5,512), std::make_pair(1,8192), std::make_pair(65536,3)}) {
            Fixture fixture(dims.first, dims.second, stream.value, true);
            fixture.verify();
        }
        Fixture misaligned(3, 512, stream.value, true, 1);
        misaligned.verify();
        std::cout << "Device parity: seven fixtures plus launch-contract checks passed.\n";
        if (mode == "--bench") benchmark(stream.value);
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
