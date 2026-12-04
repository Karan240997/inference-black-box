// Optional CUDA preconditioner and device-vs-host verification.
#include <cuda_runtime.h>
#include "delta_planes_kernel.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned fields = 8;
constexpr unsigned tile_rows = 32;

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

void verify(unsigned rows) {
  std::mt19937 engine(616);
  std::vector<uint32_t> input(rows * fields);
  std::generate(input.begin(), input.end(), [&] { return engine(); });
  if (rows > 1) {
    input[0] = 0xffffffffu;
    input[fields] = 1;
  }
  std::vector<uint8_t> expected(input.size() * 4), actual(expected.size());
  for (unsigned r = 0; r < rows; ++r) {
    for (unsigned f = 0; f < fields; ++f) {
      uint32_t prev = r ? input[(r - 1) * fields + f] : 0;
      uint32_t delta = input[r * fields + f] - prev;
      for (unsigned b = 0; b < 4; ++b)
        expected[(f * 4 + b) * rows + r] = uint8_t(delta >> (8 * b));
    }
  }
  uint32_t *in = nullptr;
  uint8_t *out = nullptr;
  check(cudaMalloc(&in, input.size() * sizeof(uint32_t)));
  try {
    check(cudaMalloc(&out, actual.size()));
    check(cudaMemcpy(in, input.data(), input.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    delta_planes<<<(rows + tile_rows - 1) / tile_rows, dim3(32, 8)>>>(in, out, rows);
    check(cudaGetLastError());
    check(cudaMemcpy(actual.data(), out, actual.size(), cudaMemcpyDeviceToHost));
    if (actual != expected)
      throw std::runtime_error("device delta/plane mismatch");
  } catch (...) {
    if (out)
      cudaFree(out);
    cudaFree(in);
    throw;
  }
  check(cudaFree(out));
  check(cudaFree(in));
}
} // namespace
int main() {
  int count = 0;
  const cudaError_t found = cudaGetDeviceCount(&count);
  if (found == cudaErrorNoDevice || found == cudaErrorInsufficientDriver ||
      (found == cudaSuccess && count == 0)) {
    std::puts("SKIP: CUDA device/driver unavailable");
    return 77;
  }
  try {
    check(found);
    for (unsigned n : {1, 2, 31, 32, 33, 257, 4095, 4096})
      verify(n);
    std::puts("PASS: eight GPU/CPU comparisons");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
