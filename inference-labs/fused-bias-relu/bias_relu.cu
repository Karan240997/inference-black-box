#include "bias_relu.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace bias_relu {
namespace {

constexpr int threads_per_block = 256;
constexpr int max_grid_rows = 65535;

enum class Operation { add_bias, relu, bias_relu };

__device__ __forceinline__ __half add(__half value, __half bias) {
    return __hadd_rn(value, bias);
}

__device__ __forceinline__ __half2 add(__half2 value, __half2 bias) {
    return __hadd2_rn(value, bias);
}

__device__ __forceinline__ __half relu(__half value) {
    return __hmax_nan(value, __float2half_rn(0.0f));
}

__device__ __forceinline__ __half2 relu(__half2 value) {
    return __hmax2_nan(value, __float2half2_rn(0.0f));
}

template <Operation operation, typename Element>
__global__ void transform(const Element* input, const Element* bias,
                          Element* output, int rows, int width) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= static_cast<unsigned>(width)) return;
    // Size-wide row and index arithmetic also covers the last row of a large
    // allocation. Striding here permits shapes exceeding the grid.y limit.
    for (std::size_t row = blockIdx.y; row < static_cast<std::size_t>(rows);
         row += gridDim.y) {
        const std::size_t index = row * width + column;
        Element value = input[index];
        if constexpr (operation != Operation::relu) value = add(value, bias[column]);
        if constexpr (operation != Operation::add_bias) value = relu(value);
        output[index] = value;
    }
}

bool pair_aligned(const void* pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer) % alignof(__half2) == 0;
}

template <Operation operation, typename Element>
cudaError_t launch(const __half* input, const __half* bias, __half* output,
                   int rows, int cols, cudaStream_t stream) {
    constexpr int lanes = sizeof(Element) / sizeof(__half);
    const int width = cols / lanes;
    const dim3 grid(1 + (width - 1) / threads_per_block,
                    std::min(rows, max_grid_rows));
    transform<operation><<<grid, threads_per_block, 0, stream>>>(
        reinterpret_cast<const Element*>(input),
        reinterpret_cast<const Element*>(bias),
        reinterpret_cast<Element*>(output), rows, width);
    return cudaGetLastError();
}

template <Operation operation>
cudaError_t dispatch(bool vectorized, const __half* input, const __half* bias,
                     __half* output, int rows, int cols, cudaStream_t stream) {
    if (vectorized)
        return launch<operation, __half2>(input, bias, output, rows, cols, stream);
    return launch<operation, __half>(input, bias, output, rows, cols, stream);
}

}  // namespace

cudaError_t launch_fused(const __half* input, const __half* bias, __half* output,
                         int rows, int cols, cudaStream_t stream) {
    if (rows < 0 || cols < 0) return cudaErrorInvalidValue;
    if (rows == 0 || cols == 0) return cudaSuccess;
    if (!input || !bias || !output) return cudaErrorInvalidValue;

    // An even row width preserves half2 alignment at every row boundary.
    const bool vectorized = cols % 2 == 0 && pair_aligned(input)
                         && pair_aligned(bias) && pair_aligned(output);
    return dispatch<Operation::bias_relu>(vectorized, input, bias, output,
                                         rows, cols, stream);
}

cudaError_t launch_unfused(const __half* input, const __half* bias,
                           __half* scratch, __half* output, int rows, int cols,
                           cudaStream_t stream) {
    if (rows < 0 || cols < 0) return cudaErrorInvalidValue;
    if (rows == 0 || cols == 0) return cudaSuccess;
    if (!input || !bias || !scratch || !output) return cudaErrorInvalidValue;

    const bool vectorized = cols % 2 == 0 && pair_aligned(input)
                         && pair_aligned(bias) && pair_aligned(scratch)
                         && pair_aligned(output);
    const auto added = dispatch<Operation::add_bias>(vectorized, input, bias,
                                                      scratch, rows, cols, stream);
    if (added != cudaSuccess) return added;
    return dispatch<Operation::relu>(vectorized, scratch, nullptr, output,
                                     rows, cols, stream);
}

}  // namespace bias_relu
