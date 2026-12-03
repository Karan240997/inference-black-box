#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace bias_relu {

// Input and output are contiguous row-major [rows, cols] FP16 matrices.
// Bias is a contiguous [cols] FP16 vector. Each nonempty buffer must be
// distinct, valid on the current device and live until its stream completes.
// Negative dimensions are invalid. A zero-sized matrix is a successful no-op.
//
// y[r, c] = relu(round_to_fp16_nearest_even(x[r, c] + bias[c])).
// ReLU propagates NaN and outputs positive zero on nonpositive inputs.
// The wrappers enqueue asynchronously and return CUDA launch errors; the
// caller must synchronize the stream to observe execution errors.
cudaError_t launch_fused(const __half* input, const __half* bias,
                         __half* output, int rows, int cols,
                         cudaStream_t stream);

// Same arithmetic, but writes the FP16 sum to a [rows, cols] scratch matrix
// and reads it in a separate ReLU kernel. Scratch is allocated by the caller.
cudaError_t launch_unfused(const __half* input, const __half* bias,
                           __half* scratch, __half* output, int rows, int cols,
                           cudaStream_t stream);

}  // namespace bias_relu
