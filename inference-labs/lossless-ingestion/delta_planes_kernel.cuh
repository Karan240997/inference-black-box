#pragma once

// The input and output buffers must be separate and describe one frame.
// A 32 x 8 tile is loaded as contiguous words. On output, adjacent lanes
// operate on adjacent rows of a single (field, byte-position) plane.
extern "C" __global__ void delta_planes(const unsigned int *__restrict__ src, unsigned char *__restrict__ dst,
                             unsigned rows) {
  constexpr unsigned fields = 8, tile_rows = 32;
  __shared__ unsigned int tile[tile_rows][fields + 1];
  const unsigned flat = threadIdx.y * tile_rows + threadIdx.x;
  const unsigned origin = blockIdx.x * tile_rows;
  const unsigned load_row = origin + flat / fields;
  if (load_row < rows) {
    tile[flat / fields][flat % fields] = src[load_row * fields + flat % fields];
  }
  __syncthreads();
  const unsigned row = origin + threadIdx.x;
  const unsigned field = threadIdx.y;
  if (row >= rows)
    return;

  unsigned int prev = 0;
  if (threadIdx.x)
    prev = tile[threadIdx.x - 1][field];
  else if (origin)
    prev = src[(origin - 1) * fields + field];
  const unsigned int delta = tile[threadIdx.x][field] - prev;
  for (unsigned byte = 0; byte < 4; ++byte) {
    dst[(field * 4 + byte) * rows + row] = static_cast<unsigned char>(delta >> (8 * byte));
  }
}
