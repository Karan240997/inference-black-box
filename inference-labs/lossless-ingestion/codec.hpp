#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <zlib.h>
namespace lab {
constexpr size_t fields = 8, block_rows = 4096;
using Words = std::vector<uint32_t>;
using Bytes = std::vector<uint8_t>;
enum Mode : uint8_t { RawDeflate = 0, DeltaPlanesDeflate = 1, DeltaBitpack = 2 };
constexpr const char *names[] = {"raw_deflate", "delta_planes_deflate", "delta_bitpack"};
inline void require(bool condition, const char *msg) {
  if (!condition)
    throw std::runtime_error(msg);
}

inline void put32(Bytes &b, uint32_t value) {
  for (unsigned k = 0; k < 4; ++k)
    b.push_back(uint8_t(value >> (8 * k)));
}
inline uint32_t get32(const uint8_t *b) {
  return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
}
// Each frame stores the mode and its row count. The caller supplies the frame boundary.
inline Bytes encode(const uint32_t *src, size_t rows, Mode m) {
  require(rows && rows <= block_rows && m <= DeltaBitpack, "invalid frame");
  Bytes frame{uint8_t(m)};
  put32(frame, uint32_t(rows));
  if (m == DeltaBitpack) {
    for (size_t f = 0; f < fields; ++f) {
      uint32_t bits = 0;
      for (size_t r = 1; r < rows; ++r)
        bits |= src[r * fields + f] - src[(r - 1) * fields + f];
      unsigned width = 0;
      while (bits) {
        ++width;
        bits >>= 1;
      }
      frame.push_back(uint8_t(width));
      put32(frame, src[f]);
      uint64_t buffer = 0;
      unsigned used = 0;
      for (size_t r = 1; r < rows; ++r) {
        uint32_t d = src[r * fields + f] - src[(r - 1) * fields + f];
        buffer |= uint64_t(d) << used;
        used += width;
        while (used >= 8) {
          frame.push_back(uint8_t(buffer));
          buffer >>= 8;
          used -= 8;
        }
      }
      if (used)
        frame.push_back(uint8_t(buffer));
    }
    return frame;
  }
  Bytes plain(rows * fields * 4);
  std::array<uint32_t, fields> prev{};
  for (size_t r = 0; r < rows; ++r)
    for (size_t f = 0; f < fields; ++f) {
      uint32_t x = src[r * fields + f], word = m == RawDeflate ? x : x - prev[f];
      prev[f] = x;
      for (size_t b = 0; b < 4; ++b) {
        const size_t pos = m == RawDeflate ? (r * fields + f) * 4 + b : (f * 4 + b) * rows + r;
        plain[pos] = uint8_t(word >> (8 * b));
      }
    }
  uLongf size = compressBound(plain.size());
  frame.resize(5 + size);
  require(compress2(frame.data() + 5, &size, plain.data(), plain.size(), 1) == Z_OK, "deflate");
  frame.resize(5 + size);
  return frame;
}
inline void decode(const Bytes &frame, size_t rows, uint32_t *out) {
  require(frame.size() >= 5 && rows && rows <= block_rows && get32(&frame[1]) == rows &&
              frame[0] <= DeltaBitpack,
          "frame geometry");
  Mode m = static_cast<Mode>(frame[0]);
  if (m == DeltaBitpack) {
    size_t p = 5;
    for (size_t f = 0; f < fields; ++f) {
      require(p + 5 <= frame.size(), "field header");
      unsigned width = frame[p++];
      require(width <= 32, "bit width");
      uint32_t current = get32(&frame[p]);
      p += 4;
      out[f] = current;
      const uint64_t mask = (uint64_t(1) << width) - 1;
      uint64_t buffer = 0;
      unsigned used = 0;
      for (size_t r = 1; r < rows; ++r) {
        while (used < width) {
          require(p < frame.size(), "truncated packed data");
          buffer |= uint64_t(frame[p++]) << used;
          used += 8;
        }
        current += uint32_t(buffer & mask);
        out[r * fields + f] = current;
        buffer >>= width;
        used -= width;
      }
    }
    require(p == frame.size(), "trailing data");
    return;
  }
  Bytes plain(rows * fields * 4);
  uLongf n = plain.size();
  uLong compressed = frame.size() - 5;
  require(uncompress2(plain.data(), &n, frame.data() + 5, &compressed) == Z_OK &&
              n == plain.size() && compressed == frame.size() - 5,
          "invalid deflate");
  std::array<uint32_t, fields> prev{};
  for (size_t r = 0; r < rows; ++r)
    for (size_t f = 0; f < fields; ++f) {
      uint32_t word = 0;
      for (size_t b = 0; b < 4; ++b) {
        const size_t pos = m == RawDeflate ? (r * fields + f) * 4 + b : (f * 4 + b) * rows + r;
        word |= uint32_t(plain[pos]) << (8 * b);
      }
      uint32_t x = m == RawDeflate ? word : prev[f] + word;
      out[r * fields + f] = prev[f] = x;
    }
}
} // namespace lab
