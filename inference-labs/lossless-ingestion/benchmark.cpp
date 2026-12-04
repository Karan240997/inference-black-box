#include "codec.hpp"
#include <atomic>
#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>

using namespace lab;
using Clock = std::chrono::steady_clock;

Words generate(size_t rows, bool random, uint32_t seed) {
  std::mt19937 rng(seed);
  Words values(rows * fields);
  std::array<uint32_t, fields> state{10000, 0, 41, 0, 9022, 17, 321, 0};
  for (size_t r = 0; r < rows; ++r)
    for (size_t f = 0; f < fields; ++f) {
      if (random)
        values[r * fields + f] = rng();
      else {
        state[f] += uint32_t(f + 1) + (rng() & ((1u << (f % 4)) - 1));
        values[r * fields + f] = state[f];
      }
    }
  return values;
}
void self_test() {
  for (size_t rows : {1, 2, 31, 32, 33, 4095, 4096})
    for (Mode m : {RawDeflate, DeltaPlanesDeflate, DeltaBitpack}) {
      for (int kind = 0; kind < 3; ++kind) {
        auto src = generate(rows, kind == 0, 77);
        if (kind == 2)
          std::fill(src.begin(), src.end(), 0xffffffffu);
        if (kind == 1 && rows >= 2) {
          src[0] = 0xffffffffu;
          src[fields] = 1;
        }
        auto frame = encode(src.data(), rows, m);
        Words dest(src.size());
        decode(frame, rows, dest.data());
        require(src == dest, "self-test mismatch");
      }
    }
  Words small(2 * fields);
  small[0] = 0xffffffffu;
  small[fields] = 1;
  auto packed = encode(small.data(), 2, DeltaBitpack);
  require(packed[5] == 2 && get32(&packed[6]) == 0xffffffffu && packed[10] == 2, "bit layout");
  for (unsigned width = 0; width <= 32; ++width) {
    Words input(19 * fields);
    const uint32_t step = width == 0 ? 0 : uint32_t(1) << (width - 1);
    for (size_t row = 0; row < 19; ++row)
      for (size_t field = 0; field < fields; ++field)
        input[row * fields + field] = uint32_t(row) * step + uint32_t(field);
    auto frame = encode(input.data(), 19, DeltaBitpack);
    require(frame[5] == width, "incorrect field bit width");
    Words restored(input.size());
    decode(frame, 19, restored.data());
    require(input == restored, "bit-width round-trip mismatch");
  }
  for (Mode m : {RawDeflate, DeltaPlanesDeflate, DeltaBitpack}) {
    for (int test = 0; test < 4; ++test) {
      auto damaged = encode(small.data(), 2, m);
      if (test == 0)
        damaged.pop_back();
      if (test == 1)
        damaged[0] = 255;
      if (test == 2)
        damaged.push_back(0);
      if (test == 3)
        damaged[1] = 3;
      Words out(small.size());
      bool rejected = false;
      try {
        decode(damaged, 2, out.data());
      } catch (const std::runtime_error &) {
        rejected = true;
      }
      require(rejected, "accepted malformed frame");
    }
  }
}

template <class Action> void parallel(size_t blocks, int workers, Action action) {
  if (workers == 1) {
    for (size_t b = 0; b < blocks; ++b)
      action(b);
    return;
  }
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  std::mutex lock;
  std::exception_ptr error;
  for (int w = 0; w < workers; ++w) {
    pool.emplace_back([&] {
      try {
        for (size_t b = next++; b < blocks; b = next++)
          action(b);
      } catch (...) {
        std::lock_guard<std::mutex> g(lock);
        if (!error)
          error = std::current_exception();
      }
    });
  }
  for (auto &t : pool)
    t.join();
  if (error)
    std::rethrow_exception(error);
}

struct Observation {
  size_t stored;
  double enc, dec;
};
Observation sample(const Words &data, Mode m, int workers) {
  size_t rows = data.size() / fields, blocks = (rows + block_rows - 1) / block_rows;
  std::vector<Bytes> frames(blocks);
  Words restored(data.size());
  auto t0 = Clock::now();
  parallel(blocks, workers, [&](size_t b) {
    auto row = b * block_rows;
    frames[b] = encode(data.data() + row * fields, std::min(block_rows, rows - row), m);
  });
  auto t1 = Clock::now();
  parallel(blocks, workers, [&](size_t b) {
    auto row = b * block_rows;
    decode(frames[b], std::min(block_rows, rows - row), restored.data() + row * fields);
  });
  auto t2 = Clock::now();
  require(data == restored, "dataset mismatch");
  size_t stored = 0;
  for (const auto &frame : frames)
    stored += frame.size();
  double mib = data.size() * sizeof(uint32_t) / (1024. * 1024.);
  return {stored, mib / std::chrono::duration<double>(t1 - t0).count(),
          mib / std::chrono::duration<double>(t2 - t1).count()};
}
int main(int argc, char **argv) {
  try {
    self_test();
    if (argc == 2 && std::string(argv[1]) == "--test") {
      std::cout << "Passed 63 pattern/size round trips, 33 bit widths, a known bit layout, and 12 "
                   "invalid-frame checks\n";
      return 0;
    }
    require(argc == 1, "usage: benchmark [--test]");
    constexpr size_t rows = 131085;
    constexpr int runs = 5;
    constexpr uint32_t seed = 616;
    std::cout << "dataset,mode,workers,repeat,raw_bytes,stored_bytes,encode_MiB_s,decode_MiB_s\n";
    for (bool random : {false, true}) {
      auto data = generate(rows, random, seed);
      std::mt19937 mix(seed);
      std::vector<std::pair<Mode, int>> order;
      for (Mode m : {RawDeflate, DeltaPlanesDeflate, DeltaBitpack})
        for (int w : {1, 4})
          order.emplace_back(m, w);
      for (int i = 0; i <= runs; ++i) {
        std::shuffle(order.begin(), order.end(), mix);
        for (auto [m, w] : order) {
          auto obs = sample(data, m, w);
          if (i > 0)
            std::cout << (random ? "random" : "counters") << ',' << names[m] << ',' << w << ',' << i
                      << ',' << data.size() * 4 << ',' << obs.stored << ',' << std::fixed
                      << std::setprecision(2) << obs.enc << ',' << obs.dec << '\n';
        }
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
