#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::uint64_t kGamma = 0x9e3779b97f4a7c15ULL;
constexpr std::uint64_t kBlockPaths = 1024;
constexpr double kTwoPi = 6.28318530717958647693;

std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

double uniform_open(std::uint64_t& state) {
    state += kGamma;
    // Use 52 high bits at bin midpoints to exclude exactly zero and one.
    return (static_cast<double>(mix(state) >> 12) + 0.5) * 0x1.0p-52;
}

void accumulate(Moments& m, double asian, double euro) {
    m.asian_sum += asian;
    m.asian_sq += asian * asian;
    m.euro_sum += euro;
    m.euro_sq += euro * euro;
}

}  // namespace

Moments price_cpu(const Config& c) {
    if (c.paths == 0 || c.steps <= 0 || c.years < 0.0 || c.volatility < 0.0 ||
        c.spot <= 0.0 || c.strike <= 0.0) {
        throw std::invalid_argument("invalid path count, time grid, or option parameters");
    }
    const double dt = c.years / c.steps;
    const double drift = (c.rate - 0.5 * c.volatility * c.volatility) * dt;
    const double diffusion = c.volatility * std::sqrt(dt);
    const double discount = std::exp(-c.rate * c.years);
    const auto block_count = 1 + (c.paths - 1) / kBlockPaths;
    std::vector<Moments> partials(block_count);

    // Each path owns a stream initialized from its global path index and seed.
    // Fixed blocks and a serial final reduction also fix summation order across thread counts.
    #pragma omp parallel for schedule(static)
    for (std::uint64_t block = 0; block < block_count; ++block) {
        const auto begin = block * kBlockPaths;
        const auto end = begin + std::min(kBlockPaths, c.paths - begin);
        Moments subtotal{};
        for (auto path = begin; path < end; ++path) {
            std::uint64_t state = mix(path ^ mix(c.seed));
            double spot = c.spot;
            double sum = 0.0;
            double spare = 0.0;
            for (int step = 0; step < c.steps; ++step) {
                double z = spare;
                if (step % 2 == 0) {
                    const double radius = std::sqrt(-2.0 * std::log(uniform_open(state)));
                    const double theta = kTwoPi * uniform_open(state);
                    z = radius * std::cos(theta);
                    spare = radius * std::sin(theta);
                }
                spot *= std::exp(drift + diffusion * z);
                sum += spot;
            }
            // Arithmetic monitoring at dt, 2dt, ..., T; initial spot is excluded.
            accumulate(subtotal, discount * std::max(sum / c.steps - c.strike, 0.0),
                       discount * std::max(spot - c.strike, 0.0));
        }
        partials[block] = subtotal;
    }
    Moments total{};
    for (const auto& part : partials) {
        total.asian_sum += part.asian_sum;
        total.asian_sq += part.asian_sq;
        total.euro_sum += part.euro_sum;
        total.euro_sq += part.euro_sq;
    }
    return total;
}

double black_scholes_call(const Config& c) {
    const double discounted_strike = c.strike * std::exp(-c.rate * c.years);
    const double vol_time = c.volatility * std::sqrt(c.years);
    if (vol_time == 0.0) {
        return std::max(c.spot - discounted_strike, 0.0);
    }
    const double d1 = (std::log(c.spot / c.strike) +
                       (c.rate + 0.5 * c.volatility * c.volatility) * c.years) / vol_time;
    const double d2 = d1 - vol_time;
    const auto normal_cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    return c.spot * normal_cdf(d1) - discounted_strike * normal_cdf(d2);
}
