#pragma once

#include <cstdint>

struct Config {
    std::uint64_t paths, seed;
    int steps;
    double spot, strike, rate, volatility, years;
};

// Discounted payoff sums and sums of squares, over paths in the priced range.
struct Moments {
    double asian_sum, asian_sq, euro_sum, euro_sq;
};

Moments price_cpu(const Config&);
Moments price_gpu(const Config&, int devices);
double black_scholes_call(const Config&);
