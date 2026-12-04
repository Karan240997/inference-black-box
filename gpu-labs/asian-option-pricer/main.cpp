#include "model.hpp"
#include <algorithm>
#include <charconv>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Options {
    Config config{65536, 616, 64, 100.0, 100.0, 0.03, 0.20, 1.0};
    std::string backend = "cpu", measurement = "unspecified", host_tag;
    int devices = 1, repeats = 3, warmups = 1;
    bool self_test = false, compare_cpu = false;
};
struct Estimate { double price, se; };

void usage() {
    std::cout << "option_pricer [--backend cpu|cuda] [--devices N] [--paths N] [--steps N]\n"
                 "             [--spot X] [--strike X] [--rate X] [--volatility X] [--years X]\n"
                 "             [--seed N] [--warmups N] [--repeats N] [--self-test] [--compare-cpu]\n"
                 "             [--measurement timing|profiled] [--host-tag LABEL]\n"
                 "Prices a discounted arithmetic-average Asian call, monitoring excludes time zero.\n";
}

std::uint64_t integer(const std::string& text, std::uint64_t max) {
    std::uint64_t n;
    const auto result = std::from_chars(text.data(), text.data()+text.size(), n);
    if (result.ec != std::errc{} || result.ptr != text.data()+text.size() || n > max)
        throw std::invalid_argument("invalid unsigned integer: " + text);
    return n;
}

double number(const std::string& text) {
    std::size_t used;
    const double x = std::stod(text, &used);
    if (used != text.size() || !std::isfinite(x)) throw std::invalid_argument("invalid number: " + text);
    return x;
}

Options parse(int argc, char** argv) {
    Options o;
    auto& c = o.config;
    for (int i=1; i<argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--self-test") { o.self_test = true; continue; }
        if (opt == "--compare-cpu") { o.compare_cpu = true; continue; }
        if (opt == "--help" || opt == "-h") { usage(); std::exit(0); }
        if (++i >= argc) throw std::invalid_argument("missing value for " + opt);
        const std::string v = argv[i];
        if (opt == "--backend") o.backend = v;
        else if (opt == "--measurement") o.measurement = v;
        else if (opt == "--host-tag") {
            if (v.empty() || v.size()>64 || !std::all_of(v.begin(),v.end(),[](unsigned char x){
                    return std::isalnum(x) || x=='-' || x=='_' || x=='.'; }))
                throw std::invalid_argument("use a short alphanumeric host label with . - or _");
            o.host_tag = v;
        }
        else if (opt == "--devices") o.devices = static_cast<int>(integer(v, 1024));
        else if (opt == "--repeats") o.repeats = static_cast<int>(integer(v, 10000));
        else if (opt == "--warmups") o.warmups = static_cast<int>(integer(v, 10000));
        else if (opt == "--paths") c.paths = integer(v, 1ULL << 52);
        else if (opt == "--seed") c.seed = integer(v, std::numeric_limits<std::uint64_t>::max());
        else if (opt == "--steps") c.steps = static_cast<int>(integer(v, 10000000));
        else if (opt == "--spot") c.spot = number(v);
        else if (opt == "--strike") c.strike = number(v);
        else if (opt == "--rate") c.rate = number(v);
        else if (opt == "--volatility") c.volatility = number(v);
        else if (opt == "--years") c.years = number(v);
        else throw std::invalid_argument("unknown flag: " + opt);
    }
    if (o.measurement != "unspecified" && o.measurement != "timing" && o.measurement != "profiled")
        throw std::invalid_argument("invalid measurement mode");
    if (o.backend != "cpu" && o.backend != "cuda") throw std::invalid_argument("invalid backend");
    if (c.paths < 2 || c.steps < 1 || o.repeats < 1 || o.devices < 1 ||
        c.spot <= 0 || c.strike <= 0 || c.years <= 0 || c.volatility < 0)
        throw std::invalid_argument("paths >= 2, steps/repeats/devices >= 1, positive spot/strike/years and nonnegative volatility required");
    if (o.backend == "cpu" && (o.devices != 1 || o.compare_cpu))
        throw std::invalid_argument("--devices > 1 and --compare-cpu require --backend cuda");
    return o;
}

Moments price(const Config& c, const Options& o) {
    if (o.backend == "cpu") return price_cpu(c);
#ifdef HAVE_CUDA
    return price_gpu(c, o.devices);
#else
    throw std::runtime_error("CUDA backend unavailable in this binary; use a CUDA-enabled build");
#endif
}

Estimate estimate(double sum, double sq, std::uint64_t n) {
    if (!std::isfinite(sum) || !std::isfinite(sq)) throw std::runtime_error("payoff overflow");
    const double count = static_cast<double>(n);
    const double mean = sum/count;
    const double centered = std::fma(-mean, sum, sq);
    return {mean, std::sqrt(std::max(0.0, centered) / (count-1.0) / count)};
}

bool agrees(double a, double b, double se) {
    return std::abs(a-b) <= 5.0*se + 1e-9*std::max({1.0,std::abs(a),std::abs(b)});
}

bool self_test(const Options& o) {
    Config c{65536, 127, 8, 105, 100, 0.025, 0, 1};
    auto m = price(c, o);
    double average = 0;
    for (int j=1; j<=c.steps; ++j) average += c.spot*std::exp(c.rate*c.years*j/c.steps);
    const double expected = std::exp(-c.rate*c.years)*std::max(average/c.steps-c.strike,0.0);
    const bool deterministic = agrees(m.asian_sum/c.paths, expected, 0) &&
                               agrees(m.euro_sum/c.paths, black_scholes_call(c), 0);
    c.volatility = .2;
    c.steps = 1;
    m = price(c, o);
    const auto european = estimate(m.euro_sum, m.euro_sq, c.paths);
    const bool one_step = agrees(m.asian_sum/c.paths, european.price, 0);
    const bool analytic = agrees(european.price, black_scholes_call(c), european.se);
    std::cout << std::boolalpha << "{\"backend\":\"" << o.backend << "\",\"zero_volatility\":" << deterministic
              << ",\"one_step_asian_equals_european\":" << one_step
              << ",\"european_within_five_standard_errors\":" << analytic << "}\n";
    return deterministic && one_step && analytic;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto o = parse(argc, argv);
        if (o.self_test) return self_test(o) ? 0 : 2;
        const auto& c = o.config;
        for (int i=0; i<o.warmups; ++i) price(c,o);
        std::vector<double> times;
        Moments m{};
        using Clock = std::chrono::steady_clock;
        for (int i=0; i<o.repeats; ++i) {
            const auto start = Clock::now();
            m = price(c,o);
            times.push_back(std::chrono::duration<double>(Clock::now()-start).count());
        }
        auto sorted = times;
        std::sort(sorted.begin(), sorted.end());
        const double median = (sorted[(sorted.size()-1)/2]+sorted[sorted.size()/2])/2;
        const auto a = estimate(m.asian_sum,m.asian_sq,c.paths);
        const auto e = estimate(m.euro_sum,m.euro_sq,c.paths);
        const auto analytic = black_scholes_call(c);
        const bool passes = agrees(e.price, analytic, e.se);
        bool cross = true;
        std::cout << std::setprecision(12) << std::boolalpha
                  << "{\n  \"backend\":\"" << o.backend << "\", \"compiler\":\"" << __VERSION__
                  << "\", \"openmp_max_threads\":" << omp_get_max_threads()
                  << ", \"devices\":" << (o.backend=="cuda" ? o.devices : 0)
                  << ", \"measurement\":\"" << o.measurement << "\", \"host_tag\":\"" << o.host_tag
                  << "\", \"precision\":\"FP64\", \"timing_scope\":\"pricing_call_end_to_end\""
                  << ",\n  \"paths\":" << c.paths << ", \"steps\":" << c.steps << ", \"seed\":" << c.seed
                  << ", \"spot\":" << c.spot << ", \"strike\":" << c.strike << ", \"rate\":" << c.rate
                  << ", \"volatility\":" << c.volatility << ", \"years\":" << c.years
                  << ",\n  \"warmups\":" << o.warmups << ", \"repeats\":" << o.repeats
                  << ", \"elapsed_seconds\":[";
        for (std::size_t i=0; i<times.size(); ++i) std::cout << (i?",":"") << times[i];
        std::cout << "], \"median_seconds\":" << median << ", \"paths_per_second\":" << c.paths/median
                  << ",\n  \"asian_price\":" << a.price << ", \"asian_se\":" << a.se
                  << ", \"asian_approx_95pct_ci\":[" << a.price-1.96*a.se << "," << a.price+1.96*a.se
                  << "],\n  \"european_price\":" << e.price << ", \"european_se\":" << e.se
                  << ", \"black_scholes\":" << analytic << ", \"european_within_five_se\":" << passes;
        if (o.compare_cpu) {
            const auto cpu = price_cpu(c);
            const auto ref = estimate(cpu.asian_sum,cpu.asian_sq,c.paths);
            const auto joint_se = std::hypot(a.se,ref.se);
            cross = agrees(a.price,ref.price,joint_se);
            std::cout << ",\n  \"cpu_asian_price\":" << ref.price << ", \"combined_se\":" << joint_se
                      << ", \"cpu_asian_within_five_combined_se\":" << cross;
        }
        std::cout << "\n}\n";
        return passes && cross ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "option_pricer: " << ex.what() << '\n';
        return 1;
    }
}
