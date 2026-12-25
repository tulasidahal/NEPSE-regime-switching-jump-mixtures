#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int T = 1125;
constexpr int N_CHAINS = 4;
constexpr int N_SERIES = 200;
constexpr int SEED = 20261225;

using Params = std::array<double, 6>;
using Series = std::array<double, T>;
using Generator = std::mt19937_64;
using Uniform = std::uniform_real_distribution<double>;
using Normal = std::normal_distribution<double>;

const Params prior_mean = {0, 0, 2.5, 2.5, -3, 1};
const Params prior_sd = {1.5, .8, 1.5, 1.5, 1.5, 1.5};

// Rounded Cholesky factor from the original fitted proposal covariance.
const double L[6][6] = {
    { .10549 },
    {-.04223,  .04639 },
    { .02731, -.08093,  .28552 },
    {-.06543, -.16450,  .17846,  .24501 },
    {-.43370, -.00045,  .13858, -.11127,  .98487 },
    { .01873, -.15380,  .13471, -.00038, -.33748, .82068 }
};

double logistic(double z) {
    return 1 / (1 + std::exp(-z));
}

double log_posterior(const Params& z, const Series& u) {
    double lp = 0;
    for (int k = 0; k < 6; ++k) {
        if (std::abs(z[k]) > 20) {
            return -INFINITY;
        }
        const double d = (z[k] - prior_mean[k]) / prior_sd[k];
        lp -= .5 * d * d;
    }

    const double v0 = std::exp(z[0]);
    const double v1 = std::exp(z[0] + std::exp(z[1]));
    const double a = logistic(z[2]);
    const double b = logistic(z[3]);
    const double q = logistic(z[4]);
    const double j = std::exp(z[5]);
    if (!std::isfinite(v1)) {
        return -INFINITY;
    }

    const double r = (1 - q) / std::sqrt(v0);
    const double s = (1 - q) / std::sqrt(v1);
    const double m = q / std::sqrt(v0 + j);
    const double n = q / std::sqrt(v1 + j);
    const double f = 1 / v0, g = 1 / v1;
    const double h = 1 / (v0 + j), k = 1 / (v1 + j);
    double w = (1 - b) / (2 - a - b);

    // u[t] is -y[t]^2/2, so the common Gaussian normalizer cancels.
    for (double ut : u) {
        const double low = w * (r * std::exp(ut * f) + m * std::exp(ut * h));
        const double high = (1 - w) * (s * std::exp(ut * g) + n * std::exp(ut * k));
        const double density = low + high;
        if (!(density > 0)) {
            return -INFINITY;
        }
        lp += std::log(density);
        w = (a * low + (1 - b) * high) / density;
    }
    return lp;
}

Series generate_series(int id, Generator& rng, Uniform& uniform, Normal& normal) {
    const double q = id < 100 ? .01 : .10;
    const double j = (id / 50) % 2 == 0 ? .10 : 2.;
    Series u;
    bool high = uniform(rng) < .5;
    for (int t = 0; t < T; ++t) {
        const double v = (high ? 4.5 : 1) + (uniform(rng) < q ? j : 0);
        const double e = normal(rng);
        u[t] = -.5 * e * e * v;
        if (uniform(rng) < .05) {
            high = !high;
        }
    }
    return u;
}

void sample_chain(const Series& u, int steps, int burn, Generator& rng,
                  Uniform& uniform, Normal& normal, std::ofstream& out,
                  int id, int chain) {
    Params z = {0, .4, 3, 3, -3, 1};
    for (double& value : z) {
        value += .25 * normal(rng);
    }

    double lp = log_posterior(z, u);
    int accepted = 0;
    for (int i = 0; i < steps; ++i) {
        Params proposal = z;
        Params noise;
        for (int k = 0; k < 6; ++k) {
            noise[k] = normal(rng);
            for (int t = 0; t <= k; ++t) {
                proposal[k] += L[k][t] * noise[t];
            }
        }

        const double next = log_posterior(proposal, u);
        if (std::log(uniform(rng)) < next - lp) {
            z = proposal;
            lp = next;
            ++accepted;
        }

        if (i >= burn) {
            out.write(reinterpret_cast<const char*>(z.data()), sizeof(double) * z.size());
        }
    }
    if (accepted == 0) {
        std::cerr << "No accepted proposals: series " << id << ", chain " << chain << '\n';
    }
}

void run_series(int id, int steps, int burn, const std::filesystem::path& dir) {
    Generator rng(SEED + 10 * id);
    Uniform uniform(0, 1);
    Normal normal;
    const Series u = generate_series(id, rng, uniform, normal);

    const auto path = dir / (std::to_string(id) + ".bin");
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open " + path.string());
    }

    for (int chain = 1; chain <= N_CHAINS; ++chain) {
        rng.seed(SEED + 10 * id + chain);
        normal.reset();
        sample_chain(u, steps, burn, rng, uniform, normal, out, id, chain);
    }

    out.close();
    if (!out) {
        throw std::runtime_error("Failed to write " + path.string());
    }
}

std::vector<int> replicate_ids(int argc, char* argv[]) {
    if (argc <= 2) {
        std::vector<int> ids(N_SERIES);
        std::iota(ids.begin(), ids.end(), 0);
        return ids;
    }

    std::set<int> ids;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        std::size_t pos = 0;
        const int id = std::stoi(arg, &pos);
        if (pos != arg.size() || id < 0 || id >= N_SERIES || !ids.insert(id).second) {
            throw std::invalid_argument("Use distinct replicate IDs from 0 to 199.");
        }
    }
    return {ids.begin(), ids.end()};
}

int main(int argc, char* argv[]) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "main";
        if (mode != "main" && mode != "pilot") {
            std::cerr << "Usage: ./simulate [main|pilot] [replicate IDs]\n";
            return 1;
        }

        const int steps = mode == "main" ? 32000 : 8000;
        const int burn = mode == "main" ? 8000 : 2000;
        const auto ids = replicate_ids(argc, argv);
        const auto dir = std::filesystem::path("runs") / mode / "draws";
        std::filesystem::create_directories(dir);

        int failures = 0;
        #pragma omp parallel for schedule(dynamic) reduction(+:failures)
        for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
            try {
                run_series(ids[i], steps, burn, dir);
                #pragma omp critical
                std::cout << "Completed series " << ids[i] << '\n' << std::flush;
            } catch (const std::exception& e) {
                ++failures;
                #pragma omp critical
                std::cerr << e.what() << '\n';
            }
        }
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
