// Checks of tyche/probability/disc.hpp: Rayleigh's law, Rice's by its series, an ellipse against a fine sum, the small disc's limit, the greatest over scales.

#include <calx/verification/check.hpp>
#include <tyche/probability/disc.hpp>

using namespace tyche::probability;
using calx::verification::relative;

int main() {
  calx::verification::Suite s;
  s.check("about the centre: Rayleigh's 1 − exp(−ρ²/2σ²)", relative(disc_probability(0, 0, 2, 2, 3), 1 - std::exp(-9.0 / 8)), 1e-12);
  {
    // Σ_k Poisson(k; m²/2σ²) P(Gamma(k + 1) ≤ ρ²/2σ²)
    const double a = 0.5 * 2.5 * 2.5, x = 0.5 * 1.2 * 1.2;
    double sum = 0, p = std::exp(-a), tail = std::exp(-x), term = std::exp(-x);
    for (int k = 0; k < 200; k++) sum += p * (1 - tail), p *= a / (k + 1), term *= x / (k + 1), tail += term;
    s.check("off the centre: Rice's law by its series", relative(disc_probability(1.5, 2.0, 1, 1, 1.2), sum), 1e-11);
  }
  {
    const std::array<std::array<double, 2>, 2> C{{{4, 1.5}, {1.5, 1}}};
    const double det = 4 - 2.25;
    double sum = 0;
    const int n = 4000;
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        const double r = 2 * (i + 0.5) / n, t = 2 * std::numbers::pi * j / n, u = r * std::cos(t) - 1, v = r * std::sin(t) + 0.5;
        sum += r * std::exp(-0.5 * (u * u - 3 * u * v + 4 * v * v) / det);
      }
    sum *= 2.0 / n * 2 * std::numbers::pi / n / (2 * std::numbers::pi * std::sqrt(det));
    s.check("an ellipse, tilted, against a fine sum", relative(disc_probability({1, -0.5}, C, 2), sum), 1e-6);
  }
  {
    const double p = disc_probability(1000, 300, 800, 90, 10);
    s.check("a small disc", relative(p, 100.0 / (2 * 800 * 90) * std::exp(-0.5 * (1.5625 + 100.0 / 9))), 0.02);
    s.check("a narrow law within a wide disc", disc_probability(40, 20, 1e-3, 2e-3, 50) - 1, 1e-11);
    s.require("  and without", disc_probability(60, 20, 1e-3, 2e-3, 50) < 1e-100);
    const std::array<std::array<double, 2>, 2> C{{{100, 20}, {20, 400}}};
    const auto g = greatest_disc_probability({300, -100}, C, 5);
    double best = 0;
    for (double k = 1; k < 100; k *= 1.001) best = std::max(best, disc_probability({300, -100}, {{{k * k * 100, k * k * 20}, {k * k * 20, k * k * 400}}}, 5));
    s.check("the greatest over the covariance's scales", relative(g.probability, best), 1e-5);
  }
  return s.done();
}
