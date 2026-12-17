// Checks of the matched filter: coloured noise measured, the statistic's law in noise alone, and a hidden shape found.

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>
#include <tyche/time_series/matched_filter.hpp>

namespace ts = tyche::time_series;

int main() {
  using std::numbers::pi;
  calx::verification::Suite s;
  constexpr std::size_t n = 1 << 16;
  constexpr double rate = 1024;
  // x_t = 0.9 x_{t−1} + noise: S(f) = 2/(rate |1 − 0.9 e^{−2πif/rate}|²)
  const auto density = [](double f) { return 2 / rate / std::norm(1.0 - 0.9 * std::polar(1.0, -2 * pi * f / rate)); };
  std::vector<double> x(n);
  calx::random::Stream z(5, 0, 0, 0);
  double v = 0;
  for (int i = 0; i < 200; i++) v = 0.9 * v + z.normal();
  for (double& q : x) q = v = 0.9 * v + z.normal();
  const auto S = ts::median_spectrum(x, rate, 1024);
  double mean = 0, worst = 0, count = 0;
  for (double f = 5; f < 500; f += 5) { const double r = S(f) / density(f) - 1; mean += r; worst = std::max(worst, std::fabs(r)); count++; }
  s.check("the spectrum of an autoregression by the median of its pieces (mean of the ratio, less one)", std::fabs(mean / count), 0.03);
  s.check("and nowhere far (ratio less one)", worst, 0.45);
  ts::NoiseSpectrum exact{1, {}};
  for (int f = 0; f <= 512; f++) exact.density.push_back(density(f));
  // a ringing pulse h(t) = e^{−t/τ} sin(2πf₀t), t > 0, whose transform is known
  const double tau = 0.05, f0 = 60;
  const ts::Shape h = [&](double f) { const std::complex<double> a(1 / tau, 2 * pi * f); return 2 * pi * f0 / (a * a + 4 * pi * pi * f0 * f0); };
  {
    const ts::MatchedFilter m(x, rate, exact, 10, 500);
    const auto r = m.series(h);
    double sum = 0, tail = 0;
    const std::size_t a = 1024, b = n - 1024;
    for (std::size_t i = a; i < b; i++) { const double q = std::norm(r[i]); sum += q; tail += q > 6; }
    s.check("in noise alone ρ² has mean two", std::fabs(sum / static_cast<double>(b - a) - 2), 0.12);
    s.check("and passes 6 as often as e^{−3} (relative)", std::fabs(tail / static_cast<double>(b - a) / std::exp(-3.0) - 1), 0.15);
  }
  {
    auto y = x;
    const double t0 = 30.1234, A = 12;
    for (std::size_t i = 0; i < n; i++) { const double t = static_cast<double>(i) / rate - t0; if (t > 0 && t < 2) y[i] += A * std::exp(-t / tau) * std::sin(2 * pi * f0 * t); }
    const ts::MatchedFilter m(y, rate, exact, 10, 500);
    const auto p = m.loudest(h, 1, 63, 8);
    const double want = A * m.optimal(h);
    s.check("a pulse is found where it was put (s)", std::fabs(p.time - t0), 2e-3, "s");
    s.check("as loud as it is, within three deviations", std::fabs(p.ratio - want), 3);
    s.check("its height (relative)", std::fabs(p.amplitude / A - 1), 3 / want);
    s.check("its phase (rad)", std::fabs(p.phase), 4 / want);
    s.check("and its bands agree (χ² a degree of freedom, less one)", std::fabs(p.chi_squared - 1), 1.2);
    // a blow of one sample is loud and is not the shape
    auto g = x;
    g[40000] += 60;
    const auto q = ts::MatchedFilter(g, rate, exact, 10, 500).loudest(h, 1, 63, 8);
    s.check("a blow is loud too (eight over its ratio)", 8 / q.ratio, 1);
    s.check("but its bands tell it (five over χ²)", 5 / q.chi_squared, 1);
  }
  return s.done();
}
