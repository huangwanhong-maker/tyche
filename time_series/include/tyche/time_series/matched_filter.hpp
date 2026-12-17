// A known shape looked for in coloured noise (Wiener 1949; Turin 1960; Allen et al. 2012, PRD 85, 122006; Allen 2005, PRD 71, 062001).
//
// Noise of one-sided spectral density S(f), ⟨ñ(f)ñ*(f′)⟩ = ½S(f)δ(f − f′), gives two series the product
//
//   (a|b) = 4 Re ∫ ã(f) b̃*(f)/S(f) df.                                                                        (1)
//
// For data x = n + A h the statistic that tells best is (x|h)/√(h|h), of unit variance in noise alone and mean A√(h|h), the shape's optimal
// signal-to-noise ratio. With the arrival and the phase unknown one takes, at every time at once by one transform,
//
//   ρ(t) = |z(t)|/σ,  z(t) = 4 ∫₀^∞ x̃ h̃*/S e^{2πift} df,  σ² = (h|h),                                        (2)
//
// whose square follows χ² with two degrees of freedom in Gaussian noise. A glitch is loud too but not the shape: cut into p bands of equal σ², a true
// signal gives each band ρ/p, so that
//
//   χ²_r = p/(2p − 2) Σ_i |z_i − z/p|²/σ²                                                                      (3)
//
// stands about one.
//
// S(f) is the median over half-overlapping pieces under Hann's window, which an event in a few pieces does not move, over the median's own bias for
// exponential laws, Σ(−1)^{k+1}/k.
//
// Shapes are functions of frequency in 1/Hz, h̃(f) = ∫h e^{−2πift}dt, with the arrival at t = 0. Checks: tests/check_matched_filter.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include <calx/transforms/fft.hpp>

namespace tyche::time_series {

struct NoiseSpectrum {
  double step = 0;               // Hz between entries
  std::vector<double> density;   // one-sided, from f = 0
  double operator()(double f) const {
    const double x = f / step;
    const std::size_t i = static_cast<std::size_t>(x);
    if (x < 0 || i + 1 >= density.size()) return INFINITY;
    const double t = x - static_cast<double>(i);
    return density[i] * (1 - t) + density[i + 1] * t;
  }
};

// Pieces of `length` samples (a power of two is quickest), each half over the last; `rate` in Hz.
inline NoiseSpectrum median_spectrum(std::span<const double> x, double rate, std::size_t length) {
  if (length < 8 || length % 2 || x.size() < length) throw std::invalid_argument("median_spectrum: a series of one piece or more, pieces of an even length");
  const std::size_t half = length / 2, pieces = (x.size() - length) / half + 1;
  std::vector<double> window(length);
  double power = 0;
  for (std::size_t i = 0; i < length; i++) { window[i] = 0.5 - 0.5 * std::cos(2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(length)); power += window[i] * window[i]; }
  std::vector<std::vector<double>> p(half + 1, std::vector<double>(pieces));
  for (std::size_t q = 0; q < pieces; q++) {
    double mean = 0;
    for (std::size_t i = 0; i < length; i++) mean += x[q * half + i];
    mean /= static_cast<double>(length);
    std::vector<std::complex<double>> a(length);
    for (std::size_t i = 0; i < length; i++) a[i] = (x[q * half + i] - mean) * window[i];
    calx::transforms::fft(a);
    for (std::size_t k = 0; k <= half; k++) p[k][q] = std::norm(a[k]) * (k == 0 || k == half ? 1 : 2) / (rate * power);
  }
  double bias = 0;
  for (std::size_t k = 1; k <= (pieces % 2 ? pieces : pieces - 1); k++) bias += (k % 2 ? 1.0 : -1.0) / static_cast<double>(k);
  NoiseSpectrum s;
  s.step = rate / static_cast<double>(length);
  for (auto& v : p) {
    const auto mid = v.begin() + static_cast<std::ptrdiff_t>(pieces / 2);
    std::nth_element(v.begin(), mid, v.end());
    double m = *mid;
    if (pieces % 2 == 0) m = 0.5 * (m + *std::max_element(v.begin(), mid));
    s.density.push_back(m / bias);
  }
  return s;
}

using Shape = std::function<std::complex<double>(double)>;

struct FilterPeak { double ratio = 0, time = 0, phase = 0, chi_squared = 0, amplitude = 0; };  // ρ, s, rad, χ²_r, and A = ρ/σ

class MatchedFilter {
 public:
  // The series, its rate and the noise; frequencies from `low` to `high` count. Its ends are eased over `ease` seconds.
  MatchedFilter(std::span<const double> x, double rate, NoiseSpectrum noise, double low, double high, double ease = 0.5) : n_(x.size()), rate_(rate), noise_(std::move(noise)) {
    if (n_ < 8 || !(low > 0 && high > low && high <= rate / 2)) throw std::invalid_argument("MatchedFilter: a series, and frequencies within it");
    std::vector<std::complex<double>> a(n_);
    double mean = 0;
    for (const double v : x) mean += v;
    mean /= static_cast<double>(n_);
    const double edge = ease * rate;
    for (std::size_t i = 0; i < n_; i++) {
      const double d = std::min(static_cast<double>(i), static_cast<double>(n_ - 1 - i)), w = d < edge ? 0.5 - 0.5 * std::cos(std::numbers::pi * d / edge) : 1;
      a[i] = (x[i] - mean) * w;
    }
    calx::transforms::fft(a);
    step_ = rate / static_cast<double>(n_);
    first_ = static_cast<std::size_t>(std::ceil(low / step_));
    last_ = std::min(n_ / 2, static_cast<std::size_t>(std::floor(high / step_)));
    // x̃/S, the sum's own weights within
    for (std::size_t k = first_; k <= last_; k++) { const double s = noise_(static_cast<double>(k) * step_); weight_.push_back(1 / s); data_.push_back(a[k] / rate / s); }
  }
  std::size_t size() const { return n_; }
  double step() const { return step_; }
  // √(h|h)
  double optimal(const Shape& h) const {
    double s = 0;
    for (std::size_t k = first_; k <= last_; k++) s += std::norm(h(static_cast<double>(k) * step_)) * weight_[k - first_];
    return std::sqrt(4 * step_ * s);
  }
  // z(t)/σ of (2) at every sample.
  std::vector<std::complex<double>> series(const Shape& h) const {
    std::vector<std::complex<double>> a(n_);
    double s = 0;
    for (std::size_t k = first_; k <= last_; k++) { const auto v = h(static_cast<double>(k) * step_); s += std::norm(v) * weight_[k - first_]; a[k] = data_[k - first_] * std::conj(v); }
    const double norm = 4 * step_ / std::sqrt(4 * step_ * s) * static_cast<double>(n_);
    calx::transforms::fft(a, true);
    for (auto& v : a) v *= norm;
    return a;
  }
  // The loudest moment between two times, with (3) over p bands; its time read between samples by a parabola.
  FilterPeak loudest(const Shape& h, double from, double to, int bands = 0) const {
    const auto z = series(h);
    const std::size_t a = static_cast<std::size_t>(std::max(0.0, from * rate_)), b = std::min(n_ - 1, static_cast<std::size_t>(to * rate_));
    if (a >= b) throw std::invalid_argument("MatchedFilter: a stretch of time within the series");
    std::size_t best = a;
    for (std::size_t i = a; i <= b; i++) if (std::norm(z[i]) > std::norm(z[best])) best = i;
    FilterPeak p;
    p.ratio = std::abs(z[best]);
    double shift = 0;
    if (best > 0 && best + 1 < n_) { const double l = std::abs(z[best - 1]), r = std::abs(z[best + 1]), c = l - 2 * p.ratio + r; if (c < 0) shift = 0.5 * (l - r) / c; p.ratio -= 0.25 * (l - r) * shift; }
    p.time = (static_cast<double>(best) + shift) / rate_;
    p.phase = std::arg(z[best]);
    const double sigma = optimal(h);
    p.amplitude = p.ratio / sigma;
    if (bands > 1) {
      const double t = static_cast<double>(best) / rate_, share = sigma * sigma / bands;
      std::vector<std::complex<double>> part(static_cast<std::size_t>(bands));
      std::vector<double> weigh(static_cast<std::size_t>(bands), 0.0);
      double sum = 0;
      std::complex<double> all = 0;
      for (std::size_t k = first_; k <= last_; k++) {
        const double f = static_cast<double>(k) * step_;
        const auto v = h(f);
        const std::size_t i = std::min(static_cast<std::size_t>(bands) - 1, static_cast<std::size_t>(sum / share));
        const double w = 4 * step_ * std::norm(v) * weight_[k - first_];
        const auto c = 4 * step_ * data_[k - first_] * std::conj(v) * std::polar(1.0, 2 * std::numbers::pi * f * t);
        part[i] += c; weigh[i] += w; all += c; sum += w;
      }
      double chi = 0;
      for (std::size_t i = 0; i < part.size(); i++) if (weigh[i] > 0) chi += std::norm(part[i] - all * (weigh[i] / sum)) / weigh[i];
      p.chi_squared = chi / (2.0 * bands - 2);
    }
    return p;
  }

 private:
  std::size_t n_ = 0, first_ = 0, last_ = 0;
  double rate_ = 0, step_ = 0;
  NoiseSpectrum noise_;
  std::vector<double> weight_;
  std::vector<std::complex<double>> data_;
};

}  // namespace tyche::time_series
