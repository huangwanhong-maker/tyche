// The probability that a normal point of the plane falls in a disc (decision 0040).
//
// For independent components of deviations σ₁, σ₂ and mean (m₁, m₂), and the disc |x| ≤ ρ about the origin, one integral is done by the error function and the other by quadrature:
//   P = ∫_{−ρ}^{ρ} φ((x − m₁)/σ₁)/σ₁ · ½[erf((m₂ + c)/(√2σ₂)) − erf((m₂ − c)/(√2σ₂))] dx,  c = √(ρ² − x²),
// with x = ρ sin θ, which takes away the corner at the ends. It is the probability of collision of two bodies that pass quickly and in a straight line, in the plane normal to
// their relative velocity, ρ the sum of their radii (Foster and Estes 1992; Alfano 2005). For ρ small beside σ it tends to (ρ²/2σ₁σ₂) exp(−½(m₁²/σ₁² + m₂²/σ₂²)).
//
// A probability that is small because the covariance is large says little: greatest_disc_probability() scales the covariance to make it greatest, which bounds it whatever the scale.
//
// Checks: tests/check_disc.cpp.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include <calx/optimisation/minimise.hpp>
#include <calx/quadrature/gauss_kronrod.hpp>

namespace tyche::probability {

inline double disc_probability(double m1, double m2, double s1, double s2, double radius) {
  if (!(s1 > 0 && s2 > 0 && radius >= 0)) throw std::invalid_argument("tyche::probability::disc_probability: deviations above 0, a radius of 0 or more");
  if (radius == 0) return 0;
  if (s1 < s2) std::swap(s1, s2), std::swap(m1, m2);  // the narrow direction by the error function
  m2 = std::fabs(m2);
  const double k = 1 / (std::numbers::sqrt2 * s2);
  auto f = [&](double t) {
    const double x = radius * std::sin(t), c = radius * std::cos(t), u = (x - m1) / s1;
    const double a = (m2 - c) * k, b = (m2 + c) * k;  // a < b
    const double inner = a > 0 ? std::erfc(a) - std::erfc(b) : std::erf(b) - std::erf(a);
    return std::exp(-0.5 * u * u) * inner * c;
  };
  // Break at the mean's place, where a narrow law could be missed.
  const double h = std::numbers::pi / 2, at = std::asin(std::clamp(m1 / radius, -1.0, 1.0)), w = std::min(h, 8 * s1 / radius);
  std::array<double, 5> p{-h, std::max(-h, at - w), at, std::min(h, at + w), h};
  double sum = 0;
  for (std::size_t i = 0; i + 1 < p.size(); i++)
    if (p[i + 1] > p[i]) sum += calx::quadrature::integrate(f, p[i], p[i + 1], 0, 1e-12).value;
  return 0.5 * sum / (s1 * std::sqrt(2 * std::numbers::pi));
}
// With a covariance [[a, b], [b, d]].
inline double disc_probability(const std::array<double, 2>& mean, const std::array<std::array<double, 2>, 2>& C, double radius) {
  const double a = C[0][0], b = C[0][1], d = C[1][1], t = 0.5 * std::atan2(2 * b, a - d), c = std::cos(t), s = std::sin(t);
  const double l1 = a * c * c + 2 * b * s * c + d * s * s, l2 = a * s * s - 2 * b * s * c + d * c * c;
  if (!(l1 > 0 && l2 > 0)) throw std::invalid_argument("tyche::probability::disc_probability: a positive definite covariance");
  return disc_probability(c * mean[0] + s * mean[1], -s * mean[0] + c * mean[1], std::sqrt(l1), std::sqrt(l2), radius);
}
struct GreatestDisc { double probability = 0, scale = 1; };  // the covariance times scale²
inline GreatestDisc greatest_disc_probability(const std::array<double, 2>& mean, const std::array<std::array<double, 2>, 2>& C, double radius) {
  if (mean[0] * mean[0] + mean[1] * mean[1] <= radius * radius) return {1, 0};
  auto at = [&](double l) {
    const double k = std::exp(2 * l);
    return disc_probability(mean, {{{k * C[0][0], k * C[0][1]}, {k * C[1][0], k * C[1][1]}}}, radius);
  };
  const double det = C[0][0] * C[1][1] - C[0][1] * C[1][0], q = (C[1][1] * mean[0] * mean[0] - 2 * C[0][1] * mean[0] * mean[1] + C[0][0] * mean[1] * mean[1]) / det;
  const double guess = 0.5 * std::log(q / 2);  // where it is greatest for a small disc
  const auto m = calx::optimisation::brent_minimise([&](double l) { return -std::log(std::max(at(l), 1e-300)); }, guess - 2, guess + 2, 1e-10);
  return {at(m.x), std::exp(m.x)};
}

}  // namespace tyche::probability
