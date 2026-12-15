// Distances between the laws two samples show, the score of a sampled law against a value, and the bootstrap of
// blocks of a series (decision 0038).
//
// Two runs of a model are compared by the laws of what they show, not value by value. Every distance here says its
// normalisation, since the literature's differ by constant factors and a tolerance means nothing until it is stated.
//
// - Wasserstein-1. W₁(P, Q) = ∫ |F_P(x) − F_Q(x)| dx on the line, exactly, for the empirical laws of two samples of any
//   sizes: their pooled points sorted, |F_P − F_Q| constant between neighbours (Vallender 1974, Theory Probab. Appl.
//   18, 784–786). By the Kantorovich–Rubinstein duality it is the greatest difference of the means of a 1-Lipschitz
//   observable under the two laws, which is why it is used for climates (Paxton et al. 2022, J. Climate 35, 1215).
//   scipy.stats.wasserstein_distance.
// - Kolmogorov–Smirnov, two samples. D = sup_x |F_P(x) − F_Q(x)|, its supremum taken over the pooled points with ties
//   counted together; scipy.stats.ks_2samp's statistic. Its p-value is Kolmogorov's limiting law,
//   Q(λ) = 2 Σ_{j≥1} (−1)^{j−1} e^{−2 j² λ²} (scipy.stats.kstwobign.sf), at λ = √n_e D with n_e = n m/(n + m), and in
//   the corrected form at λ = (√n_e + 0.12 + 0.11/√n_e) D, which holds the level for samples of a few dozen
//   (Stephens 1970, J. R. Statist. Soc. B 32, 115–122). Both assume independent draws: for the states of a run,
//   which are correlated, the p-value is far too small, and the statistic's sampling error is read from the
//   bootstrap of blocks below instead.
// - Hellinger, on common bins. With p and q the shares of two samples in declared bins, three forms are in use:
//       squared     H² = ½ Σ_b (√p_b − √q_b)²                    Arnold et al. 2013, eq. 6.2; Gagne et al. 2020, eq. 9
//       root        H  = √(½ Σ_b (√p_b − √q_b)²) = √(1 − Σ √(p_b q_b))    Kühbacher et al. 2026, App. E, eq. 11
//       euclidean   √(Σ_b (√p_b − √q_b)²) = √2 · root               Legendre and Legendre's D17 (tyche::multivariate)
//   squared and root lie in [0, 1], euclidean in [0, √2]. Only root and euclidean are metrics. Bins are equal in width
//   over the pooled range unless edges are given; a value outside the edges is counted in no bin and reported.
// - CRPS of an ensemble. For members x_1..x_M and a value y, the continuous ranked probability score of the ensemble's
//   empirical law is (1/M) Σ |x_i − y| − (1/(2M²)) Σ_{i,j} |x_i − x_j| (Gneiting and Raftery 2007, JASA 102, 359–378,
//   eq. 21). The fair form divides the second sum by 2M(M − 1) instead: it is unbiased for the CRPS of the law the
//   members are drawn from, whatever M (Ferro 2014, Q. J. R. Meteorol. Soc. 140, 1917–1923). Both in O(M log M),
//   by Σ_{i<j} |x_(i) − x_(j)| = Σ_i x_(i) (2i − M − 1) over the sorted members.
// - The bootstrap of blocks. A series is resampled by circular blocks of a declared length ℓ, each starting at a point
//   drawn uniformly and wrapping round the end (Politis and Romano 1992, in Exploring the Limits of Bootstrap, Wiley,
//   263–270; Künsch 1989, Ann. Statist. 17, 1217–1241, for the moving blocks it corrects at the ends). It keeps the
//   dependence within ℓ steps, so that the sampling error of a statistic of a correlated run is not read as that of
//   independent draws. With ℓ = 1 it is Efron's bootstrap. Two series compared are resampled independently.
//
// Draws come from the caller's stream, so that a bootstrap is reproduced from its key.
#pragma once

#include <calx/random/stream.hpp>
#include <tyche/testing/bootstrap.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyche::testing {

namespace laws_detail {

inline std::vector<double> sorted(std::span<const double> x, const char* who) {
  std::vector<double> s;
  s.reserve(x.size());
  for (double v : x) {
    if (!std::isfinite(v)) throw std::invalid_argument(std::string(who) + ": a value that is not finite");
    s.push_back(v);
  }
  if (s.empty()) throw std::invalid_argument(std::string(who) + ": an empty sample");
  std::sort(s.begin(), s.end());
  return s;
}

// The mean, standard error and percentile interval of a bootstrap's values, as bootstrap() gives them.
inline void finish(Bootstrap& out, double confidence) {
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("block_bootstrap: a confidence lies strictly between 0 and 1");
  if (out.values.empty()) return;
  double sum = 0;
  for (double v : out.values) sum += v;
  out.mean = sum / static_cast<double>(out.values.size());
  if (out.values.size() > 1) {
    double ss = 0;
    for (double v : out.values) ss += (v - out.mean) * (v - out.mean);
    out.se = std::sqrt(ss / static_cast<double>(out.values.size() - 1));
  }
  std::vector<double> sorted = out.values;
  std::sort(sorted.begin(), sorted.end());
  out.low = detail::quantile_sorted(sorted, (1 - confidence) / 2);
  out.high = detail::quantile_sorted(sorted, (1 + confidence) / 2);
}

}  // namespace laws_detail

// W₁ between the empirical laws of two samples, in the units of the values.
inline double wasserstein1(std::span<const double> a, std::span<const double> b) {
  const auto x = laws_detail::sorted(a, "wasserstein1"), y = laws_detail::sorted(b, "wasserstein1");
  const double n = static_cast<double>(x.size()), m = static_cast<double>(y.size());
  std::size_t i = 0, j = 0;
  double total = 0, compensation = 0;
  double at = std::min(x[0], y[0]);
  while (i < x.size() || j < y.size()) {
    // The next point at which either distribution function jumps.
    const double next = (j == y.size() || (i < x.size() && x[i] <= y[j])) ? x[i] : y[j];
    const double gap = (static_cast<double>(i) / n - static_cast<double>(j) / m) * (next - at);
    const double term = std::fabs(gap), t = total + term;  // Neumaier
    compensation += std::fabs(total) >= term ? (total - t) + term : (term - t) + total;
    total = t;
    while (i < x.size() && x[i] == next) i++;
    while (j < y.size() && y[j] == next) j++;
    at = next;
  }
  return total + compensation;
}

// Kolmogorov's limiting law: Q(λ) = Pr(√n D > λ) as n → ∞ (scipy.stats.kstwobign.sf).
inline double kolmogorov_upper(double lambda) {
  if (std::isnan(lambda)) return lambda;
  if (lambda <= 0) return 1;
  if (lambda < 0.2) {
    // 1 − Q(λ) = (√(2π)/λ) Σ_{j≥1} e^{−(2j−1)² π² / (8 λ²)}, which converges fast for small λ (and is 0 to rounding).
    const double c = std::numbers::pi * std::numbers::pi / (8 * lambda * lambda);
    double s = 0;
    for (int j = 1; j <= 20; j++) s += std::exp(-static_cast<double>((2 * j - 1) * (2 * j - 1)) * c);
    return 1 - std::sqrt(2 * std::numbers::pi) / lambda * s;
  }
  if (lambda < 1) {
    const double c = std::numbers::pi * std::numbers::pi / (8 * lambda * lambda);
    double s = 0;
    for (int j = 1; j <= 50; j++) {
      const double t = std::exp(-static_cast<double>((2 * j - 1) * (2 * j - 1)) * c);
      s += t;
      if (t < 1e-300) break;
    }
    return 1 - std::sqrt(2 * std::numbers::pi) / lambda * s;
  }
  double s = 0;
  for (int j = 1; j <= 100; j++) {
    const double t = std::exp(-2.0 * j * j * lambda * lambda);
    s += (j % 2 ? 1 : -1) * t;
    if (t < 1e-300) break;
  }
  return std::clamp(2 * s, 0.0, 1.0);
}

struct KolmogorovSmirnov {
  double statistic = std::numeric_limits<double>::quiet_NaN();  // D = sup |F_P − F_Q|, in [0, 1]
  double at = std::numeric_limits<double>::quiet_NaN();         // a point where it is attained
  double effective = 0;                                          // n_e = n m / (n + m)
  double p_limit = std::numeric_limits<double>::quiet_NaN();     // Q(√n_e D)
  double p_value = std::numeric_limits<double>::quiet_NaN();     // Q((√n_e + 0.12 + 0.11/√n_e) D), Stephens's form
};

inline KolmogorovSmirnov kolmogorov_smirnov(std::span<const double> a, std::span<const double> b) {
  const auto x = laws_detail::sorted(a, "kolmogorov_smirnov"), y = laws_detail::sorted(b, "kolmogorov_smirnov");
  const double n = static_cast<double>(x.size()), m = static_cast<double>(y.size());
  KolmogorovSmirnov r;
  r.statistic = 0, r.at = std::min(x[0], y[0]);
  std::size_t i = 0, j = 0;
  while (i < x.size() || j < y.size()) {
    const double next = (j == y.size() || (i < x.size() && x[i] <= y[j])) ? x[i] : y[j];
    while (i < x.size() && x[i] == next) i++;
    while (j < y.size() && y[j] == next) j++;
    const double d = std::fabs(static_cast<double>(i) / n - static_cast<double>(j) / m);
    if (d > r.statistic) r.statistic = d, r.at = next;
  }
  r.effective = n * m / (n + m);
  const double root = std::sqrt(r.effective);
  r.p_limit = kolmogorov_upper(root * r.statistic);
  r.p_value = kolmogorov_upper((root + 0.12 + 0.11 / root) * r.statistic);
  return r;
}

enum class HellingerForm { squared, root, euclidean };

// The two samples' counts in common bins.
struct Binned {
  std::vector<double> edges;               // bins [e_0, e_1), …, [e_{B−1}, e_B], the last closed
  std::vector<double> p, q;                // counts of the first and second sample
  std::size_t outside_p = 0, outside_q = 0;  // values outside the edges, counted in no bin
};

inline Binned binned(std::span<const double> a, std::span<const double> b, std::vector<double> edges) {
  if (edges.size() < 2) throw std::invalid_argument("binned: at least one bin");
  for (std::size_t k = 1; k < edges.size(); k++)
    if (!(edges[k] > edges[k - 1])) throw std::invalid_argument("binned: edges that do not increase");
  Binned r;
  r.edges = std::move(edges);
  const std::size_t B = r.edges.size() - 1;
  r.p.assign(B, 0), r.q.assign(B, 0);
  const auto put = [&](std::span<const double> x, std::vector<double>& c, std::size_t& outside) {
    for (double v : x) {
      if (!(v >= r.edges.front() && v <= r.edges.back())) { outside++; continue; }
      auto k = static_cast<std::size_t>(std::upper_bound(r.edges.begin(), r.edges.end(), v) - r.edges.begin());
      k = k == 0 ? 0 : k - 1;
      if (k >= B) k = B - 1;  // the last edge itself
      c[k] += 1;
    }
  };
  put(a, r.p, r.outside_p), put(b, r.q, r.outside_q);
  return r;
}

// Equal bins over the pooled range of the two samples.
inline Binned binned(std::span<const double> a, std::span<const double> b, std::size_t bins) {
  if (bins == 0) throw std::invalid_argument("binned: at least one bin");
  double lo = std::numeric_limits<double>::infinity(), hi = -lo;
  for (double v : a) lo = std::min(lo, v), hi = std::max(hi, v);
  for (double v : b) lo = std::min(lo, v), hi = std::max(hi, v);
  if (!(hi > lo)) throw std::invalid_argument("binned: the samples do not span an interval");
  std::vector<double> edges(bins + 1);
  for (std::size_t k = 0; k <= bins; k++) edges[k] = lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(bins);
  edges.back() = hi;
  return binned(a, b, std::move(edges));
}

// The Hellinger distance between the laws two count vectors show, in the declared form.
inline double hellinger(std::span<const double> p, std::span<const double> q, HellingerForm form) {
  if (p.size() != q.size() || p.empty()) throw std::invalid_argument("hellinger: counts in the same bins");
  double sp = 0, sq = 0;
  for (std::size_t k = 0; k < p.size(); k++) {
    if (!(p[k] >= 0) || !(q[k] >= 0)) throw std::invalid_argument("hellinger: counts that are not nonnegative");
    sp += p[k], sq += q[k];
  }
  if (!(sp > 0) || !(sq > 0)) throw std::invalid_argument("hellinger: a sample with no value in the bins");
  double sum = 0;  // Σ (√p − √q)², each term of one sign, so no cancellation
  for (std::size_t k = 0; k < p.size(); k++) {
    const double d = std::sqrt(p[k] / sp) - std::sqrt(q[k] / sq);
    sum += d * d;
  }
  switch (form) {
    case HellingerForm::squared: return 0.5 * sum;
    case HellingerForm::root: return std::sqrt(0.5 * sum);
    case HellingerForm::euclidean: return std::sqrt(sum);
  }
  return std::numeric_limits<double>::quiet_NaN();
}

inline double hellinger(const Binned& b, HellingerForm form) { return hellinger(b.p, b.q, form); }

// The CRPS of an ensemble's empirical law at a value; fair = true for Ferro's unbiased form (needs two members).
inline double crps_ensemble(std::span<const double> members, double y, bool fair = true) {
  const auto x = laws_detail::sorted(members, "crps_ensemble");
  if (!std::isfinite(y)) throw std::invalid_argument("crps_ensemble: a value that is not finite");
  const double M = static_cast<double>(x.size());
  if (fair && x.size() < 2) throw std::invalid_argument("crps_ensemble: the fair form needs two members");
  double first = 0, spread = 0;
  for (std::size_t i = 0; i < x.size(); i++) {
    first += std::fabs(x[i] - y);
    spread += x[i] * (2.0 * static_cast<double>(i + 1) - M - 1);  // Σ_{i<j} |x_(i) − x_(j)|
  }
  return first / M - spread / (fair ? M * (M - 1) : M * M);
}

// One circular block resample of a series: ceil(n/ℓ) blocks of length ℓ, the last cut to give n values.
inline std::vector<double> block_resample(std::span<const double> x, std::size_t block, calx::random::Stream& stream) {
  const std::size_t n = x.size();
  if (n == 0) throw std::invalid_argument("block_resample: an empty series");
  if (block == 0 || block > n) throw std::invalid_argument("block_resample: a block of 1 to n values");
  std::vector<double> out;
  out.reserve(n);
  while (out.size() < n) {
    const std::size_t start = static_cast<std::size_t>(stream.below(n));
    for (std::size_t k = 0; k < block && out.size() < n; k++) out.push_back(x[(start + k) % n]);
  }
  return out;
}

// The circular block bootstrap of a statistic of one series.
template <class Statistic>
inline Bootstrap block_bootstrap(std::span<const double> x, std::size_t block, std::size_t replicates, calx::random::Stream& stream,
                                 Statistic statistic, double confidence = 0.95) {
  if (replicates < 2) throw std::invalid_argument("block_bootstrap: two replicates or more");
  Bootstrap r;
  for (std::size_t b = 0; b < replicates; b++) {
    const auto resample = block_resample(x, block, stream);
    const double v = statistic(std::span<const double>(resample));
    if (std::isfinite(v)) r.values.push_back(v);
    else r.failed++;
  }
  laws_detail::finish(r, confidence);
  return r;
}

// The circular block bootstrap of a statistic of two series, each resampled independently.
template <class Statistic>
inline Bootstrap block_bootstrap(std::span<const double> x, std::span<const double> y, std::size_t block, std::size_t replicates,
                                 calx::random::Stream& stream, Statistic statistic, double confidence = 0.95) {
  if (replicates < 2) throw std::invalid_argument("block_bootstrap: two replicates or more");
  Bootstrap r;
  for (std::size_t b = 0; b < replicates; b++) {
    const auto u = block_resample(x, std::min(block, x.size()), stream);
    const auto v = block_resample(y, std::min(block, y.size()), stream);
    const double s = statistic(std::span<const double>(u), std::span<const double>(v));
    if (std::isfinite(s)) r.values.push_back(s);
    else r.failed++;
  }
  laws_detail::finish(r, confidence);
  return r;
}

}  // namespace tyche::testing
