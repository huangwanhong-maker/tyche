// The slow course of an unevenly sampled series: at each time, the median, or a straight line fitted, or a robust
// trend made of both, over the observations within half a window of it on either side.
//
// THE MEDIAN follows a slow trend and ignores what fills less than half the window (its breakdown point is
// 1/2), so that dividing or subtracting it removes the trend and leaves short features standing (Tukey 1977,
// Exploratory Data Analysis, ch. 7). A feature of duration D in a window V is not left whole: with q = D/V
// of the window far below the rest, the median is the quantile (1/2 − q)/(1 − q) of the rest, which for
// Gaussian noise is lower by about √(π/2) σ q (1.25 σ q) when q ≪ 1. So a window of three or more durations
// is used where the feature matters, and the loss is measured by putting known features in. What it leaves of a
// smooth trend g: nothing while g only rises or only falls and the noise is small; g''V²/32 at a crest; and under
// noise larger than g's change over the window it does as a mean does, g''V²/24 everywhere.
//
// Near an end a window of fixed width has more on one side than on the other, and the median follows a slope there
// with a lag: g' V/4 at the end itself, an error of the first order where the others are of the second. With
// `narrowest` below half the window, the half-width near an end is the distance to it instead, but never less than
// `narrowest`: the window is symmetric from `narrowest` inward, and what lies nearer the end is the caller's to leave
// out. Where `used` is given, observations marked 0 take no part in the medians but receive one: features already
// known do not pull the trend.
//
// The window is a length of time, not a count, so a gap makes a window poorer and never longer. Cost: O(n v)
// moves of contiguous memory for v observations in a window.
//
// THE LINE (running_line) is the least-squares straight line over the same window, read at its middle time: a local
// linear regression with a flat kernel (Cleveland 1979, J. Amer. Statist. Assoc. 74, 829; Fan and Gijbels 1996, Local
// Polynomial Modelling and Its Applications, §2.2). Where the window is full and even it is the mean. Where it is not,
// near an end, beside a gap or about features left out, a mean or a median follows a slope with a lag and the line does
// not. On a trend g it errs by g''V²/24 in a full window. O(n) altogether, by running sums.
//
// THE TREND (running_trend) puts the two together. The line is linear in the series, so what it leaves may be smoothed
// and added back ("twicing", Tukey 1977, §16): after p passes a wave of frequency ω keeps of its swing
// (1 − sinc(ωV/2))^p ≈ (ω²V²/24)^p, while the weight of an observation in its own trend, by which a short feature
// is lost, does not grow: 1/V at one pass, 1/V at two, 3/(4V) at three, per unit of time. (A median does not bear
// this: where the noise is small what it leaves are crests, which the next median passes over as outliers.) What the
// line lacks is robustness, and that is given it in rounds: the first trend is the median; observations farther than
// `clip` standard deviations from the trend (1.4826 times the median distance) take no part in the next. The first
// rounds are more lenient, by 2 for every round still to come, since the median's own errors at the crests of a wave
// would otherwise be taken for outliers, and the wave never followed there.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace tyche::time_series {

// NaN where a window holds no observation that is used.
inline std::vector<double> running_median(std::span<const double> t, std::span<const double> y, double window, std::span<const unsigned char> used = {}, double narrowest = std::numeric_limits<double>::infinity()) {
  const std::size_t n = t.size();
  if (y.size() != n || (!used.empty() && used.size() != n)) throw std::invalid_argument("tyche::time_series::running_median: one value for each time");
  if (!(window > 0) || !(narrowest > 0)) throw std::invalid_argument("tyche::time_series::running_median: a positive window, and a positive narrowest half of it");
  for (std::size_t i = 0; i < n; i++) {
    if (!std::isfinite(y[i]) || !std::isfinite(t[i])) throw std::invalid_argument("tyche::time_series::running_median: finite times and values");
    if (i > 0 && t[i] < t[i - 1]) throw std::invalid_argument("tyche::time_series::running_median: times in order");
  }
  std::vector<double> out(n), sorted;
  std::size_t lo = 0, hi = 0;          // the window holds [lo, hi)
  for (std::size_t i = 0; i < n; i++) {
    // Both ends of the window move forward only, whatever the half-width: it changes no faster than t does.
    const double half = std::min(0.5 * window, std::max(narrowest, std::min(t[i] - t.front(), t.back() - t[i])));
    while (hi < n && t[hi] - t[i] <= half) {
      if (used.empty() || used[hi]) sorted.insert(std::upper_bound(sorted.begin(), sorted.end(), y[hi]), y[hi]);
      hi++;
    }
    while (t[i] - t[lo] > half) {
      if (used.empty() || used[lo]) sorted.erase(std::lower_bound(sorted.begin(), sorted.end(), y[lo]));
      lo++;
    }
    const std::size_t m = sorted.size();
    out[i] = m == 0 ? std::numeric_limits<double>::quiet_NaN() : m % 2 ? sorted[m / 2] : 0.5 * (sorted[m / 2 - 1] + sorted[m / 2]);
  }
  return out;
}

// NaN where a window holds fewer than two observations that are used, or all at one time.
inline std::vector<double> running_line(std::span<const double> t, std::span<const double> y, double window, std::span<const unsigned char> used = {}, double narrowest = std::numeric_limits<double>::infinity()) {
  const std::size_t n = t.size();
  if (y.size() != n || (!used.empty() && used.size() != n)) throw std::invalid_argument("tyche::time_series::running_line: one value for each time");
  if (!(window > 0) || !(narrowest > 0)) throw std::invalid_argument("tyche::time_series::running_line: a positive window, and a positive narrowest half of it");
  std::vector<double> out(n, std::numeric_limits<double>::quiet_NaN());
  if (n == 0) return out;
  // Sums over the observations before each, of times and values taken from the middle of the series.
  struct Sums { double n = 0, t = 0, tt = 0, y = 0, ty = 0; };
  const double middle = 0.5 * (t.front() + t.back());
  double level = 0;
  for (std::size_t i = 0; i < n; i++) {
    if (!std::isfinite(y[i]) || !std::isfinite(t[i])) throw std::invalid_argument("tyche::time_series::running_line: finite times and values");
    if (i > 0 && t[i] < t[i - 1]) throw std::invalid_argument("tyche::time_series::running_line: times in order");
    level += (y[i] - level) / static_cast<double>(i + 1);
  }
  std::vector<Sums> sum(n + 1);
  for (std::size_t i = 0; i < n; i++) {
    sum[i + 1] = sum[i];
    if (!used.empty() && !used[i]) continue;
    const double x = t[i] - middle, v = y[i] - level;
    Sums& s = sum[i + 1];
    s.n += 1;
    s.t += x;
    s.tt += x * x;
    s.y += v;
    s.ty += x * v;
  }
  std::size_t lo = 0, hi = 0;
  for (std::size_t i = 0; i < n; i++) {
    const double half = std::min(0.5 * window, std::max(narrowest, std::min(t[i] - t.front(), t.back() - t[i])));
    while (hi < n && t[hi] - t[i] <= half) hi++;
    while (t[i] - t[lo] > half) lo++;
    const Sums &a = sum[lo], &b = sum[hi];
    const double m = b.n - a.n;
    if (m < 2) continue;
    const double x = (b.t - a.t) / m, v = (b.y - a.y) / m;
    const double xx = (b.tt - a.tt) / m - x * x, xv = (b.ty - a.ty) / m - x * v;
    if (!(xx > 1e-9 * half * half)) continue;
    out[i] = level + v + xv / xx * (t[i] - middle - x);
  }
  return out;
}

struct TrendOptions {
  double window = 1;
  int passes = 3;
  int rounds = 3;
  double clip = 4;                                                  // standard deviations
  double narrowest = std::numeric_limits<double>::infinity();       // half the window near an end, at least
};

// NaN where no trend can be had.
inline std::vector<double> running_trend(std::span<const double> t, std::span<const double> y, const TrendOptions& o, std::span<const unsigned char> used = {}) {
  if (o.passes < 1 || o.rounds < 0 || !(o.clip > 0)) throw std::invalid_argument("tyche::time_series::running_trend: one pass or more, no negative rounds, a positive clip");
  const std::size_t n = t.size();
  std::vector<double> trend = running_median(t, y, o.window, used, o.narrowest), distance, rest(n);
  std::vector<unsigned char> in(n);
  for (int round = 0; round < o.rounds; round++) {
    distance.clear();
    for (std::size_t i = 0; i < n; i++) if ((used.empty() || used[i]) && std::isfinite(trend[i])) distance.push_back(std::fabs(y[i] - trend[i]));
    if (distance.empty()) break;
    std::nth_element(distance.begin(), distance.begin() + static_cast<std::ptrdiff_t>(distance.size() / 2), distance.end());
    const double far = std::ldexp(o.clip, o.rounds - 1 - round) * 1.4826 * distance[distance.size() / 2];
    for (std::size_t i = 0; i < n; i++) in[i] = (used.empty() || used[i]) && std::isfinite(trend[i]) && std::fabs(y[i] - trend[i]) <= far;
    std::vector<double> next = running_line(t, y, o.window, in, o.narrowest);
    for (int pass = 1; pass < o.passes; pass++) {
      for (std::size_t i = 0; i < n; i++) {
        rest[i] = std::isfinite(next[i]) ? y[i] - next[i] : 0;
        if (!std::isfinite(next[i])) in[i] = 0;
      }
      const auto more = running_line(t, rest, o.window, in, o.narrowest);
      for (std::size_t i = 0; i < n; i++) next[i] += more[i];
    }
    trend = std::move(next);
  }
  return trend;
}

}  // namespace tyche::time_series
