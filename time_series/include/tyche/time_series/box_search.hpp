// A periodic box in an unevenly sampled series: a level that drops by a fixed depth for a fixed duration
// once every period, found by least squares over the period, the epoch, the duration and the depth.
//
// The law. Observations y_i at times t_i have independent Gaussian errors of known variance, weights
// w_i = 1/σ_i². Outside the box the mean is H, inside it H − δ; inside means |t_i − E − kP| < D/2 for some
// integer k (period P, epoch E the centre of a box, duration D). For fixed (P, E, D) the least-squares fit
// of (H, δ) is two weighted means. With W = Σ w, r = Σ_in w, and y centred so that Σ w y = 0, s = Σ_in w y,
//
//   δ̂ = −s W / (r (W − r)),   σ_δ = √(W / (r (W − r))),   S = δ̂/σ_δ = −s √(W / (r (W − r))),
//
// and the fit lowers χ² by exactly S² against a constant (Kovács, Zucker and Mazeh 2002, A&A 391, 369,
// eqs. 3–5, whose signal residue is SR = |S|/√W; the form with known errors is astropy's BoxLeastSquares,
// Hartman and Bakos 2016, A&C 17, 1). For one box fixed beforehand, S is standard normal when there is no
// box. The largest S over a search is not: it is the maximum of many dependent normals, and it grows
// with the trials, with any correlation of the noise and with its outliers. No formula for it is offered
// here; two nulls made from the series itself are, each searched as the series is.
//   permuted() cuts the observations into blocks of so many consecutive ones and puts the blocks in a random
//     order on the same times. It keeps the law of the values exactly, outliers included, and their
//     correlation within a block, and destroys every period longer than a block: its blocks must be longer
//     than the durations looked for. A real box not yet removed is scattered, not destroyed, and makes the
//     null louder, which errs toward finding less.
//   reflected() turns y about its mean, so that dips become rises. It keeps the correlation at every lag and
//     is valid for noise symmetric about its mean; a real box leaks into it through its harmonics, so remove
//     the box first (without()).
// From the largest S of a few such nulls, MaximumLaw reads how often noise reaches a given S. The law of the
// maximum of many is close to Gumbel's, exp(−exp(−(S − μ)/β)), fitted by its first two moments (mean
// μ + γβ, variance π²β²/6; Gumbel 1958, Statistics of Extremes, §6.2.6). Beyond the nulls that were drawn it is
// an extrapolation: a maximum of Gaussians has a lighter tail than Gumbel's, so that for such noise it errs
// toward finding less, and N nulls leave β uncertain by about 1.05 β/√N (the law's kurtosis is 5.4).
//
// Noise that is correlated. The mean of m observations then scatters more than 1/√(Σ w), and a box that ignores
// it claims too much, the more the longer it is (Pont, Zucker and Queloz 2006, MNRAS 373, 231). A BoxSeries may
// carry the factor F(D) ≥ 1 by which means over a duration D scatter beyond what the weights say; every error
// below is then multiplied by F(D), so that S is in units of the noise at the box's own duration, and lengths
// compete on equal terms. measure_noise() takes F from the series: boxes of length D are laid along the time, not
// folded, half a length apart, and F(D) is 1.4826 times the median over them of |Σ w (y − m)|/√(Σ w), m the median
// box's mean; 1 for white Gaussian noise. (About the mean of all it would be wrong: deep dips draw the mean away
// from the level at which the series spends its time.) Being medians, they are moved neither by accidents nor by
// dips that fill a small part of the time; where the dips fill much of it they count as noise. What holds between
// events D or more apart is not in it; that the nulls and event_statistics() answer.
//
// The search. For each trial period the phases are put in N equal bins whose width is at most the
// shortest duration over `bins`; a box is a run of whole bins; its lengths go from the shortest to the
// longest duration, each at most `ratio` times the one before, and the last may be up to a bin longer than
// asked. What is reported is the exact S of the box reported. Cost: O(n) per period for the binning and O(N)
// per length.
//
// What the grids lose. A true box of duration D met by a trial box of the same length whose centre is off
// by ε keeps a fraction 1 − |ε|/D of its signal. Bins of width b give |ε| ≤ b/2, hence a loss of at most
// 1/(2·bins). A trial period off by ΔP moves the last box against the first by (T/P) ΔP over a span T;
// box_periods() steps so that this drift is `drift`·D between neighbours, and the nearest trial, with its
// epoch fitted in the middle, is off by at most drift·D/4 at either end. A box of length D' = D(1 + x)
// keeps 1/√(1 + x) when it contains the true one. All this is for D ≪ P and boxes that hold many
// observations: with ten in a box, one more or less moves S by as much as the grid does.
//
// Dips that repeat. box_events() measures each box by itself, against the level on either side of it or
// the whole series'.
// Under independent errors the events' depths scatter as their errors say. Where they scatter more
// (correlated noise, Pont, Zucker and Queloz 2006, MNRAS 373, 231; a box that is one accident repeated by
// folding), event_statistics() says so, and gives the standard error that the scatter itself implies,
// which does not assume independence within an event but only between events.

#pragma once

#include <calx/scheduler/parallel_for.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <map>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyche::time_series {

// A box measured on a series.
struct Box {
  double period = 0, duration = 0;
  double epoch = 0;          // the centre of the first box at or after the series' first time
  double level = 0;          // H, the weighted mean outside
  double depth = 0;          // δ̂, positive for a dip
  double error = 0;          // σ_δ from the weights, times the series' F(D)
  double snr = 0;            // δ̂/error; with F = 1 the root of the fall in χ²
  std::size_t inside = 0;    // observations inside
};

// The series a box is looked for in: times, values, and weights 1/σ² (or one weight for all).
class BoxSeries {
 public:
  BoxSeries(std::span<const double> t, std::span<const double> y, std::span<const double> weights) : t_(t.begin(), t.end()), w_(weights.begin(), weights.end()) {
    const std::size_t n = t_.size();
    if (y.size() != n || w_.size() != n) throw std::invalid_argument("tyche::time_series::BoxSeries: one value and one weight for each time");
    if (n < 3) throw std::invalid_argument("tyche::time_series::BoxSeries: three observations or more");
    for (std::size_t i = 0; i < n; i++) {
      if (!std::isfinite(t_[i]) || !std::isfinite(y[i])) throw std::invalid_argument("tyche::time_series::BoxSeries: finite times and values (leave out what is missing)");
      if (!(w_[i] > 0) || !std::isfinite(w_[i])) throw std::invalid_argument("tyche::time_series::BoxSeries: positive weights");
      if (i > 0 && !(t_[i] > t_[i - 1])) throw std::invalid_argument("tyche::time_series::BoxSeries: times in increasing order");
      total_ += w_[i];
      mean_ += w_[i] * y[i];
    }
    mean_ /= total_;
    wy_.resize(n);
    for (std::size_t i = 0; i < n; i++) wy_[i] = w_[i] * (y[i] - mean_);
  }
  // Errors all alike, of standard deviation sigma.
  BoxSeries(std::span<const double> t, std::span<const double> y, double sigma) : BoxSeries(t, y, std::vector<double>(t.size(), inverse_square(sigma))) {}

  std::size_t size() const { return t_.size(); }
  double span() const { return t_.back() - t_.front(); }
  double mean() const { return mean_; }
  double total() const { return total_; }
  const std::vector<double>& times() const { return t_; }
  const std::vector<double>& weights() const { return w_; }
  const std::vector<double>& centred() const { return wy_; }   // w (y − ȳ)
  double value(std::size_t i) const { return mean_ + wy_[i] / w_[i]; }

  // F(D): by how much means over a duration D scatter beyond what the weights say; 1 until told otherwise.
  // Between the durations of the table it is interpolated in their logarithm, beyond them it is the nearest's.
  double noise(double duration) const {
    if (noise_.empty()) return 1;
    if (duration <= noise_.front().first) return noise_.front().second;
    for (std::size_t i = 1; i < noise_.size(); i++) {
      const auto& [a, f] = noise_[i - 1];
      const auto& [b, g] = noise_[i];
      if (duration <= b) return f + (g - f) * std::log(duration / a) / std::log(b / a);
    }
    return noise_.back().second;
  }
  const std::vector<std::pair<double, double>>& noise_table() const { return noise_; }
  // The same series with such a table: durations increasing, factors 1 or more.
  BoxSeries with_noise(std::vector<std::pair<double, double>> table) const {
    for (std::size_t i = 0; i < table.size(); i++)
      if (!(table[i].first > 0) || !(table[i].second >= 1) || !std::isfinite(table[i].second) || (i > 0 && !(table[i].first > table[i - 1].first)))
        throw std::invalid_argument("tyche::time_series::BoxSeries: a table of increasing durations with factors of 1 or more");
    BoxSeries r = *this;
    r.noise_ = std::move(table);
    return r;
  }

  // The series turned about its mean: dips become rises.
  BoxSeries reflected() const {
    BoxSeries r = *this;
    for (auto& v : r.wy_) v = -v;
    return r;
  }
  // The series with blocks of `block` consecutive observations (the last one shorter) in a random order on the
  // same times, each value keeping its weight.
  template <class Stream>
  BoxSeries permuted(std::size_t block, Stream& z) const {
    if (block < 1) throw std::invalid_argument("tyche::time_series::BoxSeries: a block of one observation or more");
    const std::size_t n = size(), m = (n + block - 1) / block;
    std::vector<std::size_t> order(m);
    for (std::size_t i = 0; i < m; i++) order[i] = i;
    for (std::size_t i = m; i > 1; i--) std::swap(order[i - 1], order[std::min(i - 1, static_cast<std::size_t>(z.uniform() * static_cast<double>(i)))]);
    BoxSeries r = *this;
    std::size_t k = 0;
    for (std::size_t b : order) {
      for (std::size_t i = b * block; i < std::min(n, (b + 1) * block); i++, k++) {
        r.w_[k] = w_[i];
        r.wy_[k] = wy_[i];
      }
    }
    return r;
  }
  // The series without the observations within `factor` durations of a box's centres, on either side.
  BoxSeries without(const Box& b, double factor = 1.0) const {
    std::vector<double> t, y, w;
    for (std::size_t i = 0; i < size(); i++) {
      if (std::fabs(offset(t_[i], b.period, b.epoch)) < factor * b.duration) continue;
      t.push_back(t_[i]);
      y.push_back(value(i));
      w.push_back(w_[i]);
    }
    return BoxSeries(t, y, w).with_noise(noise_);
  }
  // t − (the nearest centre of a box), in [−P/2, P/2].
  static double offset(double t, double period, double epoch) { return (t - epoch) - period * std::nearbyint((t - epoch) / period); }

 private:
  static double inverse_square(double sigma) {
    if (!(sigma > 0) || !std::isfinite(sigma)) throw std::invalid_argument("tyche::time_series::BoxSeries: a positive standard deviation");
    return 1 / (sigma * sigma);
  }
  std::vector<double> t_, w_, wy_;
  std::vector<std::pair<double, double>> noise_;
  double total_ = 0, mean_ = 0;
};

// F at each of the durations given (increasing), from the series itself; a duration at which fewer than 20 boxes
// hold half the observations that the densest one does takes the factor of the one before.
inline std::vector<std::pair<double, double>> measure_noise(const BoxSeries& s, std::span<const double> durations) {
  std::vector<std::pair<double, double>> table;
  const auto& t = s.times();
  double last = 1;
  for (double d : durations) {
    if (!(d > 0)) throw std::invalid_argument("tyche::time_series::measure_noise: positive durations");
    struct Cell { double w = 0, y = 0; std::size_t n = 0; };
    std::vector<Cell> half(static_cast<std::size_t>(s.span() / (0.5 * d)) + 2);      // boxes are two neighbouring halves
    for (std::size_t i = 0; i < s.size(); i++) {
      Cell& c = half[static_cast<std::size_t>((t[i] - t.front()) / (0.5 * d))];
      c.w += s.weights()[i];
      c.y += s.centred()[i];
      c.n++;
    }
    std::size_t most = 0;
    for (std::size_t k = 0; k + 1 < half.size(); k++) most = std::max(most, half[k].n + half[k + 1].n);
    std::vector<double> w, y, z;
    for (std::size_t k = 0; k + 1 < half.size(); k++) {
      if (2 * (half[k].n + half[k + 1].n) < std::max<std::size_t>(most, 1) || !(half[k].w + half[k + 1].w > 0)) continue;
      w.push_back(half[k].w + half[k + 1].w);
      y.push_back(half[k].y + half[k + 1].y);
      z.push_back(y.back() / w.back());
    }
    if (z.size() >= 20) {
      std::nth_element(z.begin(), z.begin() + static_cast<std::ptrdiff_t>(z.size() / 2), z.end());
      const double m = z[z.size() / 2];
      for (std::size_t k = 0; k < z.size(); k++) z[k] = std::fabs(y[k] - m * w[k]) / std::sqrt(w[k]);
      std::nth_element(z.begin(), z.begin() + static_cast<std::ptrdiff_t>(z.size() / 2), z.end());
      last = std::max(1.0, 1.4826 * z[z.size() / 2]);
    }
    table.emplace_back(d, last);
  }
  return table;
}

// The box at a given period, epoch and duration, with no binning: the exact least-squares fit.
inline Box box_at(const BoxSeries& s, double period, double epoch, double duration) {
  if (!(period > 0) || !(duration > 0) || !(duration < period)) throw std::invalid_argument("tyche::time_series::box_at: 0 < duration < period");
  double r = 0, q = 0;
  std::size_t inside = 0;
  for (std::size_t i = 0; i < s.size(); i++) {
    if (std::fabs(BoxSeries::offset(s.times()[i], period, epoch)) < 0.5 * duration) {
      r += s.weights()[i];
      q += s.centred()[i];
      inside++;
    }
  }
  Box b;
  b.period = period;
  b.duration = duration;
  b.epoch = epoch + period * std::ceil((s.times().front() - epoch) / period);
  b.inside = inside;
  b.level = s.mean();
  if (inside == 0 || inside == s.size()) return b;
  const double out = s.total() - r;
  b.level = s.mean() - q / out;
  b.depth = -q * s.total() / (r * out);
  b.error = std::sqrt(s.total() / (r * out)) * s.noise(duration);
  b.snr = b.depth / b.error;
  return b;
}

// A period to try and the durations to try with it.
struct BoxTrial { double period = 0, shortest = 0, longest = 0; };

struct BoxOptions {
  double bins = 5;            // bins in the shortest duration
  double ratio = 1.25;        // each length at most this times the one before
  std::size_t least = 5;      // observations a box must hold
};

// Trial periods from `first` to `last`, each step moving the last box against the first by drift·D(P) over
// the span T: P_{k+1} = P_k (1 + drift·D(P_k)/T). D(P) is the duration expected at P.
template <std::invocable<double> Duration>
std::vector<double> box_periods(double first, double last, double span, Duration&& duration, double drift = 1.0 / 3) {
  if (!(first > 0) || !(last >= first) || !(span > 0) || !(drift > 0)) throw std::invalid_argument("tyche::time_series::box_periods: 0 < first ≤ last, a positive span and drift");
  std::vector<double> p;
  for (double x = first; x <= last;) {
    p.push_back(x);
    const double d = duration(x);
    if (!(d > 0)) throw std::invalid_argument("tyche::time_series::box_periods: a positive duration at every period");
    x *= 1 + drift * d / span;
  }
  return p;
}

// The best box (the deepest dip by its S) at each trial period. A period at which no admissible box dips
// has S = 0. The answer for a period does not depend on the others, nor on the number of threads.
inline std::vector<Box> box_search(const BoxSeries& s, std::span<const BoxTrial> trials, const BoxOptions& o = {}, std::size_t threads = 1) {
  if (!(o.bins >= 1) || !(o.ratio > 1) || o.least < 1) throw std::invalid_argument("tyche::time_series::box_search: bins ≥ 1, ratio > 1, least ≥ 1");
  for (const auto& q : trials) {
    if (!(q.period > 0) || !(q.shortest > 0) || !(q.longest >= q.shortest) || !(q.longest < q.period / 2))
      throw std::invalid_argument("tyche::time_series::box_search: 0 < shortest ≤ longest < period/2");
  }
  const std::size_t n = s.size();
  const double start = s.times().front(), W = s.total();
  std::vector<double> tr(n);
  for (std::size_t i = 0; i < n; i++) tr[i] = s.times()[i] - start;
  const double* w = s.weights().data();
  const double* wy = s.centred().data();
  std::vector<Box> out(trials.size());
  struct Cell { double w, y, n; };
  calx::scheduler::ThreadPool pool(threads);
  std::vector<std::vector<Cell>> scratch(pool.size());
  calx::scheduler::parallel_for(pool, trials.size(), 16, [&](std::size_t begin, std::size_t end, std::size_t thread) {
    auto& c = scratch[thread];
    for (std::size_t j = begin; j < end; j++) {
      const BoxTrial& q = trials[j];
      const auto N = static_cast<std::size_t>(std::ceil(q.period * o.bins / q.shortest));
      const double width = q.period / static_cast<double>(N), inverse = 1 / q.period, scale = static_cast<double>(N);
      const auto longest = std::min(N / 2, static_cast<std::size_t>(std::ceil(q.longest / width - 1e-9)));
      // c[k + 1] holds bin k; then the bins again, so that a box may run over the end of the period.
      c.assign(N + longest + 1, Cell{0, 0, 0});
      for (std::size_t i = 0; i < n; i++) {
        const double x = tr[i] * inverse;
        auto k = static_cast<std::size_t>((x - static_cast<double>(static_cast<long long>(x))) * scale);
        if (k >= N) k = N - 1;
        Cell& a = c[k + 1];
        a.w += w[i];
        a.y += wy[i];
        a.n += 1;
      }
      for (std::size_t k = 0; k < longest; k++) c[N + 1 + k] = c[1 + k];
      for (std::size_t k = 1; k < c.size(); k++) {
        c[k].w += c[k - 1].w;
        c[k].y += c[k - 1].y;
        c[k].n += c[k - 1].n;
      }
      double best = 0;           // the largest s²/(r (W − r) F²) with s < 0
      std::size_t at = 0, length = 0;
      for (auto L = std::max<std::size_t>(1, static_cast<std::size_t>(q.shortest / width + 0.5)); L <= longest;) {
        const double f = s.noise(static_cast<double>(L) * width), less = 1 / (f * f);
        for (std::size_t k = 0; k < N; k++) {
          const double y = c[k + L].y - c[k].y;
          if (!(y < 0)) continue;
          const double r = c[k + L].w - c[k].w;
          if (c[k + L].n - c[k].n < static_cast<double>(o.least) - 0.5 || !(W - r > 0)) continue;
          const double v = y * y / (r * (W - r)) * less;
          if (v > best) { best = v; at = k; length = L; }
        }
        const auto next = static_cast<std::size_t>(static_cast<double>(L) * o.ratio);
        if (L == longest) break;
        L = std::min(longest, std::max(L + 1, next));
      }
      Box& b = out[j];
      b.period = q.period;
      b.level = s.mean();
      if (length == 0) continue;
      const double r = c[at + length].w - c[at].w, y = c[at + length].y - c[at].y;
      b.duration = static_cast<double>(length) * width;
      b.epoch = start + std::fmod((static_cast<double>(at) + 0.5 * static_cast<double>(length)) * width, q.period);
      b.inside = static_cast<std::size_t>(c[at + length].n - c[at].n + 0.5);
      b.level = s.mean() - y / (W - r);
      b.depth = -y * W / (r * (W - r));
      b.error = std::sqrt(W / (r * (W - r))) * s.noise(b.duration);
      b.snr = b.depth / b.error;
    }
  });
  return out;
}

// The box of largest S (the first of them in a tie); the series must have been searched at one period or more.
inline const Box& strongest(std::span<const Box> boxes) {
  if (boxes.empty()) throw std::invalid_argument("tyche::time_series::strongest: one box or more");
  return *std::max_element(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.snr < b.snr; });
}

// The law of the largest S that noise gives, from the largest S of several nulls (see above).
struct MaximumLaw {
  double location = 0, scale = 0;       // Gumbel's μ and β
  double largest = 0;                   // of the nulls
  std::size_t nulls = 0;
  // P(the largest S of noise ≥ S), and the S it reaches with probability alpha.
  double exceedance(double S) const { return -std::expm1(-std::exp(-(S - location) / scale)); }
  double level(double alpha) const {
    if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("tyche::time_series::MaximumLaw: a probability strictly between 0 and 1");
    return location - scale * std::log(-std::log1p(-alpha));
  }
};

inline MaximumLaw maximum_law(std::span<const double> maxima) {
  if (maxima.size() < 3) throw std::invalid_argument("tyche::time_series::maximum_law: the maxima of three nulls or more");
  const auto n = static_cast<double>(maxima.size());
  double m = 0, v = 0;
  for (double x : maxima) m += x / n;
  for (double x : maxima) v += (x - m) * (x - m) / (n - 1);
  if (!(v > 0)) throw std::invalid_argument("tyche::time_series::maximum_law: maxima that are not all alike");
  MaximumLaw a;
  a.scale = std::sqrt(6 * v) / std::numbers::pi;
  a.location = m - std::numbers::egamma * a.scale;
  a.largest = *std::max_element(maxima.begin(), maxima.end());
  a.nulls = maxima.size();
  return a;
}

// A box found on a grid, found again on finer grids about it: periods within `reach`·D of drift over the
// span, then four times closer, with finer bins and lengths; the answer measured without bins. Its S is
// never less than the exact S of the box given.
inline Box refine_box(const BoxSeries& s, const Box& b, double reach = 1.0, std::size_t threads = 1) {
  Box best = box_at(s, b.period, b.epoch, b.duration);
  BoxOptions o;
  o.ratio = 1.06;
  for (int round = 0; round < 3; round++) {
    o.bins = round == 0 ? 10 : 20;
    const double step = best.period * reach * best.duration / s.span() / 20;
    std::vector<BoxTrial> trials;
    for (int k = -20; k <= 20; k++) {
      const double p = best.period + k * step;
      if (p > 0) trials.push_back({p, 0.7 * best.duration, std::min(1.4 * best.duration, 0.49 * p)});
    }
    const auto found = box_search(s, trials, o, threads);
    for (const auto& f : found) {
      if (f.snr <= 0) continue;
      const Box e = box_at(s, f.period, f.epoch, f.duration);
      if (e.snr > best.snr) best = e;
    }
    reach /= 4;
  }
  return best;
}

// S at every phase: boxes of one period and one duration whose centres are period/n apart, n being `bins` to
// a duration, the first centred at `epoch`. Where the series holds nothing but white noise these are standard
// normals; their spread, outside a box that is there, is what the series' own correlated noise does to S at
// this period and duration (the idea of the model-shift test: Coughlin et al. 2016, ApJS 224, 12, §3.2.3;
// Thompson et al. 2018, ApJS 235, 38, §A.3.4). NaN where a box holds fewer than `least` observations.
inline std::vector<double> box_phases(const BoxSeries& s, double period, double epoch, double duration, int bins = 8, std::size_t least = 5) {
  if (!(period > 0) || !(duration > 0) || !(duration < 0.5 * period) || bins < 1) throw std::invalid_argument("tyche::time_series::box_phases: 0 < duration < period/2, bins ≥ 1");
  const auto n = static_cast<std::size_t>(std::ceil(period / duration * bins));
  const double width = period / static_cast<double>(n);
  const auto length = std::max<std::size_t>(1, static_cast<std::size_t>(std::lround(duration / width)));
  struct Cell { double w = 0, y = 0, n = 0; };
  std::vector<Cell> c(n + length + 1);
  const double origin = epoch - 0.5 * static_cast<double>(length) * width;
  for (std::size_t i = 0; i < s.size(); i++) {
    const double x = (s.times()[i] - origin) / period;
    const auto k = std::min(n - 1, static_cast<std::size_t>((x - std::floor(x)) * static_cast<double>(n)));
    c[k + 1].w += s.weights()[i];
    c[k + 1].y += s.centred()[i];
    c[k + 1].n += 1;
  }
  for (std::size_t k = 0; k < length; k++) c[n + 1 + k] = c[1 + k];
  for (std::size_t k = 1; k < c.size(); k++) {
    c[k].w += c[k - 1].w;
    c[k].y += c[k - 1].y;
    c[k].n += c[k - 1].n;
  }
  std::vector<double> out(n);
  const double f = s.noise(duration);
  for (std::size_t k = 0; k < n; k++) {
    const double r = c[k + length].w - c[k].w, y = c[k + length].y - c[k].y;
    out[k] = c[k + length].n - c[k].n < static_cast<double>(least) - 0.5 || !(s.total() - r > 0) ? std::nan("") : -y * std::sqrt(s.total() / (r * (s.total() - r))) / f;
  }
  return out;
}

// One occurrence of a box, against the level on either side of it or the whole series'.
struct BoxEvent {
  long number = 0;                     // 0 at the box's epoch
  double time = 0;                     // its centre
  double depth = 0, error = 0;         // from the weights and the series' F(D)
  std::size_t inside = 0, outside = 0;
};

// Each occurrence that holds `least` observations inside and as many about it: the level is the weighted
// mean of what lies from 0.75 to 0.5 + `halo` durations of the centre. With halo 0 the level is the box's own and
// nothing is asked of what lies about it: every observation inside is then in one event or another (`least` 1), and
// the events' mean depth is the box's.
inline std::vector<BoxEvent> box_events(const BoxSeries& s, const Box& b, double halo = 1.5, std::size_t least = 3) {
  struct Sums { double r = 0, q = 0, ro = 0, qo = 0; std::size_t in = 0, out = 0; };
  if (!(b.period > 0) || !(b.duration > 0)) throw std::invalid_argument("tyche::time_series::box_events: a box with a period and a duration");
  std::map<long, Sums> sums;
  for (std::size_t i = 0; i < s.size(); i++) {
    const double t = s.times()[i], d = std::fabs(BoxSeries::offset(t, b.period, b.epoch)) / b.duration;
    if (d >= 0.5 + halo) continue;
    Sums& e = sums[std::lround((t - b.epoch) / b.period)];
    if (d < 0.5) { e.r += s.weights()[i]; e.q += s.centred()[i]; e.in++; }
    else if (d >= 0.75) { e.ro += s.weights()[i]; e.qo += s.centred()[i]; e.out++; }
  }
  std::vector<BoxEvent> out;
  const double f = s.noise(b.duration);
  for (const auto& [k, e] : sums) {
    const bool beside = halo > 0;
    if (e.in < least || (beside && e.out < least)) continue;
    const double level = beside ? e.qo / e.ro : b.level - s.mean();
    out.push_back({k, b.epoch + static_cast<double>(k) * b.period, level - e.q / e.r, std::sqrt(1 / e.r + (beside ? 1 / e.ro : 0)) * f, e.in, e.out});
  }
  return out;
}

// What a set of events says together.
struct EventStatistics {
  std::size_t events = 0;
  double depth = 0;            // the weighted mean of the events' depths
  double error = 0;            // its standard error if the weights are right and the errors independent
  double chi2 = 0;             // of the depths about their mean, on events − 1 degrees of freedom
  double inflation = 1;        // √(χ²/(events − 1)), and 1 when less (Birge's ratio); NaN for one event
  double snr = 0;              // depth / (error · inflation)
  double largest_share = 0;    // the largest part one event has in the sum of depths over variances
};

inline EventStatistics event_statistics(std::span<const BoxEvent> events) {
  EventStatistics a;
  a.events = events.size();
  if (events.empty()) return a;
  double W = 0, S = 0, top = 0;
  for (const auto& e : events) {
    const double w = 1 / (e.error * e.error);
    W += w;
    S += w * e.depth;
    top = std::max(top, w * e.depth);
  }
  a.depth = S / W;
  a.error = 1 / std::sqrt(W);
  a.largest_share = S > 0 ? top / S : 0;
  for (const auto& e : events) a.chi2 += (e.depth - a.depth) * (e.depth - a.depth) / (e.error * e.error);
  a.inflation = events.size() > 1 ? std::max(1.0, std::sqrt(a.chi2 / static_cast<double>(events.size() - 1))) : std::nan("");
  a.snr = events.size() > 1 ? a.depth / (a.error * a.inflation) : std::nan("");
  return a;
}

}  // namespace tyche::time_series
