// Linear readouts of driven systems, and the baselines a reservoir must beat.
//
// A driven system (a recurrent network, a tank of water, any reservoir) is given an input sequence u_t and
// observed as a row of signals x_t. A *readout* is a linear map of that row, fitted by ridge regression on a
// training stretch, to a target sequence y_t; nothing inside the system is trained (Jaeger 2001, "The echo
// state approach to analysing and training recurrent neural networks", GMD Report 148; Maass, Natschläger and
// Markram 2002, Neural Computation 14, 2531–2560). What the readout achieves on a later, held-out stretch is
// the measure of what the system computes for that task.
//
// - fit_readout(): ridge regression with an unpenalised intercept. The columns and the target are centred on
//   the training rows, the slopes minimise ‖y − Xw‖² + λ‖w‖² by the QR factorisation of the augmented matrix
//   [X; √λ I] (never by the normal equations), and the intercept is ȳ − x̄ᵀw.
// - nrmse(): the root mean square error over a range, divided by the target's standard deviation on that range;
//   1 is the error of predicting the mean, 0 is exact.
// - memory_capacity(): Jaeger's short-term memory capacity (2002, "Short term memory in echo state networks",
//   GMD Report 152): MC_k is the squared correlation, on the held-out rows, between u_{t−k} and its best linear
//   readout, and MC = Σ_k MC_k. For an input with independent values MC ≤ N, the number of linearly independent
//   observed signals (Jaeger 2002, Proposition 2; Dambre, Verstraeten, Schrauwen and Massar 2012, Scientific
//   Reports 2, 514, for all capacities together). The estimate from a finite held-out stretch has a positive
//   bias of about (number of delays)/(test rows) in each term when the true capacity is zero.
// - narma(): the nonlinear autoregressive moving average benchmark of order n (Atiya and Parlos 2000, IEEE
//   Transactions on Neural Networks 11, 697–709, in the form used for reservoirs):
//     y_{t+1} = 0.3 y_t + 0.05 y_t Σ_{i=0}^{n−1} y_{t−i} + 1.5 u_{t−n+1} u_t + 0.1,
//   for inputs in [0, 0.5]. With n = 10 the recursion can diverge for unlucky inputs; narma() reports it.
// - tapped_delay(): the rows (u_t, u_{t−1}, ..., u_{t−m+1}): a delay line on the raw input, which holds memory
//   and no nonlinearity.
// - compare(): the comparison a claim of physical computation needs. The same task, split and penalty are given
//   to three sets of signals: the system's, those of its *linear twin* (the same system with its nonlinearity
//   removed, supplied by the caller), and a tapped delay line on the input. The system computes something for
//   the task only when it beats both; when a baseline wins, the readout or the memory did the work, and the
//   comparison says so. A caller with no linear twin passes an empty matrix, and the verdict then rests on the
//   delay line alone and says that too.
//
// Conventions. Rows are time steps. A Split trains on rows [washout, train_end) and tests on
// [train_end, rows). All divisors are population divisors.

#pragma once

#include <calx/linalg/qr.hpp>
#include <calx/linalg/rectangular.hpp>

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace tyche::learning {

using calx::linalg::Rectangular;

struct Split {
  std::size_t washout = 0, train_end = 0;
};

struct Readout {
  std::vector<double> weights;
  double intercept = 0;
};

namespace readout_detail {
inline void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("tyche::learning::readout: ") + what);
}
}  // namespace readout_detail

// Ridge regression of y on the rows [from, to) of X, with an unpenalised intercept.
inline Readout fit_readout(const Rectangular& X, std::span<const double> y, std::size_t from, std::size_t to, double ridge = 1e-8) {
  using readout_detail::require;
  require(X.rows == y.size(), "one target per row");
  require(from < to && to <= X.rows, "a non-empty range of rows");
  require(ridge >= 0 && std::isfinite(ridge), "a finite, non-negative penalty");
  const std::size_t n = to - from, p = X.cols;
  std::vector<double> xbar(p, 0.0);
  double ybar = 0;
  for (std::size_t t = from; t < to; t++) {
    for (std::size_t j = 0; j < p; j++) xbar[j] += X(t, j);
    ybar += y[t];
  }
  for (auto& v : xbar) v /= static_cast<double>(n);
  ybar /= static_cast<double>(n);
  Readout r;
  r.weights.assign(p, 0.0);
  if (p > 0) {
    Rectangular A(n + p, p);
    std::vector<double> rhs(n + p, 0.0);
    for (std::size_t i = 0; i < n; i++) {
      for (std::size_t j = 0; j < p; j++) A(i, j) = X(from + i, j) - xbar[j];
      rhs[i] = y[from + i] - ybar;
    }
    const double s = std::sqrt(ridge);
    for (std::size_t j = 0; j < p; j++) A(n + j, j) = s;
    r.weights = calx::linalg::least_squares(A, rhs);
  }
  r.intercept = ybar;
  for (std::size_t j = 0; j < p; j++) r.intercept -= xbar[j] * r.weights[j];
  return r;
}

inline std::vector<double> apply_readout(const Readout& r, const Rectangular& X) {
  readout_detail::require(X.cols == r.weights.size(), "as many columns as weights");
  std::vector<double> out(X.rows, r.intercept);
  for (std::size_t t = 0; t < X.rows; t++)
    for (std::size_t j = 0; j < X.cols; j++) out[t] += X(t, j) * r.weights[j];
  return out;
}

// The root mean square error of a prediction on rows [from, to), over the target's standard deviation there.
inline double nrmse(std::span<const double> prediction, std::span<const double> y, std::size_t from, std::size_t to) {
  using readout_detail::require;
  require(prediction.size() == y.size() && from < to && to <= y.size(), "sequences of one length and a non-empty range");
  const double n = static_cast<double>(to - from);
  double mean = 0, se = 0, var = 0;
  for (std::size_t t = from; t < to; t++) mean += y[t];
  mean /= n;
  for (std::size_t t = from; t < to; t++) {
    se += (prediction[t] - y[t]) * (prediction[t] - y[t]);
    var += (y[t] - mean) * (y[t] - mean);
  }
  require(var > 0, "a target that varies on the range");
  return std::sqrt(se / var);
}

// The held-out error of the best ridge readout of y from X.
inline double readout_error(const Rectangular& X, std::span<const double> y, Split split, double ridge = 1e-8) {
  const Readout r = fit_readout(X, y, split.washout, split.train_end, ridge);
  const auto pred = apply_readout(r, X);
  return nrmse(pred, y, split.train_end, X.rows);
}

// The rows (u_t, u_{t−1}, ..., u_{t−taps+1}), with zeros before the sequence begins.
inline Rectangular tapped_delay(std::span<const double> u, std::size_t taps) {
  Rectangular X(u.size(), taps);
  for (std::size_t t = 0; t < u.size(); t++)
    for (std::size_t j = 0; j < taps && j <= t; j++) X(t, j) = u[t - j];
  return X;
}

struct Narma {
  std::vector<double> y;
  bool bounded = true;  // false when the recursion left [−10, 10], which it can for order 10
};

inline Narma narma(std::span<const double> u, std::size_t order = 10) {
  readout_detail::require(order >= 1, "an order of one or more");
  Narma out;
  out.y.assign(u.size(), 0.0);
  for (std::size_t t = order - 1; t + 1 < u.size(); t++) {
    double sum = 0;
    for (std::size_t i = 0; i < order; i++) sum += out.y[t - i];
    out.y[t + 1] = 0.3 * out.y[t] + 0.05 * out.y[t] * sum + 1.5 * u[t + 1 - order] * u[t] + 0.1;
    if (!(std::fabs(out.y[t + 1]) <= 10)) {
      out.bounded = false;
      out.y[t + 1] = 0;
    }
  }
  return out;
}

struct Capacity {
  std::vector<double> by_delay;  // MC_k for k = 0 (or 1) ... max_delay
  double total = 0;
};

// Jaeger's memory capacity of the signals X for the input u: delays first_delay ... max_delay.
inline Capacity memory_capacity(const Rectangular& X, std::span<const double> u, Split split, std::size_t max_delay, double ridge = 1e-8,
                                std::size_t first_delay = 1) {
  using readout_detail::require;
  require(X.rows == u.size(), "one input per row");
  require(split.washout >= max_delay, "a washout of at least the largest delay");
  Capacity c;
  std::vector<double> target(u.size(), 0.0);
  for (std::size_t k = first_delay; k <= max_delay; k++) {
    for (std::size_t t = k; t < u.size(); t++) target[t] = u[t - k];
    const Readout r = fit_readout(X, target, split.washout, split.train_end, ridge);
    const auto pred = apply_readout(r, X);
    const double n = static_cast<double>(X.rows - split.train_end);
    double mp = 0, mt = 0;
    for (std::size_t t = split.train_end; t < X.rows; t++) mp += pred[t], mt += target[t];
    mp /= n, mt /= n;
    double cov = 0, vp = 0, vt = 0;
    for (std::size_t t = split.train_end; t < X.rows; t++) {
      cov += (pred[t] - mp) * (target[t] - mt);
      vp += (pred[t] - mp) * (pred[t] - mp);
      vt += (target[t] - mt) * (target[t] - mt);
    }
    const double mc = (vp > 0 && vt > 0) ? cov * cov / (vp * vt) : 0.0;
    c.by_delay.push_back(mc);
    c.total += mc;
  }
  return c;
}

struct Comparison {
  double system = 0;       // held-out NRMSE of the system's readout
  double linear_twin = 0;  // of its linear twin's; NaN when none was given
  double delay_line = 0;   // of a tapped delay line on the input
  bool has_twin = false;
  // The better of the baselines, and whether the system beats it.
  double best_baseline() const { return has_twin && linear_twin < delay_line ? linear_twin : delay_line; }
  bool system_wins() const { return system < best_baseline(); }
  // How many times smaller the system's error is than the best baseline's (below 1: a baseline wins).
  double gain() const { return best_baseline() / (system > 0 ? system : 1e-300); }
};

// One task given to the system, its linear twin (an empty matrix for none) and a delay line of `taps` taps.
inline Comparison compare(const Rectangular& system, const Rectangular& linear_twin, std::span<const double> u, std::span<const double> y,
                          Split split, std::size_t taps, double ridge = 1e-8) {
  Comparison c;
  c.system = readout_error(system, y, split, ridge);
  c.has_twin = linear_twin.rows > 0;
  c.linear_twin = c.has_twin ? readout_error(linear_twin, y, split, ridge) : std::nan("");
  c.delay_line = readout_error(tapped_delay(u, taps), y, split, ridge);
  return c;
}

}  // namespace tyche::learning
