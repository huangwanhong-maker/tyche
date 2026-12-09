// Checks of linear readouts and their baselines (readout.hpp).
//
// - A noiseless linear target is recovered: weights and intercept to rounding, held-out error zero.
// - Ridge with one signal agrees with the closed form w = S_xy / (S_xx + λ) on centred data.
// - The intercept is not penalised: a large penalty sends the slopes to zero and the prediction to the mean.
// - NRMSE of the mean prediction is 1.
// - A delay line of m taps on an input of independent values has memory capacity 1 at each delay below m and
//   none beyond it, within the finite-sample bias; its total is m.
// - A stable linear recurrent system of N signals has total memory capacity at most N (Jaeger 2002), and a
//   generic one with independent input reaches it.
// - narma() satisfies its recursion; its order-2 form is exact against a hand computation.
// - compare(): on a task that is a product of delayed inputs, a linear system and a delay line both fail and a
//   system holding the product wins; on a linear delayed task the delay line is not beaten, and the verdict
//   says so.

#include <tyche/learning/readout.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <cmath>
#include <vector>

using namespace tyche::learning;

int main() {
  calx::verification::Suite s;
  calx::random::Stream rng(20261209, 1, 0, 0);

  // A noiseless linear target.
  {
    const std::size_t T = 400, p = 5;
    Rectangular X(T, p);
    std::vector<double> y(T);
    const double w[5] = {0.5, -1.25, 2.0, 0.0, 0.75};
    for (std::size_t t = 0; t < T; t++) {
      y[t] = 3.0;
      for (std::size_t j = 0; j < p; j++) {
        X(t, j) = rng.normal();
        y[t] += w[j] * X(t, j);
      }
    }
    const Readout r = fit_readout(X, y, 0, 300, 0.0);
    double err = std::fabs(r.intercept - 3.0);
    for (std::size_t j = 0; j < p; j++) err = std::max(err, std::fabs(r.weights[j] - w[j]));
    s.check("readout: a noiseless linear target's weights and intercept", err, 1e-12);
    s.check("readout: its held-out error", readout_error(X, y, {0, 300}, 0.0), 1e-12);
  }

  // One signal: the closed form of ridge.
  {
    const std::size_t T = 200;
    Rectangular X(T, 1);
    std::vector<double> y(T);
    for (std::size_t t = 0; t < T; t++) X(t, 0) = rng.normal(), y[t] = 1.7 * X(t, 0) + 0.3 * rng.normal() - 2.0;
    double xb = 0, yb = 0;
    for (std::size_t t = 0; t < T; t++) xb += X(t, 0), yb += y[t];
    xb /= T, yb /= T;
    double sxy = 0, sxx = 0;
    for (std::size_t t = 0; t < T; t++) sxy += (X(t, 0) - xb) * (y[t] - yb), sxx += (X(t, 0) - xb) * (X(t, 0) - xb);
    const double lambda = 25.0;
    const Readout r = fit_readout(X, y, 0, T, lambda);
    s.check("readout: ridge with one signal, w = S_xy/(S_xx + λ)", r.weights[0] - sxy / (sxx + lambda), 1e-12);
    s.check("readout: its intercept ȳ − x̄ w", r.intercept - (yb - xb * r.weights[0]), 1e-12);
    const Readout big = fit_readout(X, y, 0, T, 1e14);
    s.check("readout: an unpenalised intercept, the mean under a huge penalty", big.intercept - yb, 1e-9);
    std::vector<double> mean(T, yb);
    s.check("readout: the NRMSE of the mean prediction is 1", nrmse(mean, y, 0, T) - 1.0, 1e-12);
  }

  // Memory capacity of a delay line.
  {
    const std::size_t T = 6000, m = 8;
    std::vector<double> u(T);
    for (auto& v : u) v = rng.uniform(-1.0, 1.0);
    const Rectangular X = tapped_delay(u, m);
    const Capacity c = memory_capacity(X, u, {50, 3000}, 20, 1e-10, 0);
    double below = 0, beyond = 0;
    for (std::size_t k = 0; k < m; k++) below = std::max(below, std::fabs(c.by_delay[k] - 1.0));
    for (std::size_t k = m; k <= 20; k++) beyond = std::max(beyond, c.by_delay[k]);
    s.check("capacity: a delay line of 8 taps remembers delays 0 to 7 exactly", below, 1e-9);
    s.check("capacity: and nothing beyond (finite-sample bias)", beyond, 0.01);
    s.check("capacity: its total is the number of taps", c.total - static_cast<double>(m), 0.05);
  }

  // Memory capacity of a linear recurrent system: at most N, reached by a generic one.
  {
    const std::size_t T = 8000, N = 6;
    std::vector<double> u(T);
    for (auto& v : u) v = rng.uniform(-1.0, 1.0);
    // A ring with a feedback gain 0.9 around it and input to one node: x_{t+1} = 0.9 P x_t + e_0 u_t.
    Rectangular X(T, N);
    std::vector<double> x(N, 0.0), xn(N);
    for (std::size_t t = 0; t < T; t++) {
      for (std::size_t i = 0; i < N; i++) xn[i] = 0.9 * x[(i + N - 1) % N];
      xn[0] += u[t];
      x = xn;
      for (std::size_t i = 0; i < N; i++) X(t, i) = x[i];
    }
    const Capacity c = memory_capacity(X, u, {100, 4000}, 60, 1e-10, 0);
    s.require("capacity: a linear system of 6 signals has capacity at most 6", c.total <= 6.0 + 0.1);
    s.check("capacity: and this ring reaches it", c.total - 6.0, 0.1);
  }

  // NARMA.
  {
    const std::vector<double> u{0.1, 0.2, 0.3, 0.4, 0.5};
    const Narma n2 = narma(u, 2);
    // y_2 = 0.3·0 + 0 + 1.5 u_0 u_1 + 0.1; y_3 = 0.3 y_2 + 0.05 y_2 (y_2 + 0) + 1.5 u_1 u_2 + 0.1; ...
    const double y2 = 1.5 * 0.1 * 0.2 + 0.1;
    const double y3 = 0.3 * y2 + 0.05 * y2 * y2 + 1.5 * 0.2 * 0.3 + 0.1;
    const double y4 = 0.3 * y3 + 0.05 * y3 * (y3 + y2) + 1.5 * 0.3 * 0.4 + 0.1;
    s.check("narma: order 2 by hand", std::fabs(n2.y[2] - y2) + std::fabs(n2.y[3] - y3) + std::fabs(n2.y[4] - y4), 1e-15);
    std::vector<double> v(3000);
    for (auto& z : v) z = rng.uniform(0.0, 0.5);
    const Narma n10 = narma(v, 10);
    double worst = 0;
    for (std::size_t t = 9; t + 1 < v.size(); t++) {
      double sum = 0;
      for (std::size_t i = 0; i < 10; i++) sum += n10.y[t - i];
      worst = std::max(worst, std::fabs(n10.y[t + 1] - (0.3 * n10.y[t] + 0.05 * n10.y[t] * sum + 1.5 * v[t - 9] * v[t] + 0.1)));
    }
    s.require("narma: order 10 stays bounded on this input", n10.bounded);
    s.check("narma: order 10 satisfies its recursion", worst, 1e-15);
  }

  // The comparison.
  {
    const std::size_t T = 4000;
    std::vector<double> u(T), product(T, 0.0), delayed(T, 0.0);
    for (auto& v : u) v = rng.uniform(-1.0, 1.0);
    for (std::size_t t = 3; t < T; t++) product[t] = u[t - 1] * u[t - 3], delayed[t] = u[t - 2];
    // A linear twin: the delay line itself. A nonlinear system: the delay line and the products of its taps.
    const Rectangular lin = tapped_delay(u, 4);
    Rectangular nl(T, 4 + 6);
    for (std::size_t t = 0; t < T; t++) {
      for (std::size_t j = 0; j < 4; j++) nl(t, j) = lin(t, j);
      std::size_t c = 4;
      for (std::size_t a = 0; a < 4; a++)
        for (std::size_t b = a + 1; b < 4; b++) nl(t, c++) = lin(t, a) * lin(t, b);
    }
    const Comparison p = compare(nl, lin, u, product, {10, 2000}, 12);
    s.require("compare: a product of delayed inputs is beyond a linear twin and a delay line", p.linear_twin > 0.95 && p.delay_line > 0.95);
    s.check("compare: and within a system that holds the products", p.system, 1e-10);
    s.require("compare: so the system wins", p.system_wins() && p.gain() > 1e6);
    const Comparison d = compare(nl, lin, u, delayed, {10, 2000}, 12);
    s.require("compare: a delayed input is no evidence of computing: the delay line is not beaten", !d.system_wins() || d.gain() < 10);
    const Comparison none = compare(nl, Rectangular(), u, product, {10, 2000}, 12);
    s.require("compare: with no linear twin the verdict rests on the delay line", !none.has_twin && none.best_baseline() == none.delay_line);
  }

  return s.done();
}
