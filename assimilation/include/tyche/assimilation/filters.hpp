// The state of a system known through a model of its motion and measurements of it (decision 0040).
//
//   x_{k+1} = f_k(x_k) + w_k, w ~ N(0, Q);   y_k = h_k(x_k) + v_k, v ~ N(0, R).
//
// Kalman (1960, J. Basic Eng. 82, 35): when f and h are linear the law of x_k given y₁…y_k is normal, with the mean and covariance that predict() and update() carry exactly. The gain is
// K = PHᵀS⁻¹, S = HPHᵀ + R; the covariance is updated in Joseph's form, (I − KH)P(I − KH)ᵀ + KRKᵀ, symmetric and positive whatever the rounding. The innovations ν = y − h(x̂) are independent with
// covariance S, so that the likelihood of the record is the product of their densities, and Σ νᵀS⁻¹ν a χ² by which the model is tested (Schweppe 1965).
// Extended: f and h linearised at the estimate, the caller giving their Jacobians. Unscented (Julier and Uhlmann 1997; the weights of Wan and van der Merwe 2000): the mean and covariance carried by 2n + 1 points,
// exact for linear maps and to the second order for others, without derivatives. An update may refuse a measurement whose νᵀS⁻¹ν passes a gate.
//
// Rauch, Tung and Striebel (1965, AIAA J. 3, 1445): the same run backwards gives the law of every state given the whole record.
//
// Particles (Gordon, Salmond and Smith 1993, IEE Proc. F 140, 107): for any laws, the state's as a weighted sample, resampled systematically when the effective number falls below half.
//
// Batch: the initial state that best explains a whole record through a nonlinear model, by Levenberg and Marquardt's method on the residuals over their errors, with a prior if there is one; its covariance is (JᵀJ)⁻¹.
//
// Checks: tests/check_assimilation.cpp.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

#include <calx/linalg/cholesky.hpp>
#include <calx/linalg/dense.hpp>
#include <calx/linalg/rectangular.hpp>
#include <calx/random/stream.hpp>
#include <calx/solvers/systems.hpp>

namespace tyche::assimilation {

using calx::linalg::Matrix;
using calx::linalg::Rectangular;
using Vector = std::vector<double>;

struct Normal { Vector mean; Matrix covariance; };

struct Innovation {
  Vector residual;          // ν
  Matrix covariance;        // S
  double distance2 = 0;     // νᵀS⁻¹ν, a χ² of as many degrees as there are measurements
  double log_likelihood = 0;
  bool accepted = true;
};

namespace detail {
inline Matrix symmetric(Matrix P) {
  for (std::size_t i = 0; i < P.n; i++) for (std::size_t j = 0; j < i; j++) P(i, j) = P(j, i) = 0.5 * (P(i, j) + P(j, i));
  return P;
}
inline Rectangular transposed(const Rectangular& A) {
  Rectangular T(A.cols, A.rows);
  for (std::size_t i = 0; i < A.rows; i++) for (std::size_t j = 0; j < A.cols; j++) T(j, i) = A(i, j);
  return T;
}
inline Matrix sandwich(const Rectangular& A, const Matrix& P) { return symmetric(calx::linalg::to_square(A * (Rectangular::from_square(P) * transposed(A)))); }
inline Innovation innovation(const Vector& y, const Vector& expected, const Matrix& S, calx::linalg::Cholesky& f) {
  Innovation v;
  v.covariance = S;
  v.residual.resize(y.size());
  for (std::size_t i = 0; i < y.size(); i++) v.residual[i] = y[i] - expected[i];
  f = calx::linalg::cholesky(S);
  if (!f.positive_definite) throw std::runtime_error("tyche::assimilation: the innovation's covariance is not positive definite");
  const auto w = calx::linalg::cholesky_solve(f, v.residual);
  double log_det = 0;
  for (std::size_t i = 0; i < y.size(); i++) v.distance2 += w[i] * v.residual[i], log_det += 2 * std::log(f.l(i, i));
  v.log_likelihood = -0.5 * (v.distance2 + log_det + static_cast<double>(y.size()) * std::log(2 * std::numbers::pi));
  return v;
}
// K = C S⁻¹, C the covariance of state and measurement.
inline Rectangular gain(const Rectangular& C, const calx::linalg::Cholesky& f) {
  Rectangular K(C.rows, C.cols);
  for (std::size_t i = 0; i < C.rows; i++) {
    Vector c(C.cols);
    for (std::size_t j = 0; j < C.cols; j++) c[j] = C(i, j);
    const auto k = calx::linalg::cholesky_solve(f, c);
    for (std::size_t j = 0; j < C.cols; j++) K(i, j) = k[j];
  }
  return K;
}
}  // namespace detail

// ---- linear, and linearised -------------------------------------------------------------------------------------------

// The mean already carried by the model, F its Jacobian there.
inline Normal predict(const Normal& x, Vector carried, const Matrix& F, const Matrix& Q) {
  return {std::move(carried), detail::symmetric(F * x.covariance * calx::linalg::transpose(F) + Q)};
}
inline Normal predict(const Normal& x, const Matrix& F, const Matrix& Q) { return predict(x, calx::linalg::multiply(F, x.mean), F, Q); }

// expected = h(x̂), H its Jacobian. Beyond the gate the state is left as it was.
inline Innovation update(Normal& x, const Vector& y, const Vector& expected, const Rectangular& H, const Matrix& R, double gate = INFINITY) {
  if (H.rows != y.size() || H.cols != x.mean.size() || R.n != y.size()) throw std::invalid_argument("tyche::assimilation::update: H of one row for each measurement, R of their order");
  calx::linalg::Cholesky f;
  auto v = detail::innovation(y, expected, detail::sandwich(H, x.covariance) + R, f);
  if (v.distance2 > gate) { v.accepted = false; return v; }
  const auto K = detail::gain(Rectangular::from_square(x.covariance) * detail::transposed(H), f);
  const auto d = calx::linalg::multiply(K, v.residual);
  for (std::size_t i = 0; i < d.size(); i++) x.mean[i] += d[i];
  const Matrix J = Matrix::identity(x.mean.size()) - calx::linalg::to_square(K * H);
  x.covariance = detail::symmetric(J * x.covariance * calx::linalg::transpose(J) + detail::sandwich(K, R));
  return v;
}
inline Innovation update(Normal& x, const Vector& y, const Rectangular& H, const Matrix& R, double gate = INFINITY) {
  return update(x, y, calx::linalg::multiply(H, x.mean), H, R, gate);
}

// ---- smoothing ----------------------------------------------------------------------------------------------------------

struct Step { Normal predicted, filtered; Matrix F; };  // F carried the state before to this one
// The law of every state given the whole record.
inline std::vector<Normal> smooth(const std::vector<Step>& run) {
  std::vector<Normal> s(run.size());
  if (run.empty()) return s;
  s.back() = run.back().filtered;
  for (std::size_t k = run.size() - 1; k-- > 0;) {
    const auto& here = run[k].filtered;
    const auto& next = run[k + 1];
    const Matrix G = here.covariance * calx::linalg::transpose(next.F) * calx::linalg::inverse(next.predicted.covariance);
    Vector d(here.mean.size());
    for (std::size_t i = 0; i < d.size(); i++) d[i] = s[k + 1].mean[i] - next.predicted.mean[i];
    d = calx::linalg::multiply(G, d);
    s[k].mean = here.mean;
    for (std::size_t i = 0; i < d.size(); i++) s[k].mean[i] += d[i];
    s[k].covariance = detail::symmetric(here.covariance + G * (s[k + 1].covariance - next.predicted.covariance) * calx::linalg::transpose(G));
  }
  return s;
}

// ---- unscented --------------------------------------------------------------------------------------------------------------

struct Unscented {
  double alpha = 1e-1, beta = 2, kappa = 0;
  struct Carried { Normal law; Rectangular cross; };  // cross: the covariance of x and g(x)
  // The law of g(x), to the second order.
  template <class G>
  Carried through(const Normal& x, G&& g) const {
    const std::size_t n = x.mean.size();
    const double lambda = alpha * alpha * (static_cast<double>(n) + kappa) - static_cast<double>(n), spread = std::sqrt(static_cast<double>(n) + lambda);
    const auto f = calx::linalg::cholesky(x.covariance);
    if (!f.positive_definite) throw std::runtime_error("tyche::assimilation::Unscented: the covariance is not positive definite");
    std::vector<Vector> p{x.mean}, y;
    for (int side : {1, -1})
      for (std::size_t j = 0; j < n; j++) {
        p.push_back(x.mean);
        for (std::size_t i = 0; i < n; i++) p.back()[i] += side * spread * f.l(i, j);
      }
    for (const auto& q : p) y.push_back(g(q));
    const std::size_t m = y[0].size();
    const double w = 0.5 / (static_cast<double>(n) + lambda), w0 = lambda / (static_cast<double>(n) + lambda);
    Carried c{{Vector(m, 0.0), Matrix(m)}, Rectangular(n, m)};
    // The mean as a departure from the first point, which keeps its figures when the points are close.
    for (std::size_t i = 0; i < m; i++) {
      for (std::size_t k = 1; k < p.size(); k++) c.law.mean[i] += w * (y[k][i] - y[0][i]);
      c.law.mean[i] += y[0][i];
    }
    for (std::size_t k = 0; k < p.size(); k++) {
      const double q = k ? w : w0 + 1 - alpha * alpha + beta;
      for (std::size_t i = 0; i < m; i++) {
        for (std::size_t j = 0; j < m; j++) c.law.covariance(i, j) += q * (y[k][i] - c.law.mean[i]) * (y[k][j] - c.law.mean[j]);
        for (std::size_t j = 0; j < n; j++) c.cross(j, i) += q * (p[k][j] - x.mean[j]) * (y[k][i] - c.law.mean[i]);
      }
    }
    c.law.covariance = detail::symmetric(c.law.covariance);
    return c;
  }
  template <class F>
  Normal predict(const Normal& x, F&& f, const Matrix& Q) const {
    auto c = through(x, f).law;
    c.covariance = c.covariance + Q;
    return c;
  }
  template <class H>
  Innovation update(Normal& x, const Vector& y, H&& h, const Matrix& R, double gate = INFINITY) const {
    const auto c = through(x, h);
    calx::linalg::Cholesky f;
    auto v = detail::innovation(y, c.law.mean, c.law.covariance + R, f);
    if (v.distance2 > gate) { v.accepted = false; return v; }
    const auto K = detail::gain(c.cross, f);
    const auto d = calx::linalg::multiply(K, v.residual);
    for (std::size_t i = 0; i < d.size(); i++) x.mean[i] += d[i];
    x.covariance = detail::symmetric(x.covariance - detail::sandwich(K, v.covariance));
    return v;
  }
};

// ---- particles -------------------------------------------------------------------------------------------------------------

struct Particles {
  std::vector<Vector> x;
  Vector weight;
  explicit Particles(std::vector<Vector> sample) : x(std::move(sample)), weight(x.size(), 1.0 / static_cast<double>(x.size())) {}
  double effective() const {
    double s = 0;
    for (double w : weight) s += w * w;
    return 1 / s;
  }
  Normal law() const {
    const std::size_t n = x.at(0).size();
    Normal g{Vector(n, 0.0), Matrix(n)};
    for (std::size_t k = 0; k < x.size(); k++) for (std::size_t i = 0; i < n; i++) g.mean[i] += weight[k] * x[k][i];
    for (std::size_t k = 0; k < x.size(); k++)
      for (std::size_t i = 0; i < n; i++) for (std::size_t j = 0; j < n; j++) g.covariance(i, j) += weight[k] * (x[k][i] - g.mean[i]) * (x[k][j] - g.mean[j]);
    return g;
  }
  // The logarithm of the likelihood of a measurement, whose law given the state is log_likelihood(x); resampled when fewer than half count.
  template <class L>
  double update(L&& log_likelihood, calx::random::Stream& rng) {
    Vector l(x.size());
    double most = -INFINITY;
    for (std::size_t k = 0; k < x.size(); k++) most = std::max(most, l[k] = log_likelihood(x[k]));
    if (!(most > -INFINITY)) throw std::runtime_error("tyche::assimilation::Particles: no particle could have given this measurement");
    double s = 0;
    for (std::size_t k = 0; k < x.size(); k++) s += weight[k] *= std::exp(l[k] - most);
    for (double& w : weight) w /= s;
    if (effective() < 0.5 * static_cast<double>(x.size())) {
      const double step = 1.0 / static_cast<double>(x.size());
      double u = rng.uniform() * step, c = weight[0];
      std::vector<Vector> y;
      std::size_t i = 0;
      for (std::size_t k = 0; k < x.size(); k++, u += step) {
        while (u > c && i + 1 < x.size()) c += weight[++i];
        y.push_back(x[i]);
      }
      x = std::move(y);
      std::fill(weight.begin(), weight.end(), step);
    }
    return most + std::log(s);
  }
};

// ---- a whole record at once ---------------------------------------------------------------------------------------------------

struct BatchFit { Vector state; Matrix covariance; double chi2 = 0; std::size_t degrees = 0; int iterations = 0; bool converged = false; };
// residuals(x): each (measured − modelled)/σ; jacobian(x): their derivatives, or differences where none is given. scale: the sizes of the state's components.
template <class R, class J>
inline BatchFit batch(R&& residuals, J&& jacobian, const Vector& start, const Vector& scale, const Normal* prior = nullptr) {
  const std::size_t n = start.size();
  if (scale.size() != n) throw std::invalid_argument("tyche::assimilation::batch: a scale for each component");
  Matrix W;  // of the prior: |Lᵀ… (x − x₀)|², with the inverse covariance's factor
  if (prior) W = calx::linalg::cholesky(calx::linalg::inverse(prior->covariance)).l;
  auto x_of = [&](const Vector& z) { Vector x(n); for (std::size_t i = 0; i < n; i++) x[i] = start[i] + scale[i] * z[i]; return x; };
  auto r = [&](const Vector& z) {
    const auto x = x_of(z);
    Vector v = residuals(x);
    if (prior)
      for (std::size_t j = 0; j < n; j++) {
        double s = 0;
        for (std::size_t i = j; i < n; i++) s += W(i, j) * (prior->mean[i] - x[i]);
        v.push_back(s);
      }
    return v;
  };
  auto d = [&](const Vector& z) {
    const Rectangular D = jacobian(x_of(z));
    Rectangular E(D.rows + (prior ? n : 0), n);
    for (std::size_t i = 0; i < D.rows; i++) for (std::size_t j = 0; j < n; j++) E(i, j) = D(i, j) * scale[j];
    if (prior) for (std::size_t j = 0; j < n; j++) for (std::size_t i = j; i < n; i++) E(D.rows + j, i) = -W(i, j) * scale[i];
    return E;
  };
  const auto f = calx::solvers::levenberg_marquardt(r, d, Vector(n, 0.0));
  BatchFit b;
  b.state = x_of(f.x);
  b.converged = f.converged;
  b.iterations = f.iterations;
  const auto v = r(f.x);
  for (double q : v) b.chi2 += q * q;
  b.degrees = v.size() - n;
  b.covariance = calx::linalg::inverse(calx::linalg::gram(d(f.x)));
  for (std::size_t i = 0; i < n; i++) for (std::size_t j = 0; j < n; j++) b.covariance(i, j) *= scale[i] * scale[j];
  return b;
}
template <class R>
inline BatchFit batch(R&& residuals, const Vector& start, const Vector& scale, const Normal* prior = nullptr) {
  return batch(residuals, [&](const Vector& x) { return calx::solvers::jacobian_by_differences(residuals, x, 6e-6, scale); }, start, scale, prior);
}

}  // namespace tyche::assimilation
