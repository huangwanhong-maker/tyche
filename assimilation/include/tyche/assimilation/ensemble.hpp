// Symmetric ensemble transform in member space. See ensemble.md for
// the error model, inflation convention and the role of the trajectory.
#pragma once

#include <calx/linalg/cholesky.hpp>
#include <calx/linalg/eigen.hpp>
#include <calx/linalg/rectangular.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace tyche::assimilation {
using calx::linalg::Matrix;
using calx::linalg::Rectangular;
using Vector = std::vector<double>;

// Rows are observations. Column k always refers to the same trajectory.
// Errors may be correlated within a block. Separate blocks are independent.
struct Reports {
  Rectangular predictions;
  Vector observed;
  Matrix covariance;
  Vector reliability; // optional [0,1] precision fractions, zero excludes
};

namespace ensemble_detail {
inline void require(bool b, const char* msg) {
  if (!b) throw std::invalid_argument(msg);
}

inline double checked(long double x) {
  if (!(std::abs(x) <= std::numeric_limits<double>::max()))
    throw std::overflow_error("ensemble: nonfinite intermediate, rescale input");
  return static_cast<double>(x);
}

inline bool layout(size_t rows, size_t cols, size_t size) {
  return cols == 0 ? size == 0 : size % cols == 0 && size / cols == rows;
}

struct Center {
  long double anchor, offset;
  long double deviation(double x) const { return (x - anchor) - offset; }
};

inline Center center(const Rectangular& x, size_t row) {
  const long double anchor = x(row, 0);
  long double sum = 0;
  for (size_t j = 0; j < x.cols; ++j) {
    require(std::isfinite(x(row, j)), "ensemble: nonfinite member");
    sum += x(row, j) - anchor;
  }
  return {anchor, sum / x.cols};
}

struct Whitened {
  Rectangular design;
  Vector residual;
  double logdet = 0;
};

// For w>0, R_eff = R + diag(R_ii (1/w_i-1)). Factor the congruent
// matrix sqrt(W) R_eff sqrt(W) without dividing by small weights.
inline Whitened whiten(const Reports& block, size_t n, double scale, Matrix* map = nullptr) {
  const auto& [y, obs, r, weight] = block;
  const size_t b = obs.size();
  require(y.rows == b && y.cols == n && layout(b, n, y.a.size()) && r.n == b && layout(b, b, r.a.size()) &&
              (weight.empty() || weight.size() == b),
          "ensemble: inconsistent report shapes");
  std::vector<size_t> active;
  Vector root;
  for (size_t i = 0; i < b; ++i) {
    const double w = weight.empty() ? 1 : weight[i];
    require(w >= 0 && w <= 1, "ensemble: reliability outside [0,1]");
    if (w > 0) {
      active.push_back(i);
      root.push_back(std::sqrt(w));
    }
  }
  const size_t m = active.size();
  Whitened out{Rectangular(m, n), Vector(m)};
  if (map) *map = Matrix(m);
  if (!m) return out;
  Matrix error(m);
  for (size_t a = 0; a < m; ++a) {
    const size_t i = active[a];
    require(std::isfinite(obs[i]), "ensemble: nonfinite observation");
    const auto mu = center(y, i);
    out.residual[a] = checked(root[a] * mu.deviation(obs[i]));
    for (size_t k = 0; k < n; ++k)
      out.design(a, k) = checked(mu.deviation(y(i, k)) * root[a] * scale);
    require(r(i, i) > 0 && std::isfinite(r(i, i)), "ensemble: invalid error variance");
    error(a, a) = r(i, i);
    for (size_t d = 0; d < a; ++d) {
      const size_t j = active[d];
      require(std::isfinite(r(i, j)) && std::isfinite(r(j, i)) &&
                  std::abs(r(i, j) - r(j, i)) <=
                      32 * std::numeric_limits<double>::epsilon() * std::max(std::abs(r(i, j)), std::abs(r(j, i))),
              "ensemble: asymmetric observation covariance");
      error(a, d) = error(d, a) = std::midpoint(r(i, j), r(j, i));
    }
  }
  auto factor = calx::linalg::cholesky(error);
  require(factor.positive_definite, "ensemble: observation errors must be positive definite");
  if (!weight.empty()) {
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < i; ++j)
        error(i, j) *= root[i] * root[j];
    factor = calx::linalg::cholesky(error);
    if (!factor.positive_definite) throw std::runtime_error("ensemble: failed to factor localized covariance");
  }
  for (size_t i = 0; i < m; ++i) {
    const double pivot = factor.l(i, i);
    out.logdet += 2 * (std::log(pivot) - std::log(root[i]));
    auto solve = [&](auto value) {
      long double v = value(i);
      for (size_t j = 0; j < i; ++j)
        v -= static_cast<long double>(factor.l(i, j)) * value(j);
      return checked(v / pivot);
    };
    if (map) {
      (*map)(i, i) = root[i];
      for (size_t k = 0; k <= i; ++k)
        (*map)(i, k) = solve([&](size_t j) { return (*map)(j, k); });
    }
    out.residual[i] = solve([&](size_t j) { return out.residual[j]; });
    for (size_t k = 0; k < n; ++k)
      out.design(i, k) = solve([&](size_t j) { return out.design(j, k); });
  }
  return out;
}
} // namespace ensemble_detail

struct Diagnostics {
  size_t used = 0;
  double distance2 = 0;      // squared Mahalanobis innovation
  double log_likelihood = 0; // for the effective error model
  double degrees = 0;        // trace of the fitted observation influence matrix
  double information = 0;    // reduction in Gaussian entropy in nats
  double condition = 1;      // ratio of largest to smallest ensemble precision
};

// Fit once, then apply to any number of aligned states, including
// unobserved variables and earlier or later time slices.
class EnsembleTransform {
  Matrix root_;
  Vector shift_;
  Diagnostics report_;

public:
  EnsembleTransform(size_t n, std::span<const Reports> blocks, double covariance_inflation = 1) {
    using namespace ensemble_detail;
    require(n >= 2 && n <= std::vector<double>().max_size() / n, "ensemble: invalid member count");
    require(std::isfinite(covariance_inflation) && covariance_inflation > 0, "ensemble: invalid covariance inflation");
    const double spread = std::sqrt(covariance_inflation), scale = spread / std::sqrt(double(n - 1));
    std::vector<Whitened> data;
    Matrix precision = Matrix::identity(n);
    Vector b(n);
    double logdet = 0;
    for (const auto& block : blocks) {
      const auto& d = data.emplace_back(whiten(block, n, scale));
      report_.used += d.residual.size();
      logdet += d.logdet;
      for (size_t i = 0; i < d.residual.size(); ++i) {
        for (size_t k = 0; k < n; ++k) {
          const long double y = d.design(i, k);
          b[k] = checked(b[k] + y * d.residual[i]);
          for (size_t j = 0; j <= k; ++j)
            precision(k, j) = checked(precision(k, j) + y * d.design(i, j));
        }
      }
    }
    // Preserve the constant member direction exactly in the algebra. A
    // roundoff-sized gap to the unit noise floor is harmless, but fail if
    // the unit ridge itself cannot be resolved.
    auto spectrum = calx::linalg::symmetric_eigen(precision);
    const auto& v = spectrum.vectors;
    const double tol = 64 * n * std::numeric_limits<double>::epsilon() * spectrum.values.back();
    if (!(tol < .01 && std::abs(spectrum.values.front() - 1) <= tol))
      throw std::runtime_error("ensemble: unresolved unit eigenvalue in ensemble precision");
    report_.condition = spectrum.values.back() / spectrum.values.front();
    root_ = Matrix(n);
    shift_ = Vector(n);
    Vector beta(n);
    for (size_t j = 0; j < n; ++j) {
      const double lambda = std::max(1., spectrum.values[j]);
      const double gain = 1. / std::sqrt(lambda);
      report_.information += .5 * std::log(lambda);
      report_.degrees += 1 - 1 / lambda;
      long double coordinate = 0;
      for (size_t i = 0; i < n; ++i)
        coordinate += static_cast<long double>(v(i, j)) * b[i];
      for (size_t i = 0; i < n; ++i) {
        beta[i] = checked(beta[i] + v(i, j) * (coordinate / lambda));
        for (size_t k = 0; k <= i; ++k)
          root_(i, k) += v(i, j) * gain * v(k, j);
      }
    }
    long double norm = 0;
    for (size_t i = 0; i < n; ++i) {
      norm += static_cast<long double>(beta[i]) * beta[i];
      shift_[i] = checked(static_cast<long double>(scale) * beta[i]);
      for (size_t k = 0; k <= i; ++k)
        root_(k, i) = root_(i, k) = checked(spread * root_(i, k));
    }
    // Residual plus ridge penalty avoids cancellation in d'(I+AA')^-1 d.
    for (const auto& d : data)
      for (size_t i = 0; i < d.residual.size(); ++i) {
        long double error = d.residual[i];
        for (size_t j = 0; j < n; ++j)
          error -= static_cast<long double>(d.design(i, j)) * beta[j];
        norm += error * error;
      }
    report_.distance2 = checked(norm);
    report_.log_likelihood =
        checked(-.5L * (norm + logdet + 2 * report_.information + report_.used * std::log(2 * std::numbers::pi)));
  }

  const Diagnostics& diagnostics() const { return report_; }
  const Vector& shift() const { return shift_; }
  const Matrix& anomaly_root() const { return root_; }

  Rectangular apply(const Rectangular& x) const {
    using namespace ensemble_detail;
    const size_t n = shift_.size();
    require(x.cols == n && layout(x.rows, n, x.a.size()), "ensemble: state member layout");
    Rectangular out(x.rows, n);
    std::vector<long double> z(n);
    for (size_t i = 0; i < x.rows; ++i) {
      const auto prior = center(x, i);
      long double mean = prior.offset;
      for (size_t k = 0; k < n; ++k)
        mean += prior.deviation(x(i, k)) * shift_[k];
      long double offset = 0;
      for (size_t j = 0; j < n; ++j) {
        z[j] = 0;
        for (size_t k = 0; k < n; ++k)
          z[j] += prior.deviation(x(i, k)) * root_(k, j);
        offset += z[j];
      }
      for (size_t j = 0; j < n; ++j)
        out(i, j) = checked(prior.anchor + (mean + (z[j] - offset / n)));
    }
    return out;
  }
};
} // namespace tyche::assimilation
