#include <tyche/assimilation/ensemble.hpp>
#include <tyche/assimilation/filters.hpp>
#include <calx/verification/check.hpp>
#include <random>

namespace {
using namespace tyche::assimilation;
using calx::linalg::solve;
using calx::verification::Suite;

double average(const Rectangular& x, size_t r) {
  double v = 0;
  for (size_t i = 0; i < x.cols; ++i)
    v += x(r, i);
  return v / x.cols;
}
double cov(const Rectangular& x, size_t r, const Rectangular& y, size_t j) {
  double a = average(x, r), b = average(y, j), v = 0;
  for (size_t i = 0; i < x.cols; ++i)
    v += (x(r, i) - a) * (y(j, i) - b);
  return v / (x.cols - 1);
}
double err(const Rectangular& x, const Rectangular& y) {
  double e = 0;
  for (size_t i = 0; i < x.a.size(); ++i)
    e = std::max(e, std::abs(x.a[i] - y.a.at(i)));
  return e;
}
template <class F> void invalid(Suite& s, const char* msg, F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  s.require(msg, caught);
}

// Compare against conditioning the joint sample Gaussian directly in
// observation coordinates by pivoted elimination and an LU determinant.
void compare(Suite& s, size_t n, size_t b, double inflation) {
  const size_t q = 5;
  std::mt19937 gen(n * 891 + b);
  std::normal_distribution<double> draw;
  auto random = [&](auto& a) {
    for (auto& z : a)
      z = draw(gen);
  };
  Rectangular x(q, n), y(b, n);
  random(x.a);
  random(y.a);
  Matrix r(b);
  Vector w(b), obs(b);
  random(obs);
  for (size_t i = 0; i < b; ++i) {
    for (size_t j = 0; j < b; ++j)
      r(i, j) = .2 * std::pow(-.6, std::abs(int(j) - int(i)));
    w[i] = 1. / (i + 1);
    for (size_t k = 0; k < n; ++k)
      y(i, k) += x(i % q, k) * x((i + 2) % q, k);
  }
  // Singular state covariance and a linear conservation constraint.
  for (size_t k = 0; k < n; ++k)
    x(4, k) = 1 + 2 * x(2, k) - x(0, k);
  const Reports report{y, obs, r, w};
  EnsembleTransform fit(n, {&report, 1}, inflation);
  const auto z = fit.apply(x);
  Matrix error = r;
  for (size_t i = 0; i < b; ++i)
    error(i, i) /= w[i];
  Matrix S = error;
  Vector d(b);
  std::vector<Vector> cross(q, Vector(b));
  for (size_t i = 0; i < b; ++i) {
    d[i] = obs[i] - average(y, i);
    for (size_t j = 0; j < b; ++j)
      S(i, j) += inflation * cov(y, i, y, j);
    for (size_t k = 0; k < q; ++k)
      cross[k][i] = inflation * cov(x, k, y, i);
  }
  auto solution = solve(S, d);
  auto dot = [](const Vector& a, const Vector& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.); };
  const double chi = dot(d, solution), ld = std::log(determinant(S));
  const auto& stats = fit.diagnostics();
  s.require("all rows", stats.used == b);
  s.check("innovation norm", stats.distance2 - chi, 1e-9);
  s.check("marginal likelihood", stats.log_likelihood + .5 * (chi + ld + b * std::log(2 * std::numbers::pi)), 1e-9);
  s.check("information", stats.information - .5 * (ld - std::log(determinant(error))), 1e-10);
  auto residual = solve(S, error);
  double influence = b;
  for (size_t i = 0; i < b; ++i)
    influence -= residual(i, i);
  s.check("trace influence", stats.degrees - influence, 1e-10);
  const auto& t = fit.anomaly_root();
  double meanErr = 0, covErr = 0, linear = 0, sym = 0, constant = 0;
  for (size_t i = 0; i < q; ++i) {
    meanErr = std::max(meanErr, std::abs(average(z, i) - average(x, i) - dot(cross[i], solution)));
    for (size_t j = 0; j < q; ++j) {
      const double post = inflation * cov(x, i, x, j) - dot(cross[i], solve(S, cross[j]));
      covErr = std::max(covErr, std::abs(cov(z, i, z, j) - post));
    }
  }
  for (size_t i = 0; i < n; ++i) {
    linear = std::max(linear, std::abs(z(4, i) - 1 - 2 * z(2, i) + z(0, i)));
    double ones = 0;
    for (size_t j = 0; j < n; ++j) {
      sym = std::max(sym, std::abs(t(i, j) - t(j, i)));
      ones += t(i, j);
    }
    constant = std::max(constant, std::abs(ones - std::sqrt(inflation)));
  }
  s.check("joint conditional means", meanErr, 1e-10);
  s.check("joint conditional covariance", covErr, 1e-10);
  s.check("linear member identity", linear, 1e-12);
  s.check("symmetric root", sym, 0);
  s.check("constant direction", constant, 1e-10);
  s.require("positive root", cholesky(t).positive_definite);
  // Permuting members must permute aligned hindcasts in the same way.
  auto reverse = [](Rectangular a) {
    for (size_t i = 0; i < a.rows; ++i)
      for (size_t k = 0; k < a.cols / 2; ++k)
        std::swap(a(i, k), a(i, a.cols - 1 - k));
    return a;
  };
  const Reports rev{reverse(y), obs, r, w};
  const auto trial = EnsembleTransform(n, {&rev, 1}, inflation).apply(reverse(x));
  s.check("exchangeable member labels", err(reverse(z), trial), 1e-10);
}

void examples(Suite& s) {
  const Rectangular x = Rectangular::from_rows({{-1, 0, 1}, {4, 5, 6}});
  Reports a{Rectangular::from_rows({{-1, 0, 1}}), {2}, Matrix::identity(1), {}};
  Reports b = a;
  b.observed[0] = -1;
  std::vector<Reports> both{a, b};
  auto fit = EnsembleTransform(3, both);
  auto z = fit.apply(x);
  s.check("two readings posterior", average(z, 0) - 1. / 3, 1e-14);
  s.check("smoother updates unobserved earlier time", average(z, 1) - 5 - 1. / 3, 1e-14);
  s.check("sample variance", cov(z, 0, z, 0) - 1. / 3, 1e-14);
  s.check("standardized innovation", fit.diagnostics().distance2 - 14. / 3, 1e-13);
  s.check("entropy reduction", fit.diagnostics().information - .5 * std::log(3.), 1e-14);
  std::reverse(both.begin(), both.end());
  s.check("block order", err(EnsembleTransform(3, both).apply(x), z), 1e-14);
  const auto first = EnsembleTransform(3, {&a, 1});
  b.predictions = first.apply(b.predictions);
  auto seq = EnsembleTransform(3, {&b, 1});
  s.check("serial independent observations", err(seq.apply(first.apply(x)), z), 1e-14);
  s.check("prequential score",
          first.diagnostics().log_likelihood + seq.diagnostics().log_likelihood - fit.diagnostics().log_likelihood, 1e-14);
  auto empty = EnsembleTransform(3, {});
  s.check("no observations", err(empty.apply(x), x), 0);
  s.check("empty likelihood", empty.diagnostics().log_likelihood, 0);
  auto wide = EnsembleTransform(3, {}, 4).apply(x);
  s.check("inflate variance", cov(wide, 1, wide, 1) - 4, 1e-14);
  s.check("inflation preserves center", average(wide, 1) - 5, 1e-14);
  Reports block{x, {2, 9}, Matrix::identity(2), {1, 0}};
  block.covariance(0, 1) = block.covariance(1, 0) = .9;
  auto localized = [&] { return EnsembleTransform(3, {&block, 1}); };
  s.check("marginalize missing correlated observation", err(localized().apply(x), first.apply(x)), 1e-14);
  block.reliability.back() = 1e-15;
  s.check("vanishing reliability", err(localized().apply(x), first.apply(x)), 2e-13);
  block.reliability.back() = 0;
  block.observed[1] = NAN;
  block.predictions(1, 2) = NAN;
  block.covariance(1, 1) = NAN;
  s.require("missing data on excluded channel", localized().diagnostics().used == 1);
  block.reliability[0] = 0;
  s.check("fully masked", err(localized().apply(x), x), 0);
  // Large absolute baselines with a small response, including a mean
  // that is not representable at the offset.
  auto offset = a;
  offset.predictions(0, 0) = 0;
  const auto small = EnsembleTransform(3, {&offset, 1}).apply(x);
  for (auto& v : offset.predictions.a)
    v += 1e14;
  offset.observed[0] += 1e14;
  const auto large = EnsembleTransform(3, {&offset, 1}).apply(x);
  s.check("nonintegral shifted mean", err(small, large), 1e-13);
  a.predictions = Rectangular::from_rows({{1e12 - 1, 1e12, 1e12 + 1}});
  a.observed = {1e12 + 2};
  s.check("translation invariant innovation", err(EnsembleTransform(3, {&a, 1}).apply(x), first.apply(x)), 1e-12);
}

void bad(Suite& s) {
  invalid(s, "one member", [] { EnsembleTransform(1, {}); });
  invalid(s, "zero inflation", [] { EnsembleTransform(2, {}, 0); });
  invalid(s, "nonfinite inflation", [] { EnsembleTransform(2, {}, INFINITY); });
  invalid(s, "inconsistent state", [] { (void)EnsembleTransform(2, {}).apply(Rectangular(3, 4)); });
  Reports sample{Rectangular(2, 3), {1, 2}, Matrix::identity(2), {1, 1}};
  auto malformed = [&](const char* what, auto mutate) {
    auto changed = sample;
    mutate(changed);
    invalid(s, what, [&] { EnsembleTransform(3, {&changed, 1}); });
  };
  malformed("nan member", [](auto& r) { r.predictions(0, 2) = NAN; });
  malformed("nan observation", [](auto& r) { r.observed[1] = NAN; });
  malformed("short observations", [](auto& r) { r.observed.pop_back(); });
  malformed("ragged error", [](auto& r) { r.covariance.a.pop_back(); });
  malformed("invalid member storage", [](auto& r) { r.predictions.a.pop_back(); });
  malformed("short weights", [](auto& r) { r.reliability.pop_back(); });
  malformed("nan weight", [](auto& r) { r.reliability[1] = NAN; });
  malformed("negative weight", [](auto& r) { r.reliability[0] = -.1; });
  malformed("weight greater than one", [](auto& r) { r.reliability[1] = 1.1; });
  malformed("asymmetric", [](auto& r) { r.covariance(0, 1) = .3; });
  malformed("zero variance", [](auto& r) { r.covariance(0, 0) = 0; });
  malformed("reject invalid unlocalized error even if weakened", [](auto& r) {
    r.reliability[0] = .01;
    r.covariance(0, 1) = r.covariance(1, 0) = 2;
  });
}
} // namespace
int main() {
  Suite s;
  examples(s);
  for (const size_t n : {2, 3, 8, 23})
    for (const size_t b : {1, 4, 13})
      compare(s, n, b, b == 4 ? .7 : 1.25);
  bad(s);
  return s.done();
}
