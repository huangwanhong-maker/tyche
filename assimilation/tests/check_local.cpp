#include <tyche/assimilation/local.hpp>
#include <calx/verification/check.hpp>

namespace {
using namespace tyche::assimilation;
using calx::verification::Suite;
template <class F> void reject(Suite& s, const char* name, F f) {
  try {
    f();
    s.require(name, false);
  } catch (const std::invalid_argument&) {
    s.require(name, true);
  }
}
void shape(Suite& s) {
  s.check("origin", gaspari_cohn(0, 2) - 1, 0);
  s.check("junction", gaspari_cohn(2, 2) - 5. / 24, 2e-16);
  s.check("scaled length", gaspari_cohn(3, 2) - gaspari_cohn(750, 500), 0);
  s.check("endpoint", gaspari_cohn(4, 2), 0);
  s.check("outside", gaspari_cohn(500, 2), 0);
  s.require("inside boundary", gaspari_cohn(std::nextafter(2., 0.), 1) > 0);
  double last = 1;
  bool decreasing = true;
  for (int i = 1; i <= 2000; ++i) {
    double t = gaspari_cohn(i, 1000);
    decreasing &= t < last && t >= 0;
    last = t;
  }
  s.require("compact nonnegative taper", decreasing);
  reject(s, "negative distance", [] { gaspari_cohn(-1, 1); });
  reject(s, "zero length", [] { gaspari_cohn(1, 0); });
  reject(s, "nonfinite length", [] { gaspari_cohn(0, INFINITY); });
}
void patch(Suite& s) {
  const auto x = Rectangular::from_rows({{-1, 0, 1}, {-1, 0, 1}, {1, 0, -1}, {-1, 0, 1}});
  const Reports block{Rectangular::from_rows({{-1, 0, 1}, {NAN, 0, 1}}), {3, NAN}, Matrix::identity(2), {.5, 0}};
  using Groups = std::vector<std::vector<size_t>>;
  const auto run = [&](const Groups& groups) {
    return analyze_local(x, {&block, 1}, groups, [](size_t g, size_t, size_t i) {
      if (i == 1) throw std::logic_error("queried missing sensor");
      return gaspari_cohn(g, 1);
    });
  };
  const auto out = run({{2, 0}, {1}, {3}});
  auto mid = [&](size_t row) { return out.members(row, 1); };
  s.check("partial reliability", mid(0) - 1, 1e-13);
  s.check("partially localized", mid(1) - 15. / 53, 1e-13);
  s.check("no contact", mid(3), 0);
  s.require("per patch count", out.diagnostics.size() == 3 && out.diagnostics.back().used == 0);
  for (size_t j = 0; j < 3; ++j)
    s.check("coupled rows use one transform", out.members(0, j) + out.members(2, j), 1e-15);
  reject(s, "uncovered", [&] { run({{0, 1}, {3}}); });
  reject(s, "multiple ownership", [&] { run({{0, 1}, {1, 2, 3}}); });
  reject(s, "empty group", [&] { run({{0, 1, 2, 3}, {}}); });
  reject(s, "invalid index", [&] { run({{0, 1}, {2, 3, 4}}); });
  reject(s, "invalid localization", [&] {
    Groups g{{0, 1, 2, 3}};
    analyze_local(x, {&block, 1}, g, [](size_t, size_t, size_t) { return 1.1; });
  });
}

void deleted(Suite& s) {
  // All three active sensors in two blocks. Compare against a conditional
  // law built without each sensor and against refitted joint likelihoods.
  Reports a{Rectangular::from_rows({{1, -1, 3, 1}, {NAN, NAN, NAN, NAN}, {1, 0, 0, 3}}),
            {5, NAN, 2},
            Matrix::identity(3),
            {.5, 0, 1}};
  a.covariance(0, 2) = a.covariance(2, 0) = -.75;
  Reports b{Rectangular::from_rows({{2, 0, 1, 1}}), {-.5}, Matrix::identity(1), {}};
  std::vector<Reports> data{a, b};
  for (double inflate : {.45, 1., 1.2, 3.5}) {
    const auto loo = leave_one_out(4, data, inflate);
    s.require("preserve locations across masks",
              loo.size() == 3 && loo[0].row == 0 && loo[1].row == 2 && loo[2].block == 1 && loo[2].row == 0);
    const double full = EnsembleTransform(4, data, inflate).diagnostics().log_likelihood;
    const Vector y{4, 1, -1.5};
    const auto x = Rectangular::from_rows({{0, -2, 2, 0}, {0, -1, -1, 2}, {1, -1, 0, 0}});
    Matrix joint = Matrix::identity(3);
    joint(0, 0) = 2;
    joint(0, 1) = joint(1, 0) = -.75;
    for (size_t i = 0; i < 3; ++i)
      for (size_t j = 0; j < 3; ++j)
        for (size_t k = 0; k < 4; ++k)
          joint(i, j) += inflate * x(i, k) * x(j, k) / 3;
    for (size_t i = 0; i < 3; ++i) {
      const auto& z = loo.at(i);
      auto reduced = data;
      auto& w = reduced[z.block].reliability;
      if (w.empty()) w.resize(1, 1);
      w[z.row] = 0;
      const auto rest = EnsembleTransform(4, reduced, inflate);
      s.check("log-density ratio", z.log_density - full + rest.diagnostics().log_likelihood, 2e-12);
      const size_t j = (i + 1) % 3, k = (i + 2) % 3;
      const auto det = joint(j, j) * joint(k, k) - joint(j, k) * joint(j, k);
      const double l = (joint(i, j) * joint(k, k) - joint(i, k) * joint(k, j)) / det;
      const double r = (joint(i, k) * joint(j, j) - joint(i, j) * joint(j, k)) / det;
      const double mean = l * y[j] + r * y[k];
      const double variance = joint(i, i) - l * joint(i, j) - r * joint(i, k);
      s.check("conditional reading", z.predicted - 1 - mean, 1e-12);
      s.check("conditional variance", z.variance - variance, 1e-12);
      s.check("standardized discrepancy", z.standardized - (y[i] - mean) / std::sqrt(variance), 1e-12);
      // Independence from the held-out observation itself.
      auto perturbed = data;
      perturbed[z.block].observed[z.row] += 10;
      const auto alternate = leave_one_out(4, perturbed, inflate);
      s.check("no leakage", alternate.at(i).predicted - z.predicted, 2e-12);
    }
  }
  a.reliability = {0, 0, 0};
  s.require("skip completely missing block", leave_one_out(4, {&a, 1}).empty());
  const auto only = leave_one_out(4, {&b, 1}).front();
  s.check("one active reading sees prior", only.predicted - 1, 1e-13);
  s.check("measurement and state variance", only.variance - 5. / 3, 1e-13);
}
} // namespace
int main() {
  Suite s;
  shape(s);
  patch(s);
  deleted(s);
  return s.done();
}
