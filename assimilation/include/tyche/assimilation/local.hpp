// Local analyses and conditional prediction diagnostics. See ensemble.md.
#pragma once
#include <tyche/assimilation/ensemble.hpp>
#include <utility>

namespace tyche::assimilation {

// Compact support extends to twice the supplied length. The outer piece
// is factored to avoid subtracting nearly equal terms at the cutoff.
inline double gaspari_cohn(double distance, double length) {
  using namespace ensemble_detail;
  require(std::isfinite(distance) && distance >= 0 && std::isfinite(length) && length > 0,
          "local analysis: nonnegative distance and positive scale required");
  const double r = distance / length;
  if (r >= 2) return 0;
  if (r <= 1) return 1 + r * r * (-5. / 3 + r * (.625 + r * (.5 - .25 * r)));
  const double t = (2 - r) * (2 - r);
  return t * t * (2 * r * r + 4 * r - 1) / (24 * r);
}

struct LocalAnalysis {
  Rectangular members;
  std::vector<Diagnostics> diagnostics; // per target group
};

// A row belongs to exactly one analysis. Put mutually constrained state
// variables (or an aligned time series) into the same group. The caller
// supplies a precision fraction for (group, block, report in block).
template <class Localization>
LocalAnalysis analyze_local(const Rectangular& state, std::span<const Reports> reports,
                            std::span<const std::vector<size_t>> partition, Localization weight, double inflation = 1) {
  using namespace ensemble_detail;
  const auto n = state.cols;
  require(state.rows && n >= 2 && layout(state.rows, n, state.a.size()), "local analysis: invalid state layout");
  std::vector<bool> seen(state.rows);
  for (const auto& group : partition) {
    require(!group.empty(), "local analysis: empty target group");
    for (size_t i : group) {
      require(i < state.rows && !seen[i], "local analysis: missing or repeated state row");
      seen[i] = true;
    }
  }
  require(std::all_of(seen.begin(), seen.end(), [](bool ok) { return ok; }), "local analysis: uncovered state");
  // Validate the active unlocalized errors once even for pairs which
  // the chosen neighborhoods never observe together.
  for (const auto& block : reports)
    (void)whiten(block, n, 1);
  std::vector<Reports> patch(reports.begin(), reports.end());
  LocalAnalysis out{Rectangular(state.rows, n), {}};
  for (size_t g = 0; g < partition.size(); ++g) {
    for (size_t b = 0; b < reports.size(); ++b) {
      const auto& base = reports[b].reliability;
      auto& local = patch[b].reliability;
      local.resize(reports[b].observed.size());
      for (size_t i = 0; i < local.size(); ++i) {
        const double original = base.empty() ? 1 : base[i];
        // Inactive channels can lack geometry as well as measurements.
        const double w = original > 0 ? weight(g, b, i) : 0.;
        require(w >= 0 && w <= 1, "local analysis: invalid localization weight");
        local[i] = original * w;
      }
    }
    const EnsembleTransform fit(n, patch, inflation);
    out.diagnostics.push_back(fit.diagnostics());
    const auto& rows = partition[g];
    Rectangular x(rows.size(), n);
    for (size_t i = 0; i < rows.size(); ++i)
      for (size_t j = 0; j < n; ++j)
        x(i, j) = state(rows[i], j);
    const auto z = fit.apply(x);
    for (size_t i = 0; i < rows.size(); ++i)
      for (size_t j = 0; j < n; ++j)
        out.members(rows[i], j) = z(i, j);
  }
  return out;
}

struct DeletedPrediction {
  size_t block, row;
  double predicted, variance; // includes conditional observation error
  double standardized;
  double log_density;
};

// Conditional Gaussian density of each active measurement given all
// other active measurements. Keep correlated noise in the joint law.
// No m-by-m matrix is required across independent observation blocks.
inline std::vector<DeletedPrediction> leave_one_out(size_t n, std::span<const Reports> blocks, double inflation = 1) {
  using namespace ensemble_detail;
  const EnsembleTransform fit(n, blocks, inflation);
  const auto& t = fit.anomaly_root();
  const double spread = std::sqrt(inflation), scale = spread / std::sqrt(double(n - 1));
  std::vector<DeletedPrediction> out;
  for (size_t b = 0; b < blocks.size(); ++b) {
    const auto& block = blocks[b];
    Matrix u; // lower triangular whitening operator
    const auto d = whiten(block, n, scale, &u);
    const auto m = u.n;
    size_t col = 0;
    for (size_t row = 0; row < block.observed.size(); ++row) {
      if (!block.reliability.empty() && block.reliability[row] == 0) continue;
      // P = U' (I - A G^-1 A') U is the predictive precision.
      long double total = 0, removed = 0, score = 0;
      std::vector<long double> a(n);
      for (size_t i = col; i < m; ++i) {
        const long double w = u(i, col);
        total += w * w;
        score += w * d.residual[i];
        for (size_t j = 0; j < n; ++j)
          a[j] += w * d.design(i, j);
      }
      for (size_t i = 0; i < n; ++i) {
        long double z = 0;
        for (size_t j = 0; j < n; ++j)
          z += a[j] * t(j, i);
        removed += (z / spread) * (z / spread);
        score -= a[i] * fit.shift()[i] / scale;
      }
      const long double p = total - removed;
      if (!(p > 64 * n * std::numeric_limits<double>::epsilon() * total))
        throw std::runtime_error("ensemble: unresolved conditional precision");
      const double residual = checked(score / std::sqrt(p));
      const double variance = checked(1 / p);
      if (variance == 0) throw std::underflow_error("ensemble: scale conditional variance");
      out.push_back({b, row, checked(block.observed[row] - score / p), variance, residual,
                     checked(-.5L * (std::log(2 * std::numbers::pi) + std::log(variance) +
                                     static_cast<long double>(residual) * residual))});
      ++col;
    }
  }
  return out;
}
} // namespace tyche::assimilation
