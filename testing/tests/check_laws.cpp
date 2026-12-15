// Checks of tyche/testing/laws.hpp and of time_series's cross-correlation and lag distance (decision 0038).
//
// - W₁: zero between a sample and itself, |c| between a sample and its shift by c, equal to scipy's
//   wasserstein_distance on two deterministic samples and on two with ties (a cross-check, scipy 1.15.3); between
//   large samples of N(0, 1) and N(0, σ²), close to |1 − σ| √(2/π), its exact value by the quantile coupling.
// - Kolmogorov–Smirnov: zero between a sample and itself; scipy's statistic on the same samples; Kolmogorov's limiting
//   law against scipy's kstwobign.sf at eight points; Stephens's corrected p-value within 0.001 of scipy's exact
//   two-sample p (kstwo at the rounded effective size); and the corrected test holding its level near 5% on 2,000
//   pairs of samples of one law.
// - Hellinger: zero on equal shares; the three forms related exactly (squared = root², euclidean = √2 root); disjoint
//   shares at the forms' maxima; euclidean equal to tyche::multivariate's Hellinger dissimilarity on the same counts.
// - CRPS: one member gives |x − y|; the fair form's mean over many small ensembles of N(0, 1) equals the closed form
//   for the CRPS of N(0, 1) at y, within its error, where the plain form is biased upward by about
//   E|X − X'|/(2M) (Ferro 2014).
// - Bootstrap of blocks: on an AR(1) series with φ = 0.7, the standard error of the mean from blocks of 100 is within
//   12% of the true long-run value σ/((1 − φ)√n), and blocks of 1 underestimate it by the factor √((1 − φ)/(1 + φ));
//   the same key gives the same bootstrap.
// - ccf and lag_distance: a series against itself is its acf; a series and its copy delayed by d correlate 1 at lag d;
//   the lag distance between long AR(1) series with φ = 0.5 and 0.8 is close to max_h |0.5^h − 0.8^h|.

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>
#include <tyche/multivariate/dissimilarity.hpp>
#include <tyche/testing/laws.hpp>
#include <tyche/time_series/autocorrelation.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace laws = tyche::testing;
using calx::random::Stream;

namespace {

std::vector<double> sample_a() {
  std::vector<double> a;
  for (int i = 0; i < 200; i++) a.push_back(3 * std::sin(1.7 * i) + (i % 7));
  return a;
}
std::vector<double> sample_b() {
  std::vector<double> b;
  for (int j = 0; j < 150; j++) b.push_back(2.5 * std::cos(0.9 * j) + 0.4 * (j % 11) + 0.3);
  return b;
}
std::vector<double> ar1(double phi, std::size_t n, Stream& s) {
  std::vector<double> x(n);
  double v = s.normal() / std::sqrt(1 - phi * phi);
  for (std::size_t t = 0; t < n; t++) {
    x[t] = v;
    v = phi * v + s.normal();
  }
  return x;
}

}  // namespace

int main() {
  calx::verification::Suite s;
  const auto a = sample_a(), b = sample_b();

  // ---- Wasserstein-1 ----
  s.check("W1 between a sample and itself is 0", laws::wasserstein1(a, a), 0);
  {
    auto shifted = a;
    for (double& v : shifted) v += 2.75;
    s.check("W1 between a sample and its shift by 2.75 is 2.75", laws::wasserstein1(a, shifted) - 2.75, 1e-13);
  }
  s.check("W1 equals scipy's wasserstein_distance on two deterministic samples (a cross-check)", laws::wasserstein1(a, b) - 0.82621374844934503, 1e-14);
  {
    std::vector<double> c, d;
    for (int i = 0; i < 200; i++) c.push_back((i * 7) % 13);
    for (int j = 0; j < 150; j++) d.push_back((j * 5) % 11);
    s.check("and on two samples with ties", laws::wasserstein1(c, d) - 0.91333333333333311, 1e-14);
    s.check("KS on the samples with ties is scipy's", laws::kolmogorov_smirnov(c, d).statistic - 0.15, 1e-14);
  }
  {
    Stream st(20261213, 1, 0, 0);
    std::vector<double> x(200000), y(200000);
    for (double& v : x) v = st.normal();
    for (double& v : y) v = 1.6 * st.normal();
    const double exact = 0.6 * std::sqrt(2 / std::numbers::pi);
    s.check("W1 between large samples of N(0,1) and N(0,1.6^2) is near |1 - 1.6| sqrt(2/pi), relative", (laws::wasserstein1(x, y) - exact) / exact, 0.01);
  }

  // ---- Kolmogorov–Smirnov ----
  s.check("KS between a sample and itself is 0", laws::kolmogorov_smirnov(a, a).statistic, 0);
  const auto ks = laws::kolmogorov_smirnov(a, b);
  s.check("KS equals scipy's ks_2samp statistic", ks.statistic - 0.14666666666666661, 1e-14);
  s.check("its limiting p-value is scipy's kstwobign.sf at sqrt(n_e) D", ks.p_limit - 0.050062274858340861, 1e-12);
  s.check("Stephens's corrected p-value is within 0.001 of scipy's exact two-sample p", ks.p_value - 0.04445415175826279, 1e-3);
  {
    const double lambda[] = {0.1, 0.3, 0.5, 0.8, 1.0, 1.36, 2.0, 3.0};
    const double q[] = {1, 0.99999069419866549, 0.96394524366487511, 0.54414241157419807, 0.26999967167735456, 0.049485876755377876,
                        0.00067092525577969533, 3.0459959489425258e-08};
    double worst = 0;
    for (int k = 0; k < 8; k++) worst = std::max(worst, std::fabs(laws::kolmogorov_upper(lambda[k]) - q[k]) / std::max(q[k], 1e-300));
    s.check("Kolmogorov's limiting law equals scipy's kstwobign.sf at eight points, relative", worst, 1e-10);
  }
  {
    Stream st(20261213, 2, 0, 0);
    int rejected = 0;
    const int pairs = 2000;
    for (int r = 0; r < pairs; r++) {
      std::vector<double> x(40), y(60);
      for (double& v : x) v = st.normal();
      for (double& v : y) v = st.normal();
      if (laws::kolmogorov_smirnov(x, y).p_value < 0.05) rejected++;
    }
    const double rate = static_cast<double>(rejected) / pairs;
    s.require("the corrected test rejects about 5% of 2,000 pairs of samples of one law (between 3% and 7%)", rate > 0.03 && rate < 0.07, std::to_string(rate));
  }

  // ---- Hellinger ----
  {
    const auto bins = laws::binned(a, b, 12);
    const double sq = laws::hellinger(bins, laws::HellingerForm::squared), root = laws::hellinger(bins, laws::HellingerForm::root),
                 eu = laws::hellinger(bins, laws::HellingerForm::euclidean);
    s.check("the squared form is the root form squared", sq - root * root, 1e-16);
    s.check("the euclidean form is sqrt 2 times the root form", eu - std::numbers::sqrt2 * root, 1e-15);
    s.require("every value of both samples falls in the pooled bins", bins.outside_p == 0 && bins.outside_q == 0);
    const double d17 = tyche::multivariate::dissimilarity(bins.p, bins.q, tyche::multivariate::Dissimilarity::hellinger);
    s.check("the euclidean form is tyche::multivariate's Hellinger dissimilarity on the same counts", eu - d17, 1e-15);
    s.check("equal shares are at distance 0 in every form", laws::hellinger(bins.p, bins.p, laws::HellingerForm::root), 0);
    const std::vector<double> p = {3, 0, 1, 0}, q = {0, 5, 0, 2};
    s.check("disjoint shares are at distance 1 in the root form", laws::hellinger(p, q, laws::HellingerForm::root) - 1, 1e-15);
    s.check("and sqrt 2 in the euclidean form", laws::hellinger(p, q, laws::HellingerForm::euclidean) - std::numbers::sqrt2, 1e-15);
    const auto declared = laws::binned(a, b, std::vector<double>{-1, 0, 2, 4, 6});
    s.require("values outside declared edges are counted in no bin and reported", declared.outside_p > 0 && declared.outside_q > 0,
              std::to_string(declared.outside_p) + ", " + std::to_string(declared.outside_q));
  }

  // ---- CRPS ----
  {
    const std::vector<double> one = {2.5};
    s.check("the CRPS of one member is |x - y|", laws::crps_ensemble(one, -1.0, false) - 3.5, 1e-15);
    // CRPS of N(0, 1) at y: y (2 Φ(y) − 1) + 2 φ(y) − 1/√π (Gneiting and Raftery 2007, eq. 5 at σ = 1).
    const double y = 0.7;
    const double Phi = 0.5 * std::erfc(-y / std::numbers::sqrt2), phi = std::exp(-0.5 * y * y) / std::sqrt(2 * std::numbers::pi);
    const double exact = y * (2 * Phi - 1) + 2 * phi - 1 / std::sqrt(std::numbers::pi);
    Stream st(20261213, 3, 0, 0);
    const int ensembles = 40000, M = 5;
    double fair = 0, plain = 0, fair2 = 0;
    for (int e = 0; e < ensembles; e++) {
      std::vector<double> x(M);
      for (double& v : x) v = st.normal();
      const double f = laws::crps_ensemble(x, y, true);
      fair += f, fair2 += f * f, plain += laws::crps_ensemble(x, y, false);
    }
    fair /= ensembles, plain /= ensembles;
    const double se = std::sqrt((fair2 / ensembles - fair * fair) / ensembles);
    s.check("the fair CRPS of five-member ensembles is unbiased for the CRPS of N(0,1), in standard errors", (fair - exact) / se, 4);
    // E|X − X'| = 2/√π for N(0, 1); the plain form is biased by (1/2)(1/M) of it.
    s.check("the plain form is biased upward by E|X - X'|/(2M), relative", (plain - exact - (2 / std::sqrt(std::numbers::pi)) / (2 * M)) / exact, 0.02);
  }

  // ---- bootstrap of blocks ----
  {
    Stream st(20261213, 4, 0, 0);
    const double phi = 0.7;
    const std::size_t n = 20000;
    const auto x = ar1(phi, n, st);
    const auto mean = [](std::span<const double> v) {
      double t = 0;
      for (double u : v) t += u;
      return t / static_cast<double>(v.size());
    };
    const double truth = 1 / ((1 - phi) * std::sqrt(static_cast<double>(n)));
    Stream k1(7, 5, 0, 0), k2(7, 5, 0, 0), k3(7, 6, 0, 0);
    const auto blocks = laws::block_bootstrap(x, 100, 400, k1, mean);
    const auto again = laws::block_bootstrap(x, 100, 400, k2, mean);
    const auto single = laws::block_bootstrap(x, 1, 400, k3, mean);
    s.check("blocks of 100 give the standard error of the mean of an AR(1) series, relative", (blocks.se - truth) / truth, 0.12);
    s.check("blocks of 1 underestimate it by sqrt((1 - phi)/(1 + phi)), relative",
            (single.se / truth - std::sqrt((1 - phi) / (1 + phi))) / std::sqrt((1 - phi) / (1 + phi)), 0.12);
    s.require("the same key gives the same bootstrap", blocks.values == again.values);
    const auto y = ar1(phi, n, st);
    Stream k4(7, 8, 0, 0);
    const auto two = laws::block_bootstrap(x, y, 100, 50, k4, [](std::span<const double> u, std::span<const double> v) { return laws::wasserstein1(u, v); });
    s.require("the bootstrap of two series gives 50 values of W1", two.values.size() == 50 && two.failed == 0);
  }

  // ---- ccf and lag distance ----
  {
    Stream st(20261213, 9, 0, 0);
    const auto x = ar1(0.6, 5000, st);
    const auto r = tyche::time_series::ccf(x, x, 8), acf = tyche::time_series::acf(x, 8);
    double worst = 0;
    for (std::size_t h = 0; h <= 8; h++) worst = std::max(worst, std::fabs(r[h] - acf[h]));
    s.check("a series' cross-correlation with itself is its autocorrelation", worst, 1e-14);
    // u_t = x_{t+3} and v_t = x_t: v is u delayed by 3, so corr(u_t, v_{t+h}) is 1 at h = 3.
    std::vector<double> u(x.begin() + 3, x.end()), v(x.begin(), x.end() - 3);
    const auto c = tyche::time_series::ccf(u, v, 5);
    s.check("a series correlates 1 with itself delayed by 3, at lag 3", c[3] - 1, 1e-3);
    const auto p = ar1(0.5, 400000, st), q = ar1(0.8, 400000, st);
    const auto d = tyche::time_series::lag_distance(tyche::time_series::acf(p, 10), tyche::time_series::acf(q, 10));
    double exact = 0;
    for (int h = 1; h <= 10; h++) exact = std::max(exact, std::pow(0.8, h) - std::pow(0.5, h));
    s.check("the lag distance of AR(1) series with phi 0.5 and 0.8 is max_h |0.5^h - 0.8^h|", d.largest - exact, 0.01);
    s.require("attained at lag 2 or 3", d.at == 2 || d.at == 3, std::to_string(d.at));
  }

  return s.done();
}
