// Checks of tyche/time_series/box_search.hpp and running.hpp.
//
// - box_at against astropy's BoxLeastSquares (method 'slow', objective 'snr'; make_box_fixtures.py) at the centres astropy
//   chose, 24 pairs of a period and a duration on 420 uneven times with unequal errors. The binned search against box_at of the
//   box it reports, against a dense scan of centres at that length, and against the largest S astropy found, which its own grid
//   of centres leaves up to 12% below the dense scan's.
// - S² equal to the fall in χ² from a constant to two levels, computed from the residuals; a box without noise measured exactly.
// - The law of S for a box fixed beforehand, on noise: mean 0, variance 1, and its rate above 1.645.
// - What the grids lose: 300 boxes at random periods, epochs and durations found on box_periods' grid with at least the fraction
//   of their S that the header's bounds allow; refine_box gives back the period and S.
// - Invariance under a change of the values' origin and scale and of the time's origin and scale; the same bits on one thread
//   and on four.
// - The reflection: on noise the largest S of the series and of its reflection have the same mean; a box in the series leaks
//   into the reflection and without() removes it. Permuted blocks keep the values with their weights, and on noise their largest
//   S has the law of fresh series'; the maximum's law fitted to Gumbel variates gives back their parameters.
// - box_phases against box_at at every centre, and its variance on white noise.
// - Correlated noise: F(D) on white noise and on an autoregression against its closed form; S with it.
// - Events: their number, centres and depths; χ²/(n − 1) of mean 1 under independent errors and 1 + τ²/σ_e² when each event has
//   an offset of its own; one accident holding the whole depth.
// - running_median against scipy's median_filter away from the ends, against brute force on uneven times with a gap and
//   observations left out, with and without windows that narrow toward the ends; a slope near an end; its shift by a deep feature against the quantile (1/2 − q)/(1 − q).
// - Refusals.

#include <tyche/time_series/box_search.hpp>
#include <tyche/time_series/running.hpp>

#include <tyche/probability/distributions.hpp>

#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <numbers>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ts = tyche::time_series;

namespace {

using Rows = std::map<std::string, std::vector<std::vector<double>>>;

Rows read_fixtures(const std::string& path) {
  Rows out;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream f(line);
    std::string key;
    f >> key;
    std::vector<double> v;
    for (double x; f >> x;) v.push_back(x);
    out[key].push_back(v);
  }
  return out;
}

std::vector<double> even(std::size_t n, double step) {
  std::vector<double> t(n);
  for (std::size_t i = 0; i < n; i++) t[i] = step * static_cast<double>(i);
  return t;
}
bool in_box(double t, double p, double e, double d) { return std::fabs(ts::BoxSeries::offset(t, p, e)) < 0.5 * d; }
bool refuses(const std::function<void()>& f) {
  try { f(); } catch (const std::invalid_argument&) { return true; }
  return false;
}

}  // namespace

int main() {
  calx::verification::Suite s;
  const auto ref = read_fixtures(TYCHE_FIXTURES "/box-reference.txt");
  if (!s.require("the reference values from astropy and scipy are there", ref.count("box/trial") && ref.at("box/trial").size() == 24)) return s.done();

  // ---- astropy ----
  const auto& t = ref.at("box/t")[0];
  const auto& y = ref.at("box/y")[0];
  std::vector<double> w;
  for (double e : ref.at("box/sigma")[0]) w.push_back(1 / (e * e));
  const ts::BoxSeries series(t, y, w);
  {
    double depth = 0, error = 0, snr = 0, low = 2, high = 0, exact = 0, length = 0;
    for (const auto& r : ref.at("box/trial")) {
      const auto b = ts::box_at(series, r[0], r[3], r[1]);
      snr = std::max(snr, std::fabs(b.snr / r[2] - 1));
      depth = std::max(depth, std::fabs(b.depth / r[4] - 1));
      error = std::max(error, std::fabs(b.error / r[5] - 1));
      ts::BoxOptions o;
      o.bins = 20;
      o.least = 1;
      const std::vector<ts::BoxTrial> one{{r[0], r[1], r[1]}};
      const auto f = ts::box_search(series, one, o);
      low = std::min(low, f[0].snr / r[2]);
      exact = std::max(exact, std::fabs(ts::box_at(series, r[0], f[0].epoch, f[0].duration).snr / f[0].snr - 1));
      double dense = 0;
      const int centres = static_cast<int>(400 * r[0] / r[1]);
      for (int k = 0; k < centres; k++) dense = std::max(dense, ts::box_at(series, r[0], r[0] * k / centres, f[0].duration).snr);
      high = std::max(high, f[0].snr / dense);
      length = std::max(length, f[0].duration / r[1]);
    }
    s.check("box_at: the depth against astropy's (relative, 24 boxes)", depth, 1e-10);
    s.check("box_at: the depth's error against astropy's (relative)", error, 1e-10);
    s.check("box_at: S against astropy's (relative)", snr, 1e-10);
    s.check("box_search: what it reports is box_at of the box it reports (relative)", exact, 1e-10);
    char text[160];
    std::snprintf(text, sizeof text, "at most %.4f of it, at lengths up to %.4f of those asked", high, length);
    s.require("box_search: never above a scan of 400 centres to a duration at the same length", high < 1 + 1e-9 && length <= 1.05 + 1e-9, text);
    std::snprintf(text, sizeof text, "at least %.4f of astropy's S", low);
    s.require("box_search: within a tenth of astropy's on boxes of 8 to 169 observations (cross-check)", low > 0.9, text);
  }

  // ---- least squares ----
  {
    const double P = 3.7, E = 1.234, D = 0.31;
    const auto b = ts::box_at(series, P, E, D);
    double flat = 0, box = 0;
    for (std::size_t i = 0; i < t.size(); i++) {
      const double m = in_box(t[i], P, E, D) ? b.level - b.depth : b.level;
      flat += w[i] * (y[i] - series.mean()) * (y[i] - series.mean());
      box += w[i] * (y[i] - m) * (y[i] - m);
    }
    s.check("S² is the fall in χ² from a constant to two levels (relative)", b.snr * b.snr / (flat - box) - 1, 1e-11);
    const auto u = even(5000, 0.02);
    std::vector<double> v;
    for (double x : u) v.push_back(in_box(x, 7.31, 2.5, 0.4) ? 0.97 : 1.0);
    const auto c = ts::box_at(ts::BoxSeries(u, v, 0.01), 7.31, 2.5, 0.4);
    s.check("a box without noise: its depth", c.depth - 0.03, 1e-13);
    s.check("a box without noise: its level", c.level - 1, 1e-13);
  }

  // ---- the law of S for one box ----
  {
    const std::size_t runs = 6000;
    double mean = 0, var = 0, above = 0;
    for (std::uint32_t r = 0; r < runs; r++) {
      calx::random::Stream z(71, r, 0, 0);
      std::vector<double> v;
      for (double q : w) v.push_back(5 + z.normal() / std::sqrt(q));
      const double S = ts::box_at(ts::BoxSeries(t, v, w), 3.7, 1.234, 0.31).snr;
      mean += S / runs;
      var += S * S / runs;
      above += S > 1.6448536 ? 1.0 / runs : 0;
    }
    s.check("S of a fixed box on noise: mean 0 (four standard errors, 6000 runs)", mean, 4 / std::sqrt(6000.0));
    s.check("S of a fixed box on noise: variance 1", var - mean * mean - 1, 4 * std::sqrt(2 / 6000.0));
    s.check("S of a fixed box on noise: above 1.645 at 5%", above - 0.05, 4 * std::sqrt(0.05 * 0.95 / 6000));
  }

  // ---- what the grids lose ----
  {
    const auto u = even(6000, 0.02);      // 120 long
    const double T = u.back();
    double worst = 1, mean = 0, drift = 0, kept = 2;
    const int boxes = 300;
    for (std::uint32_t k = 0; k < boxes; k++) {
      calx::random::Stream z(72, k, 0, 0);
      const double P = z.uniform(2.0, 12.0), D = z.uniform(0.25, 0.75), E = z.uniform(0, P);
      std::vector<double> v;
      for (double x : u) v.push_back(1 + 1e-9 * z.normal() - (in_box(x, P, E, D) ? 0.01 : 0));
      const ts::BoxSeries q(u, v, 0.01);
      const auto periods = ts::box_periods(0.97 * P, 1.03 * P, T, [](double) { return 0.25; });
      std::vector<ts::BoxTrial> trials;
      for (double p : periods) trials.push_back({p, 0.25, 0.75});
      const auto found = ts::box_search(q, trials);
      const auto& f = ts::strongest(found);
      const double truth = ts::box_at(q, P, E, D).snr;
      worst = std::min(worst, f.snr / truth);
      mean += f.snr / truth / boxes;
      const auto g = ts::refine_box(q, f);
      kept = std::min(kept, g.snr / truth);
      drift = std::max(drift, std::fabs(g.period - P) * (T / P) / D);
    }
    char text[128];
    std::snprintf(text, sizeof text, "least %.3f, mean %.3f", worst, mean);
    s.require("box_search: 300 boxes on box_periods' grid keep the part of their S the bounds allow (0.80)", worst > 0.80 && mean > 0.90, text);
    std::snprintf(text, sizeof text, "least %.4f of the true box's", kept);
    s.require("refine_box: gives back S", kept > 0.97, text);
    s.check("refine_box: the period, as the drift it leaves over the span", drift, 0.25, "durations");
  }

  // ---- invariance, threads ----
  {
    std::vector<ts::BoxTrial> trials;
    for (double p : ts::box_periods(1.0, 12.0, series.span(), [](double) { return 0.3; })) trials.push_back({p, 0.2, std::min(0.6, 0.45 * p)});
    const auto a = ts::box_search(series, trials);
    std::vector<double> t2, y2, w2;
    for (std::size_t i = 0; i < t.size(); i++) {
      t2.push_back(1024 + 2 * t[i]);
      y2.push_back(-7 + 8 * y[i]);
      w2.push_back(w[i] / 64);
    }
    auto trials2 = trials;
    for (auto& q : trials2) q = {2 * q.period, 2 * q.shortest, 2 * q.longest};
    const auto b = ts::box_search(ts::BoxSeries(t2, y2, w2), trials2);
    const auto c = ts::box_search(series, trials, {}, 4);
    double worst = 0;
    bool same = true;
    for (std::size_t i = 0; i < a.size(); i++) {
      worst = std::max({worst, std::fabs(a[i].snr - b[i].snr), std::fabs(8 * a[i].depth - b[i].depth)});
      same = same && a[i].snr == c[i].snr && a[i].epoch == c[i].epoch && a[i].duration == c[i].duration && a[i].depth == c[i].depth;
    }
    s.check("box_search: unchanged when values and times change origin and scale", worst, 1e-9);
    s.require("box_search: the same bits on one thread and on four", same, std::to_string(a.size()) + " periods");
    const auto best = ts::refine_box(series, ts::strongest(a));
    s.check("box_search: the box put in the reference series is found, 3.7", best.period - 3.7, 0.02);
  }

  // ---- the reflection ----
  {
    const auto u = even(1500, 0.05);
    std::vector<ts::BoxTrial> trials;
    for (double p : ts::box_periods(2.0, 10.0, u.back(), [](double) { return 0.4; })) trials.push_back({p, 0.3, 0.6});
    const int runs = 120;
    double d = 0, d2 = 0;
    for (std::uint32_t r = 0; r < runs; r++) {
      calx::random::Stream z(73, r, 0, 0);
      std::vector<double> v(u.size());
      for (auto& x : v) x = z.normal();
      const ts::BoxSeries q(u, v, 1.0);
      const double e = ts::strongest(ts::box_search(q, trials, {}, 4)).snr - ts::strongest(ts::box_search(q.reflected(), trials, {}, 4)).snr;
      d += e / runs;
      d2 += e * e / runs;
    }
    s.check("the reflection: on noise the largest S and the reflected series' have one mean (four standard errors)", d, 4 * std::sqrt((d2 - d * d) / runs), "");
    calx::random::Stream z(74, 0, 0, 0);
    std::vector<double> v;
    for (double x : u) v.push_back(z.normal() - (in_box(x, 4.2, 1.0, 0.4) ? 4 : 0));
    const ts::BoxSeries q(u, v, 1.0);
    const auto b = ts::refine_box(q, ts::strongest(ts::box_search(q, trials, {}, 4)));
    const auto rest = q.without(b, 1.0);
    const double leak = ts::strongest(ts::box_search(q.reflected(), trials, {}, 4)).snr, clean = ts::strongest(ts::box_search(rest.reflected(), trials, {}, 4)).snr, left = ts::strongest(ts::box_search(rest, trials, {}, 4)).snr;
    char text[160];
    std::snprintf(text, sizeof text, "S %.1f; reflected %.1f, and %.1f without the box; what is left %.1f", b.snr, leak, clean, left);
    s.require("a box leaks into the reflection, and without() removes it", b.snr > 25 && leak > 1.5 * clean && clean < 6 && left < 6, text);
  }

  // ---- permuted blocks and the law of the maximum ----
  {
    const auto u = even(1500, 0.05);
    std::vector<ts::BoxTrial> trials;
    for (double p : ts::box_periods(2.0, 10.0, u.back(), [](double) { return 0.4; })) trials.push_back({p, 0.3, 0.6});
    calx::random::Stream z(78, 0, 0, 0);
    std::vector<double> v, q;
    for (std::size_t i = 0; i < u.size(); i++) {
      q.push_back(1 + static_cast<double>(i % 7));
      v.push_back(static_cast<double>(i) + 0.5);
    }
    const ts::BoxSeries a(u, v, q);
    const auto b = a.permuted(64, z);
    std::vector<std::pair<double, double>> x, y2;
    std::size_t joins = 0;
    for (std::size_t i = 0; i < u.size(); i++) {
      x.push_back({a.centred()[i], a.weights()[i]});
      y2.push_back({b.centred()[i], b.weights()[i]});
      if (i > 0 && std::fabs(b.value(i) - b.value(i - 1) - 1) > 1e-6) joins++;
    }
    const bool moved = x != y2;
    std::sort(x.begin(), x.end());
    std::sort(y2.begin(), y2.end());
    s.require("permuted: the same values with their weights, in other places, in whole blocks", moved && x == y2 && joins <= 23 && joins >= 18 && b.times() == a.times(), std::to_string(joins) + " joins of 24 blocks");
    // White noise: the null made from one series has the law of fresh series' maxima.
    std::vector<double> fresh, made;
    calx::random::Stream e(79, 0, 0, 0);
    for (std::uint32_t r = 0; r < 200; r++) {
      std::vector<double> w1(u.size());
      for (auto& g : w1) g = e.normal();
      const ts::BoxSeries one(u, w1, 1.0);
      fresh.push_back(ts::strongest(ts::box_search(one, trials, {}, 4)).snr);
      made.push_back(ts::strongest(ts::box_search(one.permuted(32, e), trials, {}, 4)).snr);
    }
    const auto f = ts::maximum_law(fresh), m = ts::maximum_law(made);
    const double mean = f.location - m.location + std::numbers::egamma * (f.scale - m.scale);
    s.check("permuted: on noise the maxima have the mean of fresh series' (four standard errors)", mean, 4 * std::sqrt((f.scale * f.scale + m.scale * m.scale) * 1.645 / 200));
    double above = 0;
    for (double g : fresh) above += g >= m.level(0.05) ? 1.0 / 200 : 0;
    s.check("maximum_law: noise passes its 5% level no more than its share (200 series)", std::max(0.0, above - 0.05), 4 * std::sqrt(0.05 * 0.95 / 200));
    s.check("maximum_law: level and exceedance are inverse", m.exceedance(m.level(0.01)) - 0.01, 1e-14);
    std::vector<double> g;
    for (int i = 0; i < 40000; i++) g.push_back(7 - 0.4 * std::log(e.exponential()));       // Gumbel(7, 0.4)
    const auto law = ts::maximum_law(g);
    s.check("maximum_law: Gumbel's own parameters recovered (location)", law.location - 7, 0.02);
    s.check("maximum_law: Gumbel's own parameters recovered (scale)", law.scale - 0.4, 0.015);
  }

  // ---- every phase ----
  {
    const double P = 3.7, E = 1.234, D = 0.37;
    const auto S = ts::box_phases(series, P, E, D, 8, 1);
    double worst = 0;
    const double step = P / static_cast<double>(S.size());
    for (std::size_t k = 0; k < S.size(); k++) worst = std::max(worst, std::fabs(S[k] - ts::box_at(series, P, E + static_cast<double>(k) * step, D).snr));
    s.check("box_phases: box_at at every centre", worst, 1e-9);
    s.require("box_phases: strongest at the box that is there", std::max_element(S.begin(), S.end()) - S.begin() <= 1 || S.end() - std::max_element(S.begin(), S.end()) <= 1, std::to_string(S.size()) + " phases");
    double mean = 0, square = 0;
    std::size_t n = 0;
    for (std::uint32_t r = 0; r < 200; r++) {
      calx::random::Stream z(80, r, 0, 0);
      std::vector<double> v;
      for (double q : w) v.push_back(z.normal() / std::sqrt(q));
      for (double x : ts::box_phases(ts::BoxSeries(t, v, w), P, E, D, 1, 1)) {
        mean += x;
        square += x * x;
        n++;
      }
    }
    s.check("box_phases: on white noise S has variance 1", square / static_cast<double>(n) - mean / static_cast<double>(n) * mean / static_cast<double>(n) - 1, 4 * std::sqrt(2.0 / static_cast<double>(n)) * 1.1);
  }

  // ---- correlated noise ----
  {
    // White noise, then an autoregression x_i = ρ x_{i−1} + e_i, whose means over m steps have the variance
    // σ²/m · [1 + 2 Σ_{k<m} (1 − k/m) ρᵏ].
    const double rho = 0.6, dt = 0.02;
    std::vector<double> time, white, red;
    calx::random::Stream z(81, 0, 0, 0);
    double x = z.normal();
    for (int i = 0; i < 40000; i++) {
      time.push_back(dt * (i + 0.1 * z.uniform()));
      white.push_back(z.normal());
      red.push_back(x);
      x = rho * x + std::sqrt(1 - rho * rho) * z.normal();
    }
    const std::vector<double> lengths{0.1, 0.2, 0.4, 0.8};
    const ts::BoxSeries calm(time, white, 1.0), rough(time, red, 1.0);
    double worst = 0, off = 0;
    for (const auto& [d, f] : ts::measure_noise(calm, lengths)) worst = std::max(worst, std::fabs(f - 1));
    const auto table = ts::measure_noise(rough, lengths);
    for (const auto& [d, f] : table) {
      const int m = static_cast<int>(std::lround(d / dt));
      double sum = 1, power = 1;
      for (int k = 1; k < m; k++) { power *= rho; sum += 2 * (1 - static_cast<double>(k) / m) * power; }
      off = std::max(off, std::fabs(f / std::sqrt(sum) - 1));
    }
    s.check("measure_noise: 1 on white noise", worst, 0.06);
    auto dips = white;
    for (std::size_t i = 0; i < dips.size(); i++) if (std::fabs(ts::BoxSeries::offset(time[i], 5, 1)) < 0.15) dips[i] -= 100;
    worst = 0;
    for (const auto& [d, f] : ts::measure_noise(ts::BoxSeries(time, dips, 1.0), lengths)) worst = std::max(worst, std::fabs(f - 1));
    s.check("measure_noise: dips of a hundred errors in 6% of the time raise it by half at most", worst, 0.5);
    s.check("measure_noise: the closed form on an autoregression", off, 0.06);
    const auto known = rough.with_noise(table);
    const ts::Box a = ts::box_at(rough, 3.3, 1.0, 0.4), b = ts::box_at(known, 3.3, 1.0, 0.4);
    s.require("with_noise: the same depth, its error F(D) times as large", a.depth == b.depth && std::fabs(b.error / a.error / known.noise(0.4) - 1) < 1e-12 && known.noise(0.4) == table[2].second);
    s.require("F is kept by every series made from this one, and interpolated between durations", known.without(b).noise(0.4) == table[2].second && known.reflected().noise(0.1) == table[0].second && known.noise(0.3) > table[1].second && known.noise(0.3) < table[2].second && known.noise(9) == table[3].second);
    // Over many phases and periods S has unit variance once F is known, and not before.
    double plain = 0, right = 0;
    int n = 0;
    for (int j = 0; j < 400; j++) {
      const double p = 2 + 0.013 * j, e = 0.37 * j;
      plain += std::pow(ts::box_at(rough, p, e, 0.2).snr, 2);
      right += std::pow(ts::box_at(known, p, e, 0.2).snr, 2);
      n++;
    }
    s.check("S has unit variance once F(D) is known", std::sqrt(right / n) - 1, 0.12);
    s.require("and half as much again and more before", std::sqrt(plain / n) > 1.5, std::to_string(std::sqrt(plain / n)));
    std::vector<ts::BoxTrial> grid;
    for (double p : ts::box_periods(2.0, 2.5, time.back(), [](double) { return 0.2; })) grid.push_back({p, 0.1, 0.8});
    double gap = 0;
    std::size_t same = 0;                  // the first observation lies on the edge of a bin, which may go either way
    const auto found = ts::box_search(known, grid);
    for (const auto& q : found) {
      const ts::Box e = ts::box_at(known, q.period, q.epoch, q.duration);
      if (e.inside != q.inside) continue;
      gap = std::max(gap, std::fabs(q.snr - e.snr));
      same++;
    }
    s.check("the search reports S with F(D) in it", gap, 1e-6);
    s.require("and almost every box holds the same observations measured again", 10 * same >= 9 * found.size(), std::to_string(same) + " of " + std::to_string(found.size()));
  }

  // ---- events ----
  {
    const auto u = even(20000, 0.02);     // 400 long
    const double P = 10.0, E = 4.0, D = 0.5, tau = 0.4;
    double plain = 0, offset = 0, expected = 0;
    const int runs = 60;
    for (std::uint32_t r = 0; r < runs; r++) {
      calx::random::Stream z(75, r, 0, 0);
      std::vector<double> own(41);
      for (auto& x : own) x = tau * z.normal();
      std::vector<double> v, c;
      for (double x : u) {
        const double e = z.normal();
        const bool in = in_box(x, P, E, D);
        v.push_back(e - (in ? 1 : 0));
        c.push_back(v.back() - (in ? own[static_cast<std::size_t>(std::lround((x - E) / P))] : 0));
      }
      const auto a = ts::box_events(ts::BoxSeries(u, v, 1.0), {P, D, E, 0, 0, 0, 0, 0});
      const auto b = ts::box_events(ts::BoxSeries(u, c, 1.0), {P, D, E, 0, 0, 0, 0, 0});
      const auto sa = ts::event_statistics(a), sb = ts::event_statistics(b);
      plain += sa.chi2 / static_cast<double>(sa.events - 1) / runs;
      offset += sb.chi2 / static_cast<double>(sb.events - 1) / runs;
      expected = 1 + tau * tau / (a[0].error * a[0].error);
      if (r == 0) {
        s.require("box_events: forty events, numbered from the box's epoch", a.size() == 40 && a[3].number == 3 && std::fabs(a[3].time - 34.0) < 1e-12, std::to_string(a.size()));
        s.check("event_statistics: the depth", sa.depth - 1, 4 * sa.error);
      }
    }
    s.check("events under independent errors: χ²/(n − 1) is 1", plain - 1, 4 * std::sqrt(2.0 / 39 / runs));
    s.check("events with offsets of their own: χ²/(n − 1) is 1 + τ²/σ² (relative)", offset / expected - 1, 4 * std::sqrt(2.0 / 39 / runs));
    {
      calx::random::Stream z(77, 0, 0, 0);
      std::vector<double> v, w;
      for (double x : u) { v.push_back(z.normal() - (in_box(x, P, E, D) ? 1 : 0)); w.push_back(0.5 + z.uniform()); }
      const ts::BoxSeries series(u, v, w);
      const auto box = ts::box_at(series, P, E, D);
      const auto events = ts::box_events(series, box, 0, 1);
      std::size_t inside = 0;
      for (const auto& e : events) inside += e.inside;
      s.check("box_events at the box's own level: their mean depth is the box's", ts::event_statistics(events).depth - box.depth, 1e-13);
      s.require("and every observation inside is in one of them", inside == box.inside, std::to_string(inside));
    }
    std::vector<double> v;
    calx::random::Stream z(76, 0, 0, 0);
    for (double x : u) v.push_back(0.1 * z.normal() - (std::fabs(x - 44.0) < 0.25 ? 5 : 0));
    const auto one = ts::event_statistics(ts::box_events(ts::BoxSeries(u, v, 0.1), {P, D, E, 0, 0, 0, 0, 0}));
    char text[96];
    std::snprintf(text, sizeof text, "share %.3f, S %.1f by the weights and %.2f by the scatter", one.largest_share, one.depth / one.error, one.snr);
    s.require("one accident folded is seen to be one event", one.largest_share > 0.95 && one.snr < 1.2 && one.depth / one.error > 20, text);
  }

  // ---- running median ----
  {
    const auto& x = ref.at("median/y")[0];
    const auto& m = ref.at("median/out")[0];
    const auto u = even(x.size(), 1.0);
    const auto r = ts::running_median(u, x, 14.0);
    double worst = 0;
    for (std::size_t i = 7; i + 7 < x.size(); i++) worst = std::max(worst, std::fabs(r[i] - m[i]));
    s.check("running_median: scipy's median_filter away from the ends", worst, 0);

    calx::random::Stream z(77, 0, 0, 0);
    std::vector<double> a, b;
    std::vector<unsigned char> used;
    double at = 0;
    for (int i = 0; i < 700; i++) {
      at += z.exponential() * 0.1 + (i == 350 ? 9 : 0);
      a.push_back(at);
      b.push_back(std::floor(8 * z.normal()) / 4);      // with ties
      used.push_back(z.uniform() < 0.8);
    }
    const auto q = ts::running_median(a, b, 2.5, used);
    bool same = true;
    for (std::size_t i = 0; i < a.size(); i++) {
      std::vector<double> in;
      for (std::size_t j = 0; j < a.size(); j++) if (used[j] && std::fabs(a[j] - a[i]) <= 1.25) in.push_back(b[j]);
      std::sort(in.begin(), in.end());
      const std::size_t k = in.size();
      same = same && (k == 0 ? std::isnan(q[i]) : q[i] == (k % 2 ? in[k / 2] : 0.5 * (in[k / 2 - 1] + in[k / 2])));
    }
    s.require("running_median: brute force on 700 uneven times with a gap, ties and observations left out", same);

    const auto narrow = ts::running_median(a, b, 2.5, used, 0.4);
    same = true;
    for (std::size_t i = 0; i < a.size(); i++) {
      const double half = std::min(1.25, std::max(0.4, std::min(a[i] - a.front(), a.back() - a[i])));
      std::vector<double> in;
      for (std::size_t j = 0; j < a.size(); j++) if (used[j] && std::fabs(a[j] - a[i]) <= half) in.push_back(b[j]);
      std::sort(in.begin(), in.end());
      const std::size_t k = in.size();
      same = same && (k == 0 ? std::isnan(narrow[i]) : narrow[i] == (k % 2 ? in[k / 2] : 0.5 * (in[k / 2 - 1] + in[k / 2])));
    }
    s.require("running_median: the same with windows that narrow toward the ends", same);
    {
      std::vector<double> line;
      const auto when = even(401, 0.01);
      for (double x1 : when) line.push_back(3 * x1);
      const auto wide = ts::running_median(when, line, 2.0), close = ts::running_median(when, line, 2.0, {}, 0.5);
      double lag = 0, none = 0;
      for (std::size_t i = 0; i < when.size(); i++) if (when[i] >= 0.5 && when[i] <= 3.5) { lag = std::max(lag, std::fabs(wide[i] - line[i])); none = std::max(none, std::fabs(close[i] - line[i])); }
      s.check("a slope is followed with a lag of a quarter of the window's shortfall near an end", lag - 3 * 0.25, 0.02);
        s.check("and half an observation's at most when the window narrows", none, 3 * 0.005 + 1e-9);
    }

    // running_line against the normal equations solved for each window by itself.
    const auto line = ts::running_line(a, b, 2.5, used, 0.4);
    double apart = 0;
    for (std::size_t i = 0; i < a.size(); i++) {
      const double half = std::min(1.25, std::max(0.4, std::min(a[i] - a.front(), a.back() - a[i])));
      double m = 0, x = 0, v = 0, xx = 0, xv = 0;
      for (std::size_t j = 0; j < a.size(); j++) if (used[j] && std::fabs(a[j] - a[i]) <= half) { m += 1; x += a[j] - a[i]; v += b[j]; }
      if (m < 2) continue;
      x /= m;
      v /= m;
      for (std::size_t j = 0; j < a.size(); j++) if (used[j] && std::fabs(a[j] - a[i]) <= half) { xx += (a[j] - a[i] - x) * (a[j] - a[i] - x); xv += (a[j] - a[i] - x) * (b[j] - v); }
      if (xx / m > 1e-6) apart = std::max(apart, std::fabs(line[i] - (v - x * xv / xx)));
    }
    s.check("running_line: the least-squares line of each window by itself", apart, 1e-8);
    {
      // Waves of 11.3 and 5.65 days under a window that holds 99 observations, V = 1.98 (its edges kept between two
      // observations, where rounding cannot tip it): what p passes leave is (1 − sinc(ωV/2))^p of them.
      const double V = 1.98, pi = std::numbers::pi;
      const auto when = even(4001, 0.02);
      double off = 0;
      for (double P : {11.3, 5.65}) {
        std::vector<double> wave;
        for (double x : when) wave.push_back(std::sin(2 * pi * x / P) + 1e-7 * z.normal());
        const double w = 2 * pi / P, part = 1 - std::sin(w * V / 2) / (w * V / 2);
        for (int p = 1; p <= 3; p++) {
          const auto trend = ts::running_trend(when, wave, {.window = 1.99, .passes = p, .clip = 1e9});
          double most = 0;
          for (std::size_t i = 500; i < 3500; i++) most = std::max(most, std::fabs(wave[i] - trend[i]));
          off = std::max(off, std::fabs(most / std::pow(part, p) - 1));
        }
      }
      s.check("running_trend: of a wave, p passes leave the p-th power of what one leaves", off, 0.06);
      // A narrow feature: the part lost is D/V at one pass and at two, and three quarters of it at three.
      std::vector<double> box;
      for (std::size_t i = 0; i < when.size(); i++) box.push_back(1e-7 * z.normal());
      for (std::size_t i = 1995; i <= 2005; i++) box[i] -= 1;
      const double q = 11 * 0.02 / V;
      double worst = 0;
      for (int p = 1; p <= 3; p++) {
        const double lost = -ts::running_trend(when, box, {.window = V, .passes = p, .rounds = 1, .clip = 1e9})[2000];
        worst = std::max(worst, std::fabs(lost / (p == 3 ? 0.75 * q : q) - 1));
      }
      s.check("running_trend: a short feature loses D/V of itself at one pass and at two, three quarters of that at three", worst, 0.12);
      // Outliers: a deep feature and a slope about it leave the trend alone.
      std::vector<double> deep;
      calx::random::Stream e(78, 0, 0, 0);
      for (std::size_t i = 0; i < when.size(); i++) deep.push_back(0.5 * when[i] + 0.01 * e.normal() - (i >= 1990 && i <= 2010 ? 5 : 0));
      const auto kept = ts::running_trend(when, deep, {.window = V});
      double pulled = 0;
      for (std::size_t i = 0; i < when.size(); i++) pulled = std::max(pulled, std::fabs(kept[i] - 0.5 * when[i]));
      s.check("running_trend: a deep feature on a slope does not pull it, nor does an end", pulled, 0.01);
    }

    const std::size_t n = 200001;
    std::vector<double> g(n);
    for (std::size_t i = 0; i < n; i++) g[i] = i < n / 5 ? -100 + z.normal() : z.normal();    // q = 1/5
    const double shift = ts::running_median(even(n, 1.0), g, 2.0 * static_cast<double>(n))[0];
    s.check("a deep feature filling a fifth of the window lowers the median to the rest's quantile (1/2 − q)/(1 − q)", shift - tyche::probability::Normal{}.quantile(0.375), 4 * 1.3 / std::sqrt(0.8 * static_cast<double>(n)));
  }

  // ---- refusals ----
  {
    const std::vector<double> a{0, 1, 2, 3}, b{1, 1, 1, 1}, bad{0, 2, 1, 3}, nan{1, std::nan(""), 1, 1}, zero{1, 0, 1, 1};
    const ts::BoxSeries ok(a, b, 1.0);
    const std::vector<ts::BoxTrial> wide{{2, 0.5, 1.2}};
    s.require("refuses times out of order, missing values, weights of zero, lengths that differ and an error of zero",
              refuses([&] { ts::BoxSeries(bad, b, b); }) && refuses([&] { ts::BoxSeries(a, nan, b); }) && refuses([&] { ts::BoxSeries(a, b, zero); }) &&
                  refuses([&] { ts::BoxSeries(a, std::vector<double>{1, 2}, b); }) && refuses([&] { ts::BoxSeries(a, b, 0.0); }));
    s.require("refuses a box as long as half its period, a duration of nothing, and a window of nothing",
              refuses([&] { ts::box_search(ok, wide); }) && refuses([&] { ts::box_at(ok, 2, 0, 0); }) && refuses([&] { ts::running_median(a, b, 0); }) &&
                  refuses([&] { ts::box_periods(1, 2, 10, [](double) { return 0.0; }); }) && refuses([&] { ts::strongest({}); }) && refuses([&] { ts::maximum_law(std::vector<double>{1, 2}); }));
    s.require("a constant series has no box", ts::strongest(ts::box_search(ok, std::vector<ts::BoxTrial>{{2, 0.2, 0.5}}, {5, 1.25, 1})).snr == 0);
  }
  return s.done();
}
