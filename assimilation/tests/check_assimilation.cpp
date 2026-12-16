// Checks of tyche/assimilation/filters.hpp: the filter's and the smoother's laws against the joint normal law conditioned at once; the innovations' likelihood against the record's; the unscented transform exact on
// linear maps and, on a square, to the second order; the extended and unscented filters on a pendulum watched from aside; particles against Kalman's; a batch's covariance against the spread of its estimates.

#include <calx/verification/check.hpp>
#include <tyche/assimilation/filters.hpp>

using namespace tyche::assimilation;
using calx::verification::relative;

static double apart(const Matrix& a, const Matrix& b) {
  double w = 0;
  for (std::size_t i = 0; i < a.a.size(); i++) w = std::max(w, std::fabs(a.a[i] - b.a[i]));
  return w;
}
static double apart(const Vector& a, const Vector& b) {
  double w = 0;
  for (std::size_t i = 0; i < a.size(); i++) w = std::max(w, std::fabs(a[i] - b[i]));
  return w;
}

int main() {
  calx::verification::Suite s;
  calx::random::Stream g(3, 0, 0, 0);
  {
    const std::size_t n = 2, T = 12;
    Matrix F(2), Q(2), R(1), P0(2);
    F(0, 0) = 1, F(0, 1) = 0.5, F(1, 0) = -0.3, F(1, 1) = 0.9, Q(0, 0) = 0.04, Q(0, 1) = Q(1, 0) = 0.01, Q(1, 1) = 0.09, R(0, 0) = 0.25, P0(0, 0) = 2, P0(1, 1) = 1, P0(0, 1) = P0(1, 0) = 0.3;
    const auto H = Rectangular::from_rows({{1, 0.4}});
    const Vector m0{1, -1};
    std::vector<double> y;
    for (std::size_t k = 0; k < T; k++) y.push_back(std::sin(0.7 * k) + g.normal());
    // The joint law of every state: mean and covariance, then conditioned on every y at once.
    const std::size_t N = n * T;
    std::vector<Matrix> power{Matrix::identity(2)};
    for (std::size_t k = 1; k < T; k++) power.push_back(F * power.back());
    std::vector<Matrix> V{P0};
    for (std::size_t k = 1; k < T; k++) V.push_back(F * V.back() * calx::linalg::transpose(F) + Q);
    Matrix C(N);
    Vector mean(N);
    for (std::size_t a = 0; a < T; a++) {
      const auto m = calx::linalg::multiply(power[a], m0);
      mean[2 * a] = m[0], mean[2 * a + 1] = m[1];
      for (std::size_t b = 0; b <= a; b++) {
        const Matrix c = power[a - b] * V[b];  // cov(x_a, x_b)
        for (std::size_t i = 0; i < 2; i++) for (std::size_t j = 0; j < 2; j++) C(2 * a + i, 2 * b + j) = C(2 * b + j, 2 * a + i) = c(i, j);
      }
    }
    auto conditioned = [&](std::size_t upto) {
      Normal x{mean, C};
      Rectangular A(upto, N);
      Matrix E(upto);
      for (std::size_t k = 0; k < upto; k++) A(k, 2 * k) = H(0, 0), A(k, 2 * k + 1) = H(0, 1), E(k, k) = R(0, 0);
      const auto v = update(x, Vector(y.begin(), y.begin() + upto), A, E);
      return std::pair{x, v};
    };
    auto block = [&](const Normal& x, std::size_t k) {
      Normal q{{x.mean[2 * k], x.mean[2 * k + 1]}, Matrix(2)};
      for (std::size_t i = 0; i < 2; i++) for (std::size_t j = 0; j < 2; j++) q.covariance(i, j) = x.covariance(2 * k + i, 2 * k + j);
      return q;
    };
    Normal x{m0, P0};
    std::vector<Step> run;
    double logl = 0, wf = 0, ws = 0, wu = 0;
    Normal u = x;
    double logu = 0;
    const Unscented U;
    for (std::size_t k = 0; k < T; k++) {
      Step st;
      st.F = F;
      if (k) x = predict(x, F, Q), u = U.predict(u, [&](const Vector& z) { return calx::linalg::multiply(F, z); }, Q);
      st.predicted = x;
      logl += update(x, {y[k]}, H, R).log_likelihood;
      logu += U.update(u, {y[k]}, [&](const Vector& z) { return calx::linalg::multiply(H, z); }, R).log_likelihood;
      st.filtered = x;
      run.push_back(st);
      const auto q = block(conditioned(k + 1).first, k);
      wf = std::max({wf, apart(q.mean, x.mean), apart(q.covariance, x.covariance)});
      wu = std::max({wu, apart(u.mean, x.mean), apart(u.covariance, x.covariance)});
    }
    const auto whole = conditioned(T);
    const auto sm = smooth(run);
    for (std::size_t k = 0; k < T; k++) { const auto q = block(whole.first, k); ws = std::max({ws, apart(q.mean, sm[k].mean), apart(q.covariance, sm[k].covariance)}); }
    s.check("Kalman's filter is the joint law conditioned on the record so far", wf, 1e-13);
    s.check("  the smoother, on the whole record", ws, 1e-13);
    s.check("  the innovations' likelihood is the record's", logl - whole.second.log_likelihood, 1e-11);
    s.check("  the unscented filter is the same on a linear system", wu + std::fabs(logu - logl), 1e-10);
    Normal z = x;
    const auto v = update(z, {100}, H, R, 25);
    s.require("  a measurement beyond the gate is refused and leaves the state", !v.accepted && apart(z.mean, x.mean) == 0);
    // Particles.
    std::vector<Vector> p;
    const auto L = calx::linalg::cholesky(P0).l, Lq = calx::linalg::cholesky(Q).l;
    auto draw = [&](const Matrix& l) { const double a = g.normal(), b = g.normal(); return Vector{l(0, 0) * a, l(1, 0) * a + l(1, 1) * b}; };
    for (int i = 0; i < 40000; i++) { const auto d = draw(L); p.push_back({m0[0] + d[0], m0[1] + d[1]}); }
    Particles cloud(p);
    double logp = 0;
    for (std::size_t k = 0; k < T; k++) {
      if (k) for (auto& q : cloud.x) { q = calx::linalg::multiply(F, q); const auto d = draw(Lq); q[0] += d[0], q[1] += d[1]; }
      logp += cloud.update([&](const Vector& q) { const double e = y[k] - q[0] - 0.4 * q[1]; return -0.5 * (e * e / 0.25 + std::log(2 * std::numbers::pi * 0.25)); }, g);
    }
    const auto c = cloud.law();
    s.check("40,000 particles: the mean", apart(c.mean, x.mean), 0.03);
    s.check("  the covariance", apart(c.covariance, x.covariance), 0.03);
    s.check("  the record's likelihood", logp - logl, 0.3);
  }
  {
    Matrix P(1);
    P(0, 0) = 0.09;
    const auto c = Unscented{}.through({{2}, P}, [](const Vector& x) { return Vector{x[0] * x[0]}; }).law;
    s.check("the unscented transform of a square: mean m² + σ² and variance 4m²σ² + 2σ⁴", std::hypot(c.mean[0] - 4.09, c.covariance(0, 0) - (4 * 4 * 0.09 + 2 * 0.0081)), 1e-11);
  }
  {
    // A pendulum, its bob's horizontal place measured; the errors of 200 runs within the covariances.
    const double dt = 0.02, q = 0.02, sr = 0.05;
    auto f = [&](const Vector& x) { const double w = x[1] - dt * 9.81 * std::sin(x[0]); return Vector{x[0] + dt * w, w}; };
    Matrix Q(2), R(1), P(2);
    Q(0, 0) = q * q * dt * dt * dt / 3, Q(0, 1) = Q(1, 0) = q * q * dt * dt / 2, Q(1, 1) = q * q * dt, R(0, 0) = sr * sr, P(0, 0) = 0.04, P(1, 1) = 0.09;
    const auto Lq = calx::linalg::cholesky(Q).l;
    double ekf = 0, ukf = 0, chi = 0;
    const int runs = 200, steps = 300;
    for (int r = 0; r < runs; r++) {
      Vector t{1.0, 0};
      Normal a{{t[0] + 0.2 * g.normal(), t[1] + 0.3 * g.normal()}, P}, b = a;
      const Unscented U;
      for (int k = 0; k < steps; k++) {
        t = f(t);
        const double n1 = g.normal(), n2 = g.normal();
        t[0] += Lq(0, 0) * n1, t[1] += Lq(1, 0) * n1 + Lq(1, 1) * n2;
        Matrix F(2);
        const double c = -dt * 9.81 * std::cos(a.mean[0]);
        F(0, 0) = 1 + dt * c, F(0, 1) = dt, F(1, 0) = c, F(1, 1) = 1;
        a = predict(a, f(a.mean), F, Q);
        b = U.predict(b, f, Q);
        const Vector y{std::sin(t[0]) + sr * g.normal()};
        chi += update(a, y, {std::sin(a.mean[0])}, Rectangular::from_rows({{std::cos(a.mean[0]), 0}}), R).distance2 / (runs * steps);
        U.update(b, y, [](const Vector& x) { return Vector{std::sin(x[0])}; }, R);
      }
      auto inside = [&](const Normal& x) {
        const Vector e{t[0] - x.mean[0], t[1] - x.mean[1]};
        const auto w = calx::linalg::multiply(calx::linalg::inverse(x.covariance), e);
        return (e[0] * w[0] + e[1] * w[1]) / runs;
      };
      ekf += inside(a), ukf += inside(b);
    }
    s.check("a pendulum: the extended filter's errors (χ² of 2)", ekf - 2, 0.5);
    s.check("  the unscented filter's", ukf - 2, 0.5);
    s.check("  the innovations' (χ² of 1)", chi - 1, 0.03);
  }
  {
    // A decaying oscillation fitted whole, many times.
    const Vector truth{2, 0.3, 1.7};
    auto model = [](const Vector& x, double t) { return x[0] * std::exp(-x[1] * t) * std::cos(x[2] * t); };
    double chi = 0, fit = 0;
    const int runs = 400;
    for (int r = 0; r < runs; r++) {
      Vector y;
      for (int k = 0; k < 60; k++) y.push_back(model(truth, 0.1 * k) + 0.02 * g.normal());
      auto res = [&](const Vector& x) { Vector v; for (int k = 0; k < 60; k++) v.push_back((y[k] - model(x, 0.1 * k)) / 0.02); return v; };
      const auto b = batch(res, Vector{1.8, 0.25, 1.65}, Vector{1, 0.1, 1});
      Vector e{truth[0] - b.state[0], truth[1] - b.state[1], truth[2] - b.state[2]};
      const auto w = calx::linalg::multiply(calx::linalg::inverse(b.covariance), e);
      for (int i = 0; i < 3; i++) chi += e[i] * w[i] / runs;
      fit += b.chi2 / static_cast<double>(b.degrees) / runs;
    }
    s.check("a batch's errors have the covariance it states (χ² of 3)", chi - 3, 0.4);
    s.check("  its χ² a degree of freedom", fit - 1, 0.03);
    // With a prior on a linear model, the batch is Kalman's update.
    Normal prior{{1, 2}, Matrix(2)};
    prior.covariance(0, 0) = 1, prior.covariance(1, 1) = 2, prior.covariance(0, 1) = prior.covariance(1, 0) = 0.5;
    const auto H = Rectangular::from_rows({{1, 1}, {0, 2}, {3, -1}});
    Matrix R = 0.25 * Matrix::identity(3);
    const Vector y{4, 3, 2};
    auto res = [&](const Vector& x) { auto h = calx::linalg::multiply(H, x); for (int i = 0; i < 3; i++) h[i] = (y[i] - h[i]) / 0.5; return h; };
    const auto b = batch(res, prior.mean, {1, 1}, &prior);
    Normal x = prior;
    update(x, y, H, R);
    s.check("  with a prior, on a linear model, it is Kalman's update", apart(b.state, x.mean) + apart(b.covariance, x.covariance), 1e-7);
  }
  return s.done();
}
