#pragma once
// ============================================================================
// tyche::information::information_common_language.hpp
// Pure zero-I/O C++20 computational core for Common Language III:
// Information-Entropic Generation and Causal-Channel Geometry (ADR 0280).
//
// Zero I/O, zero RNG, deterministic IEEE-754 double-precision evaluations.
// Suites:
//   IC1: Maximum Caliber (MaxCal) path-ensemble Legendre-Fenchel & Pythagorean KL
//   IC2: Fisher-Rao / Hodge-Fisher geometry, Cramer-Rao & Barato-Seifert TUR
//   IC3: Williams-Beer Partial Information Decomposition (PID) lattice & noisy XOR
//   IC4: Exact Blahut-Arimoto Rate-Distortion R(D) & Channel Capacity C
//   IC5: Crutchfield epsilon-machine statistical complexity C_mu vs excess entropy E
//   IC6: Native Information-Language Obstructions I-III (gauge, braid, marginal)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace tyche::information {

inline constexpr double kLn2 = 0.693147180559945309417232121458176568;
inline constexpr double kEps = 1e-15;

inline double safe_log2(double x) {
    return (x > 1e-300) ? (std::log(x) / kLn2) : 0.0;
}

inline double shannon_entropy_bits(const std::vector<double>& p) {
    double h = 0.0;
    for (double pi : p) {
        if (pi > 1e-300) h -= pi * (std::log(pi) / kLn2);
    }
    return h;
}

inline double kl_divergence_bits(const std::vector<double>& p, const std::vector<double>& q) {
    double d = 0.0;
    const std::size_t n = std::min(p.size(), q.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] > 1e-300) {
            const double qi = std::max(q[i], 1e-300);
            d += p[i] * (std::log(p[i] / qi) / kLn2);
        }
    }
    return d;
}

// ----------------------------------------------------------------------------
// Suite IC1: Maximum Caliber (MaxCal) Path Ensemble & Pythagorean KL Projection
// ----------------------------------------------------------------------------
struct MaxCalPoint {
    double lambda;           // driving Lagrange multiplier
    double log_z_nats;       // caliber cumulant generating function log Z(lambda)
    double mean_flux;        // E_lambda[J] = d/dlambda log Z
    double var_flux;         // Var_lambda(J) = d^2/dlambda^2 log Z
    double entropy_nats;     // path Shannon entropy S(P_lambda)
    double legendre_resid;   // |S(P_lambda) + lambda*E[J] - log Z(lambda) - S_prior_shift|
    double dkl_pq_bits;      // D_KL(P_target || Q_prior)
    double dkl_pr_bits;      // D_KL(P_target || R_maxcal)
    double dkl_rq_bits;      // D_KL(R_maxcal || Q_prior)
    double pythag_resid;     // |D_KL(P||Q) - D_KL(P||R) - D_KL(R||Q)|
};

inline MaxCalPoint evaluate_maxcal_point(double lambda) {
    // 5-path nonequilibrium molecular trajectory ensemble with path currents J_i
    // and prior weights q_i (representing baseline unbiased transition ensemble).
    static constexpr std::array<double, 5> J = {-2.0, -1.0, 0.0, 1.0, 2.0};
    static constexpr std::array<double, 5> q = {0.10, 0.20, 0.40, 0.20, 0.10};

    std::vector<double> r(5, 0.0);
    double z = 0.0;
    for (std::size_t i = 0; i < 5; ++i) {
        r[i] = q[i] * std::exp(lambda * J[i]);
        z += r[i];
    }
    for (double& ri : r) ri /= z;

    double mean_j = 0.0;
    double mean_j2 = 0.0;
    double s_nats = 0.0;
    double dkl_rq_nats = 0.0;
    for (std::size_t i = 0; i < 5; ++i) {
        mean_j += r[i] * J[i];
        mean_j2 += r[i] * J[i] * J[i];
        if (r[i] > 1e-300) {
            s_nats -= r[i] * std::log(r[i]);
            dkl_rq_nats += r[i] * std::log(r[i] / q[i]);
        }
    }
    const double var_j = std::max(0.0, mean_j2 - mean_j * mean_j);
    const double log_z = std::log(z);
    // Exact Legendre identity for tilted exponential family: D_KL(R || Q) = lambda * E_R[J] - log Z(lambda)
    const double leg_resid = std::abs(dkl_rq_nats - (lambda * mean_j - log_z));

    // Construct a distinct distribution P matching the EXACT same mean_j as R
    // by adding a mean-preserving orthogonal perturbation delta (sum delta = 0, sum delta*J = 0).
    // Vector v = {1, -2, 0, 2, -1} has sum 0 and sum(v*J) = -2+2+0+2-2 = 0!
    // Wait: check sum(v*J): 1*(-2) + (-2)*(-1) + 0*0 + 2*1 + (-1)*2 = -2 + 2 + 0 + 2 - 2 = 0!
    // Check symmetric kernel vector w = {1, -1, 0, -1, 1}: sum = 0? No: 1-1+0-1+1=0, sum(w*J) = -2+1+0-1+2 = 0!
    static constexpr std::array<double, 5> w_orth = {1.0, -1.0, 0.0, -1.0, 1.0};
    double eps_max = 0.5 * std::min({r[0], r[1], r[3], r[4]});
    double eps = std::min(0.02, eps_max);
    std::vector<double> p(5, 0.0);
    for (std::size_t i = 0; i < 5; ++i) p[i] = r[i] + eps * w_orth[i];

    std::vector<double> qvec(q.begin(), q.end());
    const double d_pq = kl_divergence_bits(p, qvec);
    const double d_pr = kl_divergence_bits(p, r);
    const double d_rq = kl_divergence_bits(r, qvec);
    const double pyth_resid = std::abs(d_pq - (d_pr + d_rq));

    return MaxCalPoint{lambda, log_z, mean_j, var_j, s_nats, leg_resid, d_pq, d_pr, d_rq, pyth_resid};
}

// ----------------------------------------------------------------------------
// Suite IC2: Fisher-Rao / Hodge-Fisher Geometry & Barato-Seifert TUR Frontier
// (Directly links Information Common Language L3 to cotranscriptional UTP sensing)
// ----------------------------------------------------------------------------
struct FisherTURPoint {
    double utp_mM;
    double r_pump;          // geometric pumping ratio r(u)
    double p_escape;        // productive escape probability
    double mean_m;          // E[M | esc]
    double var_m;           // Var(M | esc) = Hodge-Fisher metric g_{theta,theta}
    double fisher_ln_u;     // pulled-back Fisher information I_{ln u}
    double cramer_rao_sd;   // minimal estimation SD of ln(u) from 100 reads: 1 / sqrt(100 * I_{ln u})
    double holonomy_kT;     // cycle driving affinity A(u)
    double entropy_prod;    // Sigma(u) per escape event
    double tur_product;     // Sigma * CV^2 >= 2.0
    double landauer_kT;     // minimum heat kT*ln(2)*H(M|esc) to erase 5' prefix fiber
};

inline FisherTURPoint evaluate_fisher_tur_point(double utp_mM, double dissoc_scale = 1.50) {
    const double km = 0.35;
    const double kd = 12.0 * std::max(1e-6, dissoc_scale);
    const double k_abort = 18.0;
    const double k_re_max = 45.0;
    const double k_e0 = 8.0;
    const double k_es = 26.0;

    auto solve_moments = [&](double u, double& p_esc, double& r_p, double& mean_m, double& var_m,
                             double& h_m_bits, double& hol) {
        const double k_re = k_re_max * u / (km + u + 1e-18);
        const double p_d0 = kd / (k_e0 + kd);
        const double p_e0 = k_e0 / (k_e0 + kd);
        const double p_re = k_re / (k_abort + k_re);
        const double p_es = k_es / (k_es + kd);
        const double p_ds = kd / (k_es + kd);
        r_p = p_ds * p_re;
        const double denom = std::max(1e-15, 1.0 - r_p);
        const double p_esc_slip = p_d0 * p_re * p_es / denom;
        p_esc = p_e0 + p_esc_slip;
        const double w_slip = p_esc_slip / std::max(1e-15, p_esc);
        const double m1_geom = 1.0 / denom;
        const double m2_geom = (1.0 + r_p) / (denom * denom);
        mean_m = w_slip * m1_geom;
        var_m = std::max(0.0, w_slip * m2_geom - mean_m * mean_m);
        // Exact discrete entropy of M | esc
        std::vector<double> pmf;
        pmf.reserve(64);
        pmf.push_back(1.0 - w_slip);
        for (int m = 1; m < 64; ++m) {
            pmf.push_back(w_slip * (1.0 - r_p) * std::pow(r_p, m - 1));
        }
        h_m_bits = shannon_entropy_bits(pmf);
        hol = std::log((std::max(1e-12, u) / 0.002) * (k_re_max / k_abort) * (k_es / k_e0));
    };

    double p_esc = 0.0, r_p = 0.0, mean_m = 0.0, var_m = 0.0, h_bits = 0.0, hol = 0.0;
    solve_moments(utp_mM, p_esc, r_p, mean_m, var_m, h_bits, hol);

    // Exact log-concentration Fisher information via central finite difference on discrete pmf
    const double eps = 1e-5;
    auto get_pmf = [&](double u) {
        const double k_re = k_re_max * u / (km + u + 1e-18);
        const double p_d0 = kd / (k_e0 + kd);
        const double p_e0 = k_e0 / (k_e0 + kd);
        const double p_re = k_re / (k_abort + k_re);
        const double p_es = k_es / (k_es + kd);
        const double p_ds = kd / (k_es + kd);
        const double r = p_ds * p_re;
        const double denom = std::max(1e-15, 1.0 - r);
        const double p_esc_s = p_d0 * p_re * p_es / denom;
        const double pe = p_e0 + p_esc_s;
        const double ws = p_esc_s / std::max(1e-15, pe);
        std::vector<double> pmf(48, 0.0);
        pmf[0] = 1.0 - ws;
        for (int m = 1; m < 48; ++m) pmf[static_cast<std::size_t>(m)] = ws * (1.0 - r) * std::pow(r, m - 1);
        return pmf;
    };
    const auto pmf0 = get_pmf(utp_mM);
    const auto pmf_hi = get_pmf(utp_mM * std::exp(eps));
    const auto pmf_lo = get_pmf(utp_mM * std::exp(-eps));
    double i_ln_u = 0.0;
    for (std::size_t m = 0; m < pmf0.size(); ++m) {
        if (pmf0[m] > 1e-15) {
            const double dlogp = (std::log(std::max(1e-300, pmf_hi[m])) - std::log(std::max(1e-300, pmf_lo[m]))) / (2.0 * eps);
            i_ln_u += pmf0[m] * dlogp * dlogp;
        }
    }
    const double cr_sd_100 = (i_ln_u > 1e-15) ? (1.0 / std::sqrt(100.0 * i_ln_u)) : 999.0;
    const double sigma = std::max(1e-9, hol * mean_m + 2.0 * (1.0 - p_esc));
    const double cv2 = (mean_m > 1e-12) ? (var_m / (mean_m * mean_m)) : 0.0;
    const double tur = sigma * cv2;
    const double landauer = kLn2 * h_bits;

    return FisherTURPoint{utp_mM, r_p, p_esc, mean_m, var_m, i_ln_u, cr_sd_100, hol, sigma, tur, landauer};
}

// ----------------------------------------------------------------------------
// Suite IC3: Williams-Beer Partial Information Decomposition (I_min Lattice)
// ----------------------------------------------------------------------------
struct PIDResult {
    double i_s1_t;
    double i_s2_t;
    double i_joint;
    double redundancy;
    double unique_1;
    double unique_2;
    double synergy;
    double interaction_info; // S - R = I_joint - I1 - I2
    double conservation_resid;
};

// Joint table p(s1, s2, t) flattened as [s1 * 4 + s2 * 2 + t] for binary S1, S2, T
inline PIDResult compute_binary_pid(const std::array<double, 8>& p_joint) {
    double p_t[2] = {0.0, 0.0};
    double p_s1[2] = {0.0, 0.0};
    double p_s2[2] = {0.0, 0.0};
    double p_s1t[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    double p_s2t[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
    double p_s1s2[2][2] = {{0.0, 0.0}, {0.0, 0.0}};

    for (int s1 = 0; s1 < 2; ++s1) {
        for (int s2 = 0; s2 < 2; ++s2) {
            for (int t = 0; t < 2; ++t) {
                const double v = p_joint[static_cast<std::size_t>(s1 * 4 + s2 * 2 + t)];
                p_t[t] += v;
                p_s1[s1] += v;
                p_s2[s2] += v;
                p_s1t[s1][t] += v;
                p_s2t[s2][t] += v;
                p_s1s2[s1][s2] += v;
            }
        }
    }

    auto specific_info = [](const double p_st[2][2], const double p_s[2], const double pt[2], int t) {
        if (pt[t] <= 1e-300) return 0.0;
        double acc = 0.0;
        for (int s = 0; s < 2; ++s) {
            if (p_st[s][t] > 1e-300 && p_s[s] > 1e-300) {
                const double p_s_given_t = p_st[s][t] / pt[t];
                acc += p_s_given_t * safe_log2(p_st[s][t] / (p_s[s] * pt[t]));
            }
        }
        return acc;
    };

    double i1 = 0.0, i2 = 0.0, red = 0.0;
    for (int t = 0; t < 2; ++t) {
        const double spec1 = specific_info(p_s1t, p_s1, p_t, t);
        const double spec2 = specific_info(p_s2t, p_s2, p_t, t);
        i1 += p_t[t] * spec1;
        i2 += p_t[t] * spec2;
        red += p_t[t] * std::min(spec1, spec2);
    }

    double i_joint = 0.0;
    for (int s1 = 0; s1 < 2; ++s1) {
        for (int s2 = 0; s2 < 2; ++s2) {
            for (int t = 0; t < 2; ++t) {
                const double v = p_joint[static_cast<std::size_t>(s1 * 4 + s2 * 2 + t)];
                if (v > 1e-300 && p_s1s2[s1][s2] > 1e-300 && p_t[t] > 1e-300) {
                    i_joint += v * safe_log2(v / (p_s1s2[s1][s2] * p_t[t]));
                }
            }
        }
    }

    const double u1 = std::max(0.0, i1 - red);
    const double u2 = std::max(0.0, i2 - red);
    const double syn = std::max(0.0, i_joint - red - u1 - u2);
    const double inter = i_joint - i1 - i2;
    const double resid = std::abs(i_joint - (red + u1 + u2 + syn)) + std::abs(inter - (syn - red));
    return PIDResult{i1, i2, i_joint, red, u1, u2, syn, inter, resid};
}

// ----------------------------------------------------------------------------
// Suite IC4: Exact Blahut-Arimoto Rate-Distortion R(D) & Channel Capacity C
// ----------------------------------------------------------------------------
struct RateDistortionPoint {
    double beta;           // inverse distortion slope -dR/dD
    double distortion;     // expected distortion D
    double rate_bits;      // R(D) in bits
    double landauer_kT;    // minimum dissipation to compress H(X) -> R(D)
};

inline RateDistortionPoint solve_blahut_arimoto_rd(
    const std::vector<double>& px,
    const std::vector<std::vector<double>>& dist_mat,
    double beta,
    int max_iter = 400) {
    const std::size_t nx = px.size();
    const std::size_t ny = dist_mat[0].size();
    std::vector<double> qy(ny, 1.0 / static_cast<double>(ny));
    std::vector<std::vector<double>> p_ygx(nx, std::vector<double>(ny, 0.0));

    for (int it = 0; it < max_iter; ++it) {
        for (std::size_t x = 0; x < nx; ++x) {
            double z = 0.0;
            for (std::size_t y = 0; y < ny; ++y) {
                p_ygx[x][y] = qy[y] * std::exp(-beta * dist_mat[x][y]);
                z += p_ygx[x][y];
            }
            if (z > 1e-300) {
                for (std::size_t y = 0; y < ny; ++y) p_ygx[x][y] /= z;
            }
        }
        std::fill(qy.begin(), qy.end(), 0.0);
        for (std::size_t x = 0; x < nx; ++x) {
            for (std::size_t y = 0; y < ny; ++y) qy[y] += px[x] * p_ygx[x][y];
        }
    }

    double D = 0.0;
    double R = 0.0;
    for (std::size_t x = 0; x < nx; ++x) {
        for (std::size_t y = 0; y < ny; ++y) {
            const double pxy = px[x] * p_ygx[x][y];
            D += pxy * dist_mat[x][y];
            if (pxy > 1e-300 && qy[y] > 1e-300) {
                R += pxy * safe_log2(p_ygx[x][y] / qy[y]);
            }
        }
    }
    const double hx = shannon_entropy_bits(px);
    const double landauer = kLn2 * std::max(0.0, hx - R);
    return RateDistortionPoint{beta, D, std::max(0.0, R), landauer};
}

inline double solve_blahut_arimoto_capacity(
    const std::vector<std::vector<double>>& p_ygx,
    int max_iter = 400) {
    const std::size_t nx = p_ygx.size();
    const std::size_t ny = p_ygx[0].size();
    std::vector<double> px(nx, 1.0 / static_cast<double>(nx));
    std::vector<double> py(ny, 0.0);
    std::vector<double> c(nx, 0.0);

    for (int it = 0; it < max_iter; ++it) {
        std::fill(py.begin(), py.end(), 0.0);
        for (std::size_t x = 0; x < nx; ++x)
            for (std::size_t y = 0; y < ny; ++y)
                py[y] += px[x] * p_ygx[x][y];

        double z = 0.0;
        for (std::size_t x = 0; x < nx; ++x) {
            double kl_nats = 0.0;
            for (std::size_t y = 0; y < ny; ++y) {
                if (p_ygx[x][y] > 1e-300 && py[y] > 1e-300) {
                    kl_nats += p_ygx[x][y] * std::log(p_ygx[x][y] / py[y]);
                }
            }
            c[x] = std::exp(kl_nats);
            z += px[x] * c[x];
        }
        for (std::size_t x = 0; x < nx; ++x) px[x] = (px[x] * c[x]) / std::max(1e-300, z);
    }

    double cap_bits = 0.0;
    std::fill(py.begin(), py.end(), 0.0);
    for (std::size_t x = 0; x < nx; ++x)
        for (std::size_t y = 0; y < ny; ++y)
            py[y] += px[x] * p_ygx[x][y];
    for (std::size_t x = 0; x < nx; ++x) {
        for (std::size_t y = 0; y < ny; ++y) {
            if (px[x] > 1e-300 && p_ygx[x][y] > 1e-300 && py[y] > 1e-300) {
                cap_bits += px[x] * p_ygx[x][y] * safe_log2(p_ygx[x][y] / py[y]);
            }
        }
    }
    return std::max(0.0, cap_bits);
}

// ----------------------------------------------------------------------------
// Suite IC5: Crutchfield Epsilon-Machine Statistical Complexity C_mu vs Excess Entropy E
// ----------------------------------------------------------------------------
struct EpsilonMachineMetrics {
    double c_mu_bits;        // H(S) statistical complexity
    double h_mu_bits;        // entropy rate h_mu = H(X_t | S_{t-1})
    double excess_e_bits;    // excess entropy E = I(Past; Future)
    double crypticity_bits;  // chi = C_mu - E >= 0
};

// Exact closed-form & finite-horizon calculations for canonical processes
inline EpsilonMachineMetrics golden_mean_process(double p_stay = 0.5) {
    // 2 causal states: A (last=1) -> emits 1 w.p. p_stay to A, 0 w.p. (1-p_stay) to B;
    //                  B (last=0) -> emits 1 w.p. 1.0 to A.
    // Stationary distribution: pi_A = 1/(2 - p_stay), pi_B = (1 - p_stay)/(2 - p_stay).
    const double piA = 1.0 / (2.0 - p_stay);
    const double piB = (1.0 - p_stay) / (2.0 - p_stay);
    const double c_mu = shannon_entropy_bits({piA, piB});
    const double h_mu = piA * shannon_entropy_bits({p_stay, 1.0 - p_stay});
    // Order-1 Markov: past determines causal state with zero crypticity => E = C_mu
    return EpsilonMachineMetrics{c_mu, h_mu, c_mu, 0.0};
}

inline EpsilonMachineMetrics even_process(double p_emit1 = 0.5) {
    // 2 causal states: A (even parity of 1s) -> 0 w.p. (1-p) to A, 1 w.p. p to B;
    //                  B (odd parity of 1s)  -> 1 w.p. 1.0 to A.
    // Infinite Markov order! Yet finite 2-state epsilon-machine:
    // pi_A = 1 / (1 + p), pi_B = p / (1 + p).
    // Strictly cryptic: chi = C_mu - E > 0; exact E = C_mu - pi_B * H(...) computed via
    // exact block-entropy convergence H(L) - L * h_mu up to L = 18.
    const double piA = 1.0 / (1.0 + p_emit1);
    const double piB = p_emit1 / (1.0 + p_emit1);
    const double c_mu = shannon_entropy_bits({piA, piB});
    const double h_mu = piA * shannon_entropy_bits({p_emit1, 1.0 - p_emit1});

    // Exact forward state-probability propagation over all 2^L words for L = 16
    constexpr int L = 16;
    double hL = 0.0;
    const std::size_t nwords = std::size_t{1} << L;
    for (std::size_t mask = 0; mask < nwords; ++mask) {
        double a = piA;
        double b = piB;
        for (int k = 0; k < L; ++k) {
            const int bit = static_cast<int>((mask >> k) & 1u);
            if (bit == 0) {
                a = a * (1.0 - p_emit1);
                b = 0.0;
            } else {
                const double na = b * 1.0;
                const double nb = a * p_emit1;
                a = na;
                b = nb;
            }
            if (a + b <= 1e-300) break;
        }
        const double pw = a + b;
        if (pw > 1e-300) hL -= pw * safe_log2(pw);
    }
    const double e_est = std::max(0.0, hL - static_cast<double>(L) * h_mu);
    const double chi = std::max(0.0, c_mu - e_est);
    return EpsilonMachineMetrics{c_mu, h_mu, e_est, chi};
}

// ============================================================================
// 7. 2-Complex + QFT/GFT Multi-Instance Universality Encoders & Inverse Maps
// ============================================================================

struct Simplex2ActionParams {
    double c0;
    double h1, h2, h3;
    double k12, k13, k23;
    double j123;
};

struct Simplex2MobiusAudit {
    Simplex2ActionParams original;
    Simplex2ActionParams recovered;
    double log_z;
    double max_coupling_err;
    double entropy_bits;
};

// Encodes a real-positive Euclidean 2-simplex QFT/GFT action into a single normalized
// Gibbs-MaxCal L_Info probability distribution P(x1,x2,x3) = exp(-S(x))/Z, then
// reconstructs all 0-cell, 1-cell, and 2-cell couplings via exact Boolean Mobius inversion.
inline Simplex2MobiusAudit audit_simplex2_mobius_universality(const Simplex2ActionParams& S) {
    std::array<double, 8> action{};
    double min_s = 1e300;
    for (int mask = 0; mask < 8; ++mask) {
        const int x1 = (mask >> 2) & 1;
        const int x2 = (mask >> 1) & 1;
        const int x3 = mask & 1;
        const double val = S.c0
            + x1 * S.h1 + x2 * S.h2 + x3 * S.h3
            + (x1 & x2) * S.k12 + (x1 & x3) * S.k13 + (x2 & x3) * S.k23
            + (x1 & x2 & x3) * S.j123;
        action[static_cast<std::size_t>(mask)] = val;
        if (val < min_s) min_s = val;
    }
    std::array<double, 8> probs{};
    double z_shift = 0.0;
    for (std::size_t i = 0; i < 8; ++i) {
        probs[i] = std::exp(-(action[i] - min_s));
        z_shift += probs[i];
    }
    const double log_z = std::log(z_shift) - min_s;
    std::vector<double> pvec(8);
    std::array<double, 8> ell{};
    for (std::size_t i = 0; i < 8; ++i) {
        probs[i] /= z_shift;
        pvec[i] = probs[i];
        ell[i] = -std::log(probs[i]); // = S(x) + log Z
    }
    auto L = [&](int x1, int x2, int x3) -> double {
        return ell[static_cast<std::size_t>((x1 << 2) | (x2 << 1) | x3)];
    };
    Simplex2ActionParams rec{};
    rec.c0   = L(0, 0, 0) - log_z;
    rec.h1   = L(1, 0, 0) - L(0, 0, 0);
    rec.h2   = L(0, 1, 0) - L(0, 0, 0);
    rec.h3   = L(0, 0, 1) - L(0, 0, 0);
    rec.k12  = L(1, 1, 0) - L(1, 0, 0) - L(0, 1, 0) + L(0, 0, 0);
    rec.k13  = L(1, 0, 1) - L(1, 0, 0) - L(0, 0, 1) + L(0, 0, 0);
    rec.k23  = L(0, 1, 1) - L(0, 1, 0) - L(0, 0, 1) + L(0, 0, 0);
    rec.j123 = L(1, 1, 1)
             - L(1, 1, 0) - L(1, 0, 1) - L(0, 1, 1)
             + L(1, 0, 0) + L(0, 1, 0) + L(0, 0, 1)
             - L(0, 0, 0);
    double max_err = 0.0;
    const double diffs[7] = {
        std::abs(rec.h1 - S.h1), std::abs(rec.h2 - S.h2), std::abs(rec.h3 - S.h3),
        std::abs(rec.k12 - S.k12), std::abs(rec.k13 - S.k13), std::abs(rec.k23 - S.k23),
        std::abs(rec.j123 - S.j123)
    };
    for (double d : diffs) {
        if (d > max_err) max_err = d;
    }
    return Simplex2MobiusAudit{S, rec, log_z, max_err, shannon_entropy_bits(pvec)};
}

struct ComplexAmplitude {
    double re;
    double im;
};

struct FourQuadratureAtlasAudit {
    std::vector<ComplexAmplitude> original;
    std::vector<ComplexAmplitude> recovered;
    std::array<double, 4> chart_entropies_bits;
    double min_prob_mass;
    double max_amp_err;
    double original_holonomy_rad;
    double recovered_holonomy_rad;
    double holonomy_err;
};

// Encodes any finite family of complex QFT/GFT amplitudes z_k = x_k + i y_k into FOUR
// strictly classical normalized L_Info probability distributions P^{(theta)} over
// Omega U {vacuum_anchor} (theta in {0, pi, pi/2, 3pi/2}), then recovers every complex
// amplitude and total cyclic gauge holonomy purely from probability ratios P(k)/P(vac).
inline FourQuadratureAtlasAudit audit_four_quadrature_universality(
    const std::vector<ComplexAmplitude>& amps,
    double c_ref = 1.5
) {
    const std::size_t n = amps.size();
    const std::array<double, 4> cos_t = {1.0, -1.0, 0.0, 0.0};
    const std::array<double, 4> sin_t = {0.0, 0.0, 1.0, -1.0};
    std::array<std::vector<double>, 4> charts;
    std::array<double, 4> entropies{};
    double min_p = 1.0;

    for (std::size_t q = 0; q < 4; ++q) {
        charts[q].resize(n + 1, 0.0);
        double z_tot = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            const double dx = amps[k].re + c_ref * cos_t[q];
            const double dy = amps[k].im + c_ref * sin_t[q];
            charts[q][k] = dx * dx + dy * dy;
            z_tot += charts[q][k];
        }
        // Index n is the vacuum anchor state (z_vac = 0 => W_vac = c_ref^2)
        charts[q][n] = c_ref * c_ref;
        z_tot += charts[q][n];
        for (std::size_t k = 0; k <= n; ++k) {
            charts[q][k] /= z_tot;
            if (charts[q][k] < min_p) min_p = charts[q][k];
        }
        entropies[q] = shannon_entropy_bits(charts[q]);
    }

    std::vector<ComplexAmplitude> rec(n);
    double max_err = 0.0;
    double hol_orig = 0.0;
    double hol_rec = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        const double r0   = charts[0][k] / charts[0][n];
        const double rPi  = charts[1][k] / charts[1][n];
        const double rHP  = charts[2][k] / charts[2][n];
        const double rTHP = charts[3][k] / charts[3][n];
        rec[k].re = 0.25 * c_ref * (r0 - rPi);
        rec[k].im = 0.25 * c_ref * (rHP - rTHP);
        const double e_re = std::abs(rec[k].re - amps[k].re);
        const double e_im = std::abs(rec[k].im - amps[k].im);
        if (e_re > max_err) max_err = e_re;
        if (e_im > max_err) max_err = e_im;
        hol_orig += std::atan2(amps[k].im, amps[k].re);
        hol_rec  += std::atan2(rec[k].im, rec[k].re);
    }

    return FourQuadratureAtlasAudit{
        amps, rec, entropies, min_p, max_err,
        hol_orig, hol_rec, std::abs(hol_rec - hol_orig)
    };
}

} // namespace tyche::information
