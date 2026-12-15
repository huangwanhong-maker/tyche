# 0038. Distances between the Laws of Two Samples, the Score of an Ensemble and the Bootstrap of Blocks

- **Status:** Proposed, awaiting the user's review (2026-12-13).
- **Date:** 2026-12-13
- **Decided by:** the infrastructure's platform for climate computation (its idea record `development/ideas/2026-12-12-emerging-computing-for-the-climate.md`, Phase 2), at the user's word to begin its Phases 1 to 3. A substrate standing in for a part of a climate model is judged by whether the closed model's climate is within a tolerance of the reference's. That needs distances between the laws two runs show, each with its normalisation stated, and their sampling error for runs whose states are correlated.

## 1. Context

The literature of closures on Lorenz's two-scale system measures a climate by the marginal law of a resolved variable and its autocorrelation. It uses three Hellinger distances that differ by constant factors (Arnold et al. 2013, eq. 6.2, and Gagne et al. 2020, eq. 9, the squared form; Kühbacher et al. 2026, App. E, eq. 11, its square root), the two-sample Kolmogorov–Smirnov statistic, and for climates at reduced precision the Wasserstein-1 distance (Paxton et al. 2022). tyche held a Hellinger dissimilarity √2 times Kühbacher et al.'s and neither of the others. Its bootstrap resampled independent units or clusters, which understates the sampling error of a statistic of a correlated run.

## 2. Decision

`testing` gains `laws.hpp`:

| Name | Content |
|---|---|
| `wasserstein1(a, b)` | W₁ between empirical laws on the line, exactly, over the pooled sorted points with a compensated sum |
| `kolmogorov_smirnov(a, b)` → `KolmogorovSmirnov{statistic, at, effective, p_limit, p_value}` | the two-sample statistic with ties counted together; Kolmogorov's limiting law and Stephens's corrected form |
| `kolmogorov_upper(λ)` | Kolmogorov's limiting survival function, by its two series |
| `HellingerForm{squared, root, euclidean}`, `binned(a, b, bins or edges)` → `Binned{edges, p, q, outside_p, outside_q}`, `hellinger(p, q, form)` | the Hellinger distance on common bins in the declared form; values outside declared edges counted in no bin and reported |
| `crps_ensemble(members, y, fair)` | the CRPS of an ensemble, plain (Gneiting and Raftery 2007) or fair (Ferro 2014), in O(M log M) |
| `block_resample`, `block_bootstrap` of one series or two | the circular block bootstrap (Politis and Romano 1992), each series of a pair resampled independently |

`time_series/autocorrelation.hpp` gains `ccf(x, y, max_lag)`, the cross-correlation with the divisor n, and `lag_distance(a, b)` → `LagDistance{largest, rms, at}`, the distance between two correlation functions over lags 1 to H.

## 3. Alternatives Considered

- **Kullback–Leibler divergence.** Arnold et al. found it gave "very similar results" to Hellinger and Gagne et al. "no additional information"; it is infinite where one law has an empty bin. Not added.
- **scipy's exact two-sample p-value** (the one-sample law `kstwo` at the rounded effective size). Its computation (Simard and L'Ecuyer 2011) is long, and for the states of a run no independent-draw p-value is right. Stephens's form is within 0.001 of it on the check's samples; the sampling error of a run's statistic is read from blocks.
- **Moving blocks** (Künsch 1989). Values near the ends fall in fewer blocks; circular blocks give every value the same chance.
- **The Hellinger dissimilarity of `multivariate` given a factor.** It is a dissimilarity between sites in Legendre and Legendre's sense, and keeps their D17; the forms of the climate literature are a separate function with the form named at every call.

## 4. Consequences

`check_tyche_laws` (31 checks):

- W₁ and KS are zero between a sample and itself, W₁ is |c| for a shift by c, and both equal scipy's on deterministic samples, with and without ties (a cross-check);
- W₁ between large normal samples is within 0.06% of |1 − σ|√(2/π);
- Kolmogorov's law equals `kstwobign.sf` to 2 × 10⁻¹⁶ at eight points, and the corrected test rejects 4.45% of 2,000 pairs of one law at 5%;
- the three Hellinger forms are related exactly, the euclidean form is `multivariate`'s D17, disjoint laws reach each form's maximum;
- the fair CRPS of five-member ensembles is unbiased for the CRPS of N(0, 1), and the plain form is biased by E|X − X′|/(2M);
- blocks of 100 give the standard error of an AR(1) series' mean within 5%, blocks of 1 underestimate it by √((1 − φ)/(1 + φ));
- `ccf` reproduces `acf` and finds a delay; `lag_distance` between AR(1) series reads max_h |0.5^h − 0.8^h|.

The p-values of `kolmogorov_smirnov` assume independent draws, which the states of a run are not; the header says so. The choice of block length is the caller's; no rule for it is given.
