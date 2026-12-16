# Decision Log

Each record captures one decision that shapes the structure, interfaces or tooling of tyche.

- Records are numbered and never rewritten.
- When a decision changes, a new record supersedes the old one, and the old record's status is updated to point to it.

## 1. Index

| No. | Decision | Status |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-scope-boundaries-and-dependencies.md) | Scope, boundaries and dependencies | Accepted |
| [0003](0003-the-first-modules.md) | The first modules: probability, descriptive statistics, regression and time series | Accepted, provisionally |
| [0004](0004-gaussian-conditioning.md) | Gaussian conditioning, the first content of `spatial` | Accepted, provisionally |
| [0005](0005-spectral-inference-harmonics-and-point-patterns.md) | Spectral inference, harmonic analysis, Lomb–Scargle, and point patterns of marks | Accepted, provisionally |
| [0006](0006-change-points-penalties-and-factorisations.md) | Change points, penalised regression, non-negative least squares and non-negative factorisation | Accepted, provisionally |
| [0007](0007-sum-of-single-effects-variance-components-and-multiple-testing.md) | The sum of single effects, variance components, smoothing splines and multiple testing | Accepted, provisionally |
| [0008](0008-the-learning-module.md) | The learning module: networks, backpropagation and Adam; rank correlation | Accepted, provisionally |
| [0009](0009-decisions-under-partial-observation.md) | Decisions under partial observation: POMDPs and their variants | Accepted, provisionally |
| [0010](0010-markov-chains-observed-at-discrete-times.md) | Markov chains observed at discrete times: the panel likelihood | Accepted, provisionally |
| [0011](0011-hidden-markov-models.md) | Hidden Markov models with Gaussian emissions | Accepted, provisionally |
| [0012](0012-exceedance.md) | Annual losses and exceedance curves | Accepted, provisionally |
| [0013](0013-spatial-autocorrelation.md) | Spatial autocorrelation: Moran's I, global and local | Accepted, provisionally |
| [0014](0014-panels-and-the-sandwich.md) | Panels and the sandwich, moved from nomos | Accepted, provisionally |
| [0015](0015-spatial-regression.md) | Spatial regression: lag and error models, LM tests, impacts | Accepted, provisionally |
| [0016](0016-information-through-a-record.md) | Information through a record: entropy, the chain rule of relative entropy as what a record shows and hides, the rate at which jump processes part | Accepted, provisionally |
| [0017](0017-classes-and-communities.md) | Classes and communities: diversity and its partition, richness, coverage, rarefaction and extrapolation (`classes`); dissimilarities, principal coordinates, PERMANOVA, PERMDISP and the Mantel test (`multivariate`) | Accepted, provisionally |
| [0018](0018-compositions.md) | Compositions: Aitchison's geometry of the simplex, balances and pivot coordinates, the centre and the variation matrix, the replacement of zeros, compositions as predictors (with reallocation) and as responses (`compositions`) | Accepted, provisionally |
| [0019](0019-relational-data.md) | Relational data: density, reciprocity, the dyad and triad censuses, clustering, components and cores; assortativity, the E–I index and homophily; Burt's brokerage; QAP, MRQAP and conditional uniform graph tests (`networks`) | Accepted, provisionally |
| [0020](0020-lifetime-laws.md) | Lifetime laws: the exponential, Weibull and lognormal distributions | Accepted, provisionally |
| [0021](0021-bayesian-computation.md) | Bayesian computation: conjugate models, adaptive Metropolis and HMC, R̂ and the effective sample size (`bayes`) | Accepted, provisionally |
| [0022](0022-uncertainty-and-sensitivity.md) | Uncertainty and sensitivity: designs, propagation and the delta method, Morris's screening, Sobol' indices (`uncertainty`) | Accepted, provisionally |
| [0023](0023-graphical-models-and-belief-functions.md) | Graphical models and belief functions: Bayesian networks with exact elimination, likelihood ratios, the most probable explanation, belief propagation and EM (`graphical`); Dempster–Shafer mass functions, their transforms and rules of combination, discounting, the pignistic law and Choquet expectations (`beliefs`) | Accepted, provisionally |
| [0024](0024-decisions-in-one-step-and-the-value-of-information.md) | Decisions in one step (expected utility; maximin, maximax, Hurwicz, Laplace, minimax regret; credal sets, Γ-maximin, α-maxmin, interval dominance, maximality, E-admissibility), decision trees folded back, the value of perfect and sample information, stochastic dominance and certainty equivalents (`decision`) | Accepted, provisionally |
| [0025](0025-mixed-and-latent-variable-models.md) | Linear mixed models by profiled REML and ML; factor analysis by ML with varimax; latent class analysis | Accepted, provisionally |
| [0026](0026-information-bought-under-a-budget-and-intervals-for-a-proportion.md) | Information bought under a budget: the tests worth running before separate decisions, as a knapsack of their EVSIs; Wilson's and Clopper and Pearson's intervals for a proportion | Accepted, provisionally |
| [0027](0027-comparing-groups-and-testing-what-a-search-finds.md) | Comparing groups, and testing what a search finds | Accepted, provisionally |
| [0028](0028-change-of-support-and-estimates-withheld.md) | Change of support, and estimates withheld where they cannot be trusted | Accepted, provisionally |
| [0029](0029-layers-of-a-loss-and-basis-risk.md) | Layers of a loss (per year and per event, from a record or a published curve) and the basis risk of a payout on an index | Accepted, provisionally |
| [0030](0030-ideal-points-from-votes.md) | Ideal points from votes: the one-dimensional probit model of roll calls by EM accelerated by SQUAREM, with fit, standardisation and intervals by a parametric bootstrap | Accepted, provisionally |
| [0031](0031-forecasts-compared.md) | Forecasts compared: the naive forecasts (random walk, mean, fitted AR(1)), rolling one-step forecasts, Newey and West's long-run variance, Diebold and Mariano's test with Harvey, Leybourne and Newbold's correction | Accepted, provisionally |
| [0032](0032-the-order-of-two-questions.md) | The order of two questions: saturated, order-free, q = 0 and projective models fitted and nested, the QQ equality by its z-test and shown within a margin by two one-sided tests | Accepted, provisionally |
| [0033](0033-latent-positions-with-their-group.md) | Latent positions of a network with the group under which they are identified: the adjacency spectral embedding, generalised to signatures (p, q); statistics tested for invariance under the group before they are reported; Procrustes alignment; the profile likelihood of the scree; the bipartite ordering that the complexity index is | Accepted, provisionally |
| [0034](0034-nested-forecasts-and-conditional-predictive-ability.md) | Nested forecasts and conditional predictive ability: Clark and West's adjusted test between nested models, Giacomini and White's test with test functions | Accepted, provisionally |
| [0035](0035-census-records-and-the-price-decomposition.md) | Census records and the Price decomposition: a population at two times with its genealogy (transmission shares, arrivals by source, operators, exit reasons); the change of a character's mean decomposed exactly in four forms (survivors, incumbent, average, declared), with Price's fitness form, selection by nested groups, credits to operators, sources and reasons, the second moment, composed spans; exact in rationals | Accepted, provisionally |
| [0036](0036-ranks-of-two-samples.md) | Ranks of two samples: Mann and Whitney's U by midranks, the area under the curve it is, and its normal test with ties | Accepted, provisionally |
| [0037](0037-linear-readouts-and-their-baselines.md) | Linear readouts of driven systems: ridge readouts by QR, NRMSE, NARMA, Jaeger's memory capacity, and the comparison of a reservoir with its linear twin and a delay line | Proposed |
| [0038](0038-distances-between-laws-and-blocks.md) | Distances between the laws of two samples (Wasserstein-1, two-sample Kolmogorov–Smirnov, Hellinger in three declared forms), the CRPS of an ensemble, the circular block bootstrap, the cross-correlation and the distance between correlation functions | Proposed |
| [0039](0039-periodic-boxes-and-trends-that-leave-them.md) | Periodic boxes in uneven series: the least-squares search over period, phase and duration, correlated noise measured at each duration, nulls from the series itself with Gumbel's law, the box's occurrences measured one by one; and running medians, lines and robust trends that leave short features standing | Proposed |
| [0040](0040-assimilation-begun-and-a-normal-point-in-a-disc.md) | `assimilation` begun: Kalman's filter linear, extended and unscented, the smoother, particles, the batch solution; and the probability that a normal point of the plane falls in a disc | Proposed |

## 2. Template

```markdown
# NNNN. Title

- **Status:** Proposed | Accepted | Superseded by NNNN
- **Date:** YYYY-MM-DD
- **Decided by:** …

## 1. Context
## 2. Decision
## 3. Alternatives Considered
## 4. Consequences
```
