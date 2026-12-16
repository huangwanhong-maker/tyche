# 0040. Assimilation Begun, and the Probability of a Normal Point in a Disc

- **Status:** Proposed (2026-12-17).
- **Date:** 2026-12-17
- **Decided by:** the user asked for "all astrodynamics and related algorithms" (the infrastructure's ADR 0254, proposed). An orbit is found from tracking by least squares and filters, and the risk of a collision is the probability of a disc under a normal law. Neither names a satellite, so Claude wrote both here.

## 1. Context

`assimilation` was planned and empty. `spatial` conditioned a Gaussian field on one reading at a time, which is an update without a motion between readings. `processes` filtered a hidden Markov model of finitely many states.

## 2. Decision

- **`assimilation/filters.hpp`:**
  - `Normal`, `predict`, `update`: Kalman's filter, and its extended form when the caller gives the Jacobians. The covariance is updated in Joseph's form. Each update gives its innovation, its likelihood and its distance, against which a gate may refuse a measurement.
  - `smooth`: Rauch, Tung and Striebel's smoother.
  - `Unscented`: the unscented transform and filter, without derivatives.
  - `Particles`: the bootstrap filter with systematic resampling.
  - `batch`: the state and its covariance from a whole record at once, by calx's Levenberg–Marquardt.
- **`probability/disc.hpp`:** the probability that a normal point of the plane falls in a disc, by one quadrature, and the greatest that any scaling of its covariance gives.

## 3. Alternatives Considered

- **Filters in physis's `control`,** beside the steady observer. Rejected: a filter is inference, whose likelihood tests the model; control uses what it answers.
- **The square-root and information forms.** Deferred: Joseph's form suffices at the dimensions met so far.
- **Chan's series for the disc.** Rejected: the quadrature is as fast and exact at every size.

## 4. Consequences

- **Checks, 22 in two programs:** `check_tyche_assimilation` (15), in which the filter's and the smoother's laws equal the joint normal law conditioned at once, and the innovations' likelihood the record's; `check_tyche_disc` (7), against Rayleigh's law, Rice's, and a fine sum.
- **Open:** ensemble and variational methods (the assimilation of weather), square-root forms, smoothers for nonlinear models, noise estimated from the innovations.
