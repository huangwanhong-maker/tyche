# assimilation: The State of a Moving System, From What Is Seen of It

*Status: draft (2026-12-17; [decision 0040](../development/decisions/0040-assimilation-begun-and-a-normal-point-in-a-disc.md), proposed).* [Global and local ensemble transforms](ensemble.md) support sparse measurements and correlated errors.

## 1. Concepts

A state moves by a model with its noise, and measurements with theirs are made of it. What is known is a law over the state, carried by the motion (`predict`) and sharpened by each measurement (`update`).

- **Linear and normal:** Kalman's filter carries the law exactly. Its innovations are independent, so their likelihood is the record's and their size tests the model.
- **Nearly so:** the extended filter linearises; the unscented carries chosen points and needs no derivative.
- **Otherwise:** particles, a weighted sample resampled when its weights collapse.
- **The whole record:** the smoother gives each state's law given all that was seen, before and after. The batch solution finds one state and its covariance from everything at once, by least squares.

## 2. Content

`filters.hpp`: `Normal`, `predict`, `update`, `Innovation`, `Step`, `smooth`; `Unscented`; `Particles`; `BatchFit`, `batch`.

`ensemble.hpp` and `local.hpp` add the symmetric square-root analysis, trajectory smoothing, compact localization and conditional predictions for withheld readings.

## 3. Checks

[Ensemble checks](ensemble.md#work-and-checks) compare member-space results with direct Gaussian conditioning in observation space.

`check_assimilation.cpp` (15): the filter's and the smoother's laws against the joint normal law conditioned at once; the innovations' likelihood against the record's; the unscented transform exact on linear maps and, on a square, to the second order; the extended and unscented filters on a pendulum watched from aside; particles against Kalman's; a batch's covariance against the spread of its estimates.

## 4. Dependencies and References

- **Depends on:** calx (`linalg`, `solvers`, `random`).
- **References:**
  - Kalman (1960), *J. Basic Eng.* 82, 35;
  - Rauch, Tung and Striebel (1965), *AIAA J.* 3, 1445;
  - Schweppe (1965), *IEEE Trans. Inf. Theory* 11, 61;
  - Gordon, Salmond and Smith (1993), *IEE Proc. F* 140, 107;
  - Julier and Uhlmann (1997), *Proc. SPIE* 3068, 182.
- **Open:** variational assimilation, scalable handling of very large correlated blocks and noise estimation from innovations.
