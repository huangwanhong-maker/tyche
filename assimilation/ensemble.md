# A local ensemble transform for sparse observations

A mooring records temperature. Which neighboring depths should change, and by how much? Use a set of physically plausible trajectories with predictions for that sensor. Covariance across trajectories links a measurement to every state variable in the same analysis. A small ensemble can also give apparently strong links between unrelated places. Test the result at withheld locations and times.

## One observation, two times

Include [ensemble.hpp](include/tyche/assimilation/ensemble.hpp) for a global fit or [local.hpp](include/tyche/assimilation/local.hpp) for groups and conditional predictions. Link `tyche::assimilation`.

```cpp
#include <tyche/assimilation/local.hpp>
#include <iostream>

int main() {
  using namespace tyche::assimilation;
  // Columns are three paired trajectories. Rows are two time slices.
  auto x = Rectangular::from_rows({{3, 4, 5}, {-1, 0, 1}});
  std::vector<Reports> data{
      {Rectangular::from_rows({{-1, 0, 1}}), {2}, Matrix::identity(1), {}}};
  EnsembleTransform fit(x.cols, data);
  auto z = fit.apply(x);
  std::cout << z(0, 1) << ' ' << z(1, 1) << '\n';
  for (const auto& p : leave_one_out(x.cols, data))
    std::cout << p.predicted << ' ' << p.variance << '\n';
}
```

The central trajectory moves to 5 and 1. Each row now has sample variance 1/2. Removing the only observation gives its prior predictive mean 0 and variance 2 including measurement error. The earlier estimate uses information from the future. Calling this a forecast at the earlier time would leak data.

## What is being fitted?

The implementation follows [Hunt, Kostelich and Szunyogh](https://arxiv.org/abs/physics/0511236). For $n\ge 2$ ensemble members, let $X$ and $Y$ be state and predicted measurement matrices **after subtracting each row mean**. Supply raw members, with the same trajectory in column $k$ everywhere. Evaluate a nonlinear observation operator separately on each trajectory before centering. Each block supplies measured values, its predictions and an error covariance. Errors in separate blocks are independent conditional on the state. Correlations through the state can connect any two blocks.

Set $s=\sqrt{\gamma/(n-1)}$ with positive covariance inflation $\gamma$. Let $U$ whiten the effective measurement error covariance. In member space form

$$
A=sUY,\quad d=U(y-\bar y),\quad
G=I+A^\top A,\qquad \beta=G^{-1}A^\top d .
$$

The analysis mean is $\bar x+sX\beta$. The updated anomalies are $\sqrt{\gamma}\,XG^{-1/2}$ using the symmetric positive root. `shift()` returns $s\beta$, `anomaly_root()` the right multiplier. `apply` removes any numerical drift of the anomalies' mean. The constant vector is a unit eigenvector of $G$. Member permutations therefore commute with the transformation, including in the presence of repeated eigenvalues. No arbitrary rotation or randomized measurement perturbation enters the update.

For linear observations these are the conditional moments of a Gaussian with the supplied empirical covariance multiplied by $\gamma$. For nonlinear predictions this is a regression using the joint sample moments. Inflation acts on both sets of anomalies after the observation operator. Applying it to initial conditions and rerunning a nonlinear model generally gives a different result. The transform can reuse one fit for multiple times, spatial tiles or diagnostic fields. For subsequent filter cycles, propagate every updated member and include appropriate model error.

## Reliability, missing sensors and localization

A zero reliability excludes a channel before factorization. Its value, predictions and covariance entries may be missing. Positive reliabilities $w_i\le1$ give the following explicit model on the active rows,

$$
R_{\rm eff}=R+\mathrm{diag}\{R_{ii}(1/w_i-1)\}.
$$

This adds independent variance. Off-diagonal covariances stay fixed, so the correlations weaken. The implementation factors $D R_{\rm eff} D$ with $D=\mathrm{diag}(\sqrt{w_i})$ and applies $D$ before triangular solution. This avoids forming $1/w_i$. A vanishing weight continuously recovers the marginal update on the remaining sensors. Validate the supplied active covariance as positive definite before attenuation. An empty reliability vector means all ones.

`analyze_local` receives a partition of state rows and a function of group index, block index and channel index. The returned weight multiplies the baseline reliability. `gaspari_cohn(distance,length)` evaluates the [compact fifth-order taper, equation 4.6](https://gmao.gsfc.nasa.gov/pubs/docs/Gaspari196.pdf#page=30) with support out to twice the given length. Supply finite nonnegative distances and a positive length in matching units. Sensor positions, terrain barriers and timing affect the choice. This approach localizes the use of observations. It does not directly taper the state covariance. [Experiments with correlated errors](https://journals.ametsoc.org/view/journals/mwre/152/1/MWR-D-23-0053.1.xml) motivate testing distinct error and localization scales.

Each row is updated once. Place variables that must obey a linear balance together in the same group. Different transforms can break a constraint across groups. The updated members retain at most $n-1$ independent anomaly directions. Local likelihoods can reuse the same observations and must not be summed as independent evidence.

## Diagnostics and held-out predictions

* `distance2` equals $\|d-A\beta\|^2+\|\beta\|^2$. `log_likelihood` combines it with the log determinants of $R_{\rm eff}$ and $G$ for a Gaussian predictive density on the active reports. A change in support changes the experiment.
* `degrees` is $\sum_j(1-1/\lambda_j)$ for eigenvalues of $G$, the trace of the fitted observation influence. `information` is $\tfrac12\log\det G$ in nats. Both concern the assumed Gaussian update. `condition` reports the eigenvalue ratio.
* `leave_one_out` gives each active reading's prediction conditional on every other active reading. It keeps correlated measurement noise. For predictive precision $P=U^\top(I-AG^{-1}A^\top)U$, the conditional variance is $1/P_{ii}$ and the observed minus predicted value is $[P(y-\bar y)]_i/P_{ii}$. See [Rasmussen and Williams, chapter 5](https://gaussianprocess.org/gpml/chapters/RW5.pdf) for the Gaussian identities. The returned log densities are dependent. Refit with whole stations, blocks or years removed to measure transfer beyond that network.

A finite ensemble, a biased forecast, model error and correlated observations can all distort the innovation distribution. [Proxy error estimation using innovations](https://cp.copernicus.org/articles/21/1801/2025/) illustrates the calibration problem. Learned forecasts can also supply trajectories, as in [ClimaX-LETKF](https://onlinelibrary.wiley.com/doi/full/10.1002/asl2.70062). More general [machine learning and assimilation methods](https://www.nature.com/articles/s44387-026-00107-0) address such questions as learning the dynamics or assimilating raw observations. Here the caller supplies predictions and uncertainties.

## Work and checks

For $m$ active channels in blocks of sizes $b_j$, a fit costs $O(n^3+mn^2+\sum_j(b_j^3+b_j^2n))$. Storage beyond the inputs is $O(n^2+mn+\max_j b_j^2)$. Applying to $p$ rows costs $O(pn^2)$. Local fitting incurs this cost per group using active channels plus a scan over the reports. The implementation favors small and moderate ensembles. It rejects inconsistent shapes, invalid active measurements, nonpositive pivots, unresolved unit eigenvalues and unresolved conditional precisions. Rescale badly conditioned input before interpreting it.

Run `check_tyche_ensemble` and `check_tyche_local`. [Global checks](tests/check_ensemble.cpp) condition joint covariances by direct pivoted elimination in observation space, permute columns, reverse block order and test affine conservation. [Local checks](tests/check_local.cpp) compare deletion diagnostics with reduced fits and exact conditional Gaussians, perturb the withheld datum and test localization near the cutoff. The original [state-space filters](include/tyche/assimilation/filters.hpp) remain available for comparison.
