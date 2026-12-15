# 0039. Periodic Boxes in Uneven Series, and Trends That Leave Them Standing

- **Status:** Proposed, awaiting the user's review (2026-12-15).
- **Date:** 2026-12-15
- **Decided by:** the infrastructure's astronomy domain ([ADR 0249](https://github.com/huangwanhong-maker/Noetarium-The-Science-and-Humanity-Infrastructure/blob/main/development/decisions/0249-planets-crossing-their-stars.md), proposed), which looks for planets in the light of stars. The user asked what astronomy could begin with on a machine of small disk and no large computer, and approved the search for transits, with the general method here.

## 1. Context

A planet that crosses its star once a period lowers the star's light by a fixed depth for a fixed time. Stated without a star, that is a periodic box: a level that drops by δ for a duration D once every period P. A series read at uneven times for a fault that recurs, a load that drops, a machine that pauses, has the same law. `time_series` could ask for a sinusoid at any frequency (`lomb_scargle.hpp`), but a box that fills a hundredth of its period puts its signal into a hundred harmonics, none of which stands out.

Two general things were wanting besides the search. The slow course of the series must be taken away without taking the box with it. And the largest of some $10^5$ dependent statistics must be judged against what noise gives, where the noise is correlated and holds accidents.

## 2. Decision

`time_series` gains two headers.

**`box_search.hpp`**

| Name | Content |
|---|---|
| `BoxSeries` | Times, values and weights, with the factor $F(D)$ by which correlated noise widens a mean over a duration $D$; `permuted` in blocks, `reflected`, `without` |
| `box_at`, `box_periods`, `box_search`, `refine_box` | The least-squares box at given period, epoch and duration; a grid of periods whose neighbours drift apart by a stated part of a duration; the search over all phases and durations, on any number of threads with the same answer; its refinement. $S = \hat\delta/\sigma_\delta$, whose square is the fall in $\chi^2$ (Kovács, Zucker and Mazeh 2002) |
| `measure_noise` | $F(D)$ from the series itself, by medians over boxes laid along the time (after Pont, Zucker and Queloz 2006) |
| `maximum_law` | Gumbel's law fitted to the largest statistics of a few nulls |
| `box_phases` | $S$ at every phase of one period |
| `box_events`, `event_statistics` | Each occurrence measured by itself, beside its own surroundings or against the whole series, and whether the occurrences agree: Birge's ratio, the error the scatter itself implies, the share of the largest |

**`running.hpp`**

| Name | Content |
|---|---|
| `running_median` | The median over a window of time, with observations that may be left out and a window that stays symmetric near an end |
| `running_line` | A local straight line over the same window, by running sums |
| `running_trend` | The line applied to its own residual (Tukey's twicing), the observations far from the trend left out in rounds that begin leniently |

`check_tyche_box_search` (59 checks) holds $S$ to its closed form and to astropy's `BoxLeastSquares`, the search to brute force and to itself on four threads, the stated losses of the grids, $F(D)$ to the exact variance of an autoregression's means, Gumbel's fit to simulated maxima, `box_events` to independent errors and to errors with a known offset for each event, and the trends to brute force and to their stated errors on a parabola and on waves.

## 3. Alternatives Considered

- **The whole search in the astronomy domain.** Rejected: nothing in it names a star. What does, the durations a star's density allows and the tests of what a planet would do, stays there.
- **Astropy's search behind an interface.** Rejected: the search is wanted in C++ beside its tests, on threads, some twenty times over for the nulls of every star. Astropy remains the reference the checks are held to.
- **The running median alone as the trend,** which is the usual choice. Tried first. At a crest it errs by $g''V^2/32$: on an artificial star turning in 11.3 days it left 40 parts in $10^6$, as much as a small planet's transit, which a second median does not remove, since crests above small noise are outliers to it. Three passes of the line leave 10 to 13.
- **A whitening filter estimated from the spectrum,** as the Kepler mission's pipeline uses. Not taken up: it is stronger where the noise changes through the record, and it needs the series on an even grid. $F(D)$ is one number for each duration.
- **A formula for the probability of the largest $S$.** None is offered: it depends on the number of independent trials and on the noise's correlation. Nulls made from the series answer both.

## 4. Consequences

- tyche gains two headers and one check program, all passing; no other header changes.
- A box shorter than a third of the window keeps its depth to within a stated loss. A longer one is taken for trend.
- The nulls keep what holds within a block. What recurs over longer times (an instrument's monthly rhythm) is answered by the reflected series and not by the permuted one.
- Open: Tukey's biweight as a running location, which the comparison of Hippke et al. (2019) found best for this use; a matched filter in wavelets for noise that changes with time (Jenkins 2002); boxes whose times drift about strict periodicity; the same search on a graphics card.
