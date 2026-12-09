# 0037. Linear Readouts of Driven Systems and the Baselines They Must Beat

- **Status:** Proposed, awaiting the user's review (2026-12-10).
- **Date:** 2026-12-10
- **Decided by:** the infrastructure's physical-computing domain ([ADR 0218](https://github.com/huangwanhong-maker/Noetarium-The-Science-and-Humanity-Infrastructure/blob/main/development/decisions/0218-a-simulator-for-every-family.md), proposed). The user asked that a simulator be written for every substrate of their monograph on emerging computing for climate change and of their chemistry- and fluid-computing manuscripts. Many of those substrates are claimed to compute as reservoirs: a tank, a BZ array, a delay loop, a spin-torque oscillator, a microcosm, a quantum register. Each claim needs the same three things: a readout, a benchmark and a fair baseline.

## 1. Context

A reservoir is any driven system whose signals are read by a trained linear map while nothing inside it is trained (Jaeger 2001; Maass, Natschläger and Markram 2002). What it computes for a task is the held-out error of that readout. A low error alone shows nothing about the substrate. A ridge readout on the raw input's recent values, a delay line, may do as well. So may the same system with its nonlinearity removed, its linear twin. In either case the readout or the memory did the work. Before this record every family would have written its own ridge regression, its own NARMA and its own capacity, and would have compared them, or not, in its own way.

## 2. Decision

`learning` gains `readout.hpp`:

| Name | Content |
|---|---|
| `Split`, `Readout`, `fit_readout`, `apply_readout` | Ridge regression with an unpenalised intercept, by the QR factorisation of the augmented matrix, never by the normal equations |
| `nrmse`, `readout_error` | The held-out root mean square error divided by the target's standard deviation |
| `tapped_delay` | The rows (u_t, …, u_{t−m+1}): memory without nonlinearity |
| `Narma`, `narma` | The NARMA benchmark of any order, with divergence reported |
| `Capacity`, `memory_capacity` | Jaeger's short-term memory capacity, MC = Σ_k MC_k ≤ N, with the bias of a finite test stretch stated |
| `Comparison`, `compare` | One task, split and penalty given to the system, its linear twin (supplied by the caller, or none) and a delay line; the system computes something for the task only when it beats both, and `gain` says by how much |

`check_tyche_readout` (19 checks): a noiseless linear target's weights recovered exactly; ridge with one signal against w = S_xy/(S_xx + λ); the intercept unpenalised; a delay line's capacity equal to its number of taps and nothing beyond; a ring of six independent signals reaching MC = 6; NARMA of orders 2 and 10 against their recursions; `compare` choosing the right baseline and recognising a system that holds the products a task needs.

## 3. Alternatives Considered

- **Each family its own readout.** Rejected: the comparisons would not be the same comparison, and the domain's ADR 0218 makes the comparison the test of every claim of reservoir computing.
- **The readout in the physical-computing domain.** Rejected: a ridge readout, NARMA and memory capacity name no substrate; neuroscience's networks and kinesis's forecasters can use them too.
- **The normal equations.** Rejected: delay lines and smooth reservoirs give nearly collinear columns.

## 4. Consequences

- tyche gains one header and one check program (19 checks), all passing.
- Every reservoir of the physical-computing domain reports `compare`. On the domain's own runs the system wins against both baselines only on a few tasks: products of inputs, short NARMA on a quantum register at one coupling, NARMA2 in a microcosm. NARMA10 is lost to the linear twin or the delay line in every family where it was tried.
- Open: the full set of information-processing capacities of Dambre et al. (2012), of which MC is the linear part; readouts with uncertainty; nonlinear readouts (next-generation reservoir computing), which the domain found doing the work in one case.
