---
title: "Optimizers: COBYLA, L-BFGS-B and More"
description: "The ten optimisers the pipeline offers for VQE, which need a gradient, how --max-steps, --max-evaluations and --convergence set their SciPy options, and which were actually run."
---

# Optimizers

In the [VQE loop](../scientific/vqe-algorithm.md#algorithm-overview) the
optimiser is the part that picks the next set of ansatz angles from the energies
seen so far. The pipeline hands this to SciPy's `minimize`. Choose the method
with `--optimizer`; the default is `L-BFGS-B`.

```bash
quantum-pipeline -f data/molecules.json --optimizer COBYLA --shots 1024
```

## The Ten Optimisers

The list is in
[`settings.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/settings.py),
and the options each one gets are built in
[`optimizer_config.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/solvers/optimizer_config.py).
Four have a config class of their own; the other six share one generic class.

| `--optimizer` | Needs a gradient | Cap under `--convergence` | Config |
|---|---|---|---|
| `L-BFGS-B` (default) | Yes | 15,000 iterations | Own class |
| `COBYLA` | No | 1,000 evaluations | Own class |
| `SLSQP` | Yes | 100 iterations | Own class |
| `trust-constr` | Yes | 1,000 iterations | Own class |
| `Nelder-Mead` | No | 5,000 iterations | Generic |
| `Powell` | No | 10,000 iterations | Generic |
| `BFGS` | Yes | 1,000 iterations | Generic |
| `CG` | Yes | 2,000 iterations | Generic |
| `TNC` | Yes | 30,000 evaluations | Generic |
| `Newton-CG` | Yes, analytic path only | 1,000 iterations | Generic |

The caps are constants in
[`constants.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/constants.py)
and in the generic class. SciPy counts iterations for most methods but function
evaluations for COBYLA and TNC
([COBYLA](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-cobyla.html),
[TNC](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-tnc.html)).
SciPy describes COBYLA as based on linear approximations of the objective, and
Powell as one-dimensional minimisations along a set of directions
([Powell](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-powell.html)).
The pipeline passes no bounds or constraints to any method, so the
"bounded" and "constrained" in some names make no difference here.

## What the Flags Do

The flags are described in [Configuration](configuration.md#-max-steps); this is
what they become in SciPy's options.

**`--max-steps N`** (default 300). Steps and evaluations are defined in
[Analytic Gradient Path](../scientific/analytic-gradient.md). A step can cost
several evaluations, so each has its own flag. The run ends after N steps unless something else stops it first, and
records the stop reason `MAX_STEPS_REACHED`; SciPy's own wording is kept as the
optimiser message, as
[What a Run Records](configuration.md#what-a-run-records) describes. The
optimisers do not all count the same thing:

| Optimiser | `--max-steps` counts |
|---|---|
| `L-BFGS-B`, `BFGS`, `CG`, `Newton-CG`, `SLSQP`, `Powell` | Optimiser steps, passed to SciPy as `maxiter` |
| `trust-constr`, `Nelder-Mead` | Optimiser steps. SciPy counts the starting point as the first iteration of these two, so the pipeline passes N + 1 as `maxiter` and the run records N steps |
| `COBYLA` | Evaluations, so `--max-steps N` allows N evaluations. It needs at least the parameter count plus 2 evaluations, SciPy raises N to that when it is lower, and the pipeline warns; with a limit that low the run ends on its starting evaluations and records few or no steps |
| `TNC` | SciPy has no step option for `TNC`, so the pipeline stops it after N steps itself |

A step is one row in the step list: the position the optimiser accepted, or kept
when it rejected its trial step. A rejected step repeats the previous position and is
recorded all the same, so some step rows hold equal parameters.

Under a step limit the pipeline also sets some convergence tolerances to 1e-15.
The pipeline's reasoning is that SciPy's own tolerances differ by optimiser and
would end a slowly improving run early, so the number of steps would depend on
whether the run happened to converge. With the tolerances pinned, a slowly improving
run is not cut short by them, though it can still stop before the step limit. The
pins are:

| Optimiser | Pinned under a step limit |
|---|---|
| `L-BFGS-B` | `ftol`, `gtol` |
| `SLSQP` | `ftol` |
| `trust-constr` | `xtol`, `gtol` |
| `Nelder-Mead` | `xatol`, `fatol` |
| `Powell` | `ftol` |
| `TNC` | `xtol`, `gtol` |
| `BFGS`, `CG`, `COBYLA`, `Newton-CG` | Nothing; they stop on SciPy's own tolerances |

`BFGS`, `CG` and `COBYLA` are left alone, because a pin cost more evaluations and
turned converged runs into runs reported as not converged. A pin on `Newton-CG`
gained nothing. The
[changelog](../changelog.md#convergence-tolerances-under-a-step-limit) has the
measurements and the changes since 2.5.2. The table is a single dictionary in
[`optimizer_config.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/solvers/optimizer_config.py).

**`--max-evaluations M`** (default 30,000). The pipeline counts evaluations
itself and stops after M, for every optimiser. It returns the best energy seen
and records the stop reason `MAX_EVALUATIONS_REACHED`. `L-BFGS-B` and `TNC` also
get M as SciPy's `maxfun`, and the stop reason is `MAX_EVALUATIONS_REACHED` whichever
of the two ended the run; from Python without M, `TNC` takes the default ceiling of
30,000 as `maxfun`, never the step limit. SciPy says `maxfun` of `L-BFGS-B` may be exceeded
when the gradient is estimated numerically
([L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html)),
which is why the pipeline counts as well. A gradient optimiser on the Aer path
spends one evaluation per parameter plus one on every step, as
[Analytic Gradient Path](../scientific/analytic-gradient.md#two-ways-to-get-a-gradient)
shows, so on that path M can end a run before the step limit does.

**`--convergence --threshold T`** (default 1e-6). The pipeline ignores
`--max-steps`, with a warning if you passed it. SciPy gets the cap from the
[optimiser table](#the-ten-optimisers), and `--max-evaluations` bounds the run. No tolerance is pinned.
`L-BFGS-B` gets `ftol` and `gtol` equal to T, and `SLSQP` gets `ftol`. Every
optimiser except `L-BFGS-B` gets T as SciPy's `tol`; `trust-constr` and
`Newton-CG` get nothing else. SciPy turns `tol` into the tolerances that method
uses ([`minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)),
so T does not mean the same thing everywhere. For `L-BFGS-B` it is the relative
change in the energy and the largest gradient component; for `COBYLA` SciPy
describes it as a lower bound on the size of the trust region.

Without `--convergence` the command line always sends a step limit, 300 by
default. The caps in that table are therefore reached only under `--convergence`,
or from a Python config object built with neither value.

From Python, the budgets are keyword-only: `VQESolver` and `VQERunner` take
everything after their first arguments by keyword, so a positional call written
for the old meaning raises a `TypeError`. The library classes take `max_steps`
and `max_evaluations`; only `VQERunner` still accepts `max_iterations`, as a
deprecated alias of `max_steps`. A step limit together with a threshold raises a
`ValueError`. `VQERunner` checks the optimiser name and both budgets in its
constructor, so a bad value fails before any molecule loads.

## What the Pipeline Refuses

- **Gradient optimisers with `--shots`.** The pipeline's reasoning is that finite
  differences of a sampled energy only measure noise, so the run exits with
  code 2; see [`--shots`](configuration.md#-shots).
- **`Newton-CG` off the analytic path.** SciPy raises an error without a
  gradient function, so the run exits with code 2 unless it takes the path
  described in
  [Analytic Gradient Path](../scientific/analytic-gradient.md#when-the-pipeline-uses-it).

SciPy offers more methods than these ten, such as COBYQA. The command line
accepts only the ten; those needing a Hessian are left out on purpose, in the
pipeline's reasoning (see `constants.py`).

## What Was Measured

The October 2026 benchmark used `L-BFGS-B` only; see
[Benchmarking](../scientific/benchmarking.md#how-it-was-measured). The v2.0.0
verification in the
[changelog](../changelog.md#200) ran `COBYLA`, `L-BFGS-B`, `SLSQP`,
`Nelder-Mead`, `Powell` and `BFGS` on H\(_2\) and HeH\(^+\). It shows that they
ran to completion, not which is better, because the rows differ in budget,
ansatz and start. No results are documented for `CG`, `TNC`, `Newton-CG` or
`trust-constr`; their unit tests check the options they get and that SciPy
accepts them.
