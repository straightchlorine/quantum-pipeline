---
title: "Optimizers: COBYLA, L-BFGS-B and More"
description: "The ten optimisers the pipeline offers for VQE, which need a gradient, how --max-iterations and --convergence set their SciPy options, and which were actually run."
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
| `TNC` | Yes | 500 evaluations | Generic |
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

Both flags are explained in [Configuration](configuration.md#-max-iterations);
this is what they become in SciPy's options.

**`--max-iterations N`** (default 100). The pipeline stops after N evaluations of
the energy, or after `--max-evaluations` if that is smaller, and returns the best
energy seen. N is also the SciPy cap. So N counts evaluations, not optimiser
steps. A gradient optimiser on the Aer path spends one evaluation per parameter
plus one on every step, as
[Analytic Gradient Path](../scientific/analytic-gradient.md#two-ways-to-get-a-gradient)
shows. Every optimiser is given N, with these additions:

| Optimiser | Options set from N |
|---|---|
| `L-BFGS-B` | `maxiter` and `maxfun`, plus `ftol` and `gtol` at 1e-15 |
| `trust-constr` | `maxiter`, plus `xtol` and `gtol` at 1e-15 |
| `TNC` | `maxfun` (it has no `maxiter`) |
| `COBYLA` | `maxiter`; a warning if N is below the parameter count plus 2 |
| the rest | `maxiter` |

The pipeline's reasoning for the 1e-15 values is that SciPy then stops later than
with its own tolerances, so the cap decides. A run can still stop earlier.
SciPy says `maxfun` of `L-BFGS-B` may be exceeded when the gradient is estimated
numerically
([L-BFGS-B](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html)),
so the pipeline also counts evaluations itself.

**`--convergence --threshold T`** (default 1e-6). The pipeline ignores
`--max-iterations`, with a warning if it was changed. SciPy gets the cap from
the table above, and `--max-evaluations` (default 30,000) bounds the run.
`L-BFGS-B` gets `ftol` and `gtol` equal to T, and `SLSQP` gets `ftol`. Every
optimiser except `L-BFGS-B` gets T as SciPy's `tol`; `trust-constr` and
`Newton-CG` get nothing else. SciPy turns `tol` into the tolerances that method
uses ([`minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)),
so T does not mean the same thing everywhere. For `L-BFGS-B` it is the relative
change in the energy and the largest gradient component; for `COBYLA` SciPy
describes it as a lower bound on the size of the trust region.

Without `--convergence` the command line always sends a limit, 100 by default.
The caps in the table are therefore reached only under `--convergence`, or from
Python code that passes neither value.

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
