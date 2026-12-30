---
title: "Analytic Gradient Path"
description: "How the analytic gradient path returns the VQE energy and its exact gradient from one evaluation, and when the pipeline uses it."
---

# Analytic Gradient Path

A gradient optimiser such as L-BFGS-B, the default, needs the gradient of the
energy: for each angle of the ansatz, which way to turn it to lower the energy.

The analytic gradient path returns the energy and the whole gradient from one
evaluation. An evaluation is one call of the objective function, which takes the
angles and returns the energy of the state they prepare. An optimiser step is one
iteration of the optimiser; the starting point is not a step. Each step of a
gradient optimiser needs a gradient. The optimiser may also try several step
lengths before it accepts one (a line search), which adds evaluations.
`Newton-CG` also needs second derivatives: the pipeline estimates each one it
asks for from two more evaluations.

Other local runs use Qiskit Aer. The pipeline gets only the energy from it, so
the gradient has to be estimated separately.

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/analytic_gradient_path.svg"
       alt="Worked example with three angles. Left, the Aer path: one evaluation with the angles as they are gives the energy, then one more per nudged angle gives the slope for that angle, four evaluations in all. Right, the analytic path: one evaluation runs the circuit forwards for the energy and sweeps back through the gates for all three slopes. Below, NH3 at 16 qubits with 96 angles: 97 evaluations per step on the Aer path, 1 on the analytic path." width="800">
  <figcaption>Figure 1. One optimiser step on the Aer path and on the analytic path, for a circuit with three angles.</figcaption>
</figure>

The figure follows one optimiser step for a circuit with three angles. On the
left, the Aer path runs the circuit once as it is and once more per nudged
angle. On the right, the analytic path runs it once and reads every slope on the
way back through the gates.

## Two Ways to Get a Gradient

!!! note "Finite differences"
    The Aer path estimates the gradient by finite differences. A finite
    difference estimates a slope by changing one input a little and
    seeing how the output moves. For L-BFGS-B without a supplied gradient,
    [SciPy uses a forward difference](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html).
    Each shifted angle costs one more evaluation.

With \(p\) parameters, one gradient by finite differences costs \(p + 1\)
evaluations: one at the current angles and one per shifted angle.

The analytic path uses the reverse-mode method of Jones & Gacon (2020), which
Qiskit Algorithms provides as
[ReverseEstimatorGradient](https://qiskit-community.github.io/qiskit-algorithms/stubs/qiskit_algorithms.gradients.ReverseEstimatorGradient.html).
They describe one sweep backwards through the parameterised gates that gives the
derivative at each of them, with a small, fixed number of state vectors. The
cost grows linearly with the number of parameters, and no gate is simulated again
for each one.

The Qiskit documentation adds that it works on a statevector, so it scales
exponentially with the number of qubits.

Each evaluation on this path computes the energy and runs this routine, then
passes both to the optimiser.

Before the sweep, Qiskit rewrites the ansatz so that every parameterised gate is
one the routine can differentiate. It calls this unrolling. The pipeline does it
once per molecule and reuses the result for every evaluation. Only the circuit is
kept; the Hamiltonian matrix is rebuilt each time (see
[The 16-Qubit Limit](#the-16-qubit-limit)).

How much time a step saves was measured, not read off the evaluation count. The
factors per molecule are in [Benchmarking](benchmarking.md#time-to-convergence).

## When the Pipeline Uses It

The pipeline picks the path itself. A run takes it when all six of these hold:

- **Gradient optimiser** - L-BFGS-B (the default) or another that uses a
  gradient. Gradient-free ones such as COBYLA never ask for one.
- **Exact run** - no shot count is set, so the path needs no sampling.
- **Local** - no `--ibm`. The path never reaches an IBM Quantum backend.
- **No noise** - no `--noise`. The path simulates an ideal circuit.
- **No GPU** - no `--gpu`. The path runs on the CPU only.
- **At most 16 qubits** - see [The 16-Qubit Limit](#the-16-qubit-limit).

!!! note "Exact run"
    A local run is exact when it has no shot count. Expectation values then come
    straight from the statevector with no sampling noise. On this path the same
    seed gives the same result bit for bit, in any process on one machine with
    the same library versions and number of cores.

Every other run takes the Aer path, or IBM Quantum with `--ibm`. Two
combinations are refused before any computation: a gradient optimiser with a
shot count, and Newton-CG on a run that cannot take this path, because it needs
an analytic gradient. Both are described under
[`--shots`](../usage/configuration.md#-shots) and
[`--optimizer`](../usage/configuration.md#-optimizer).

No flag switches the path on. [`--exact`](../usage/configuration.md#-exact)
overrides a shot count. [`--no-analytic`](../usage/configuration.md#-no-analytic)
turns the path off for an eligible run, so a benchmark can time the Aer run.

## The 16-Qubit Limit

Above 16 qubits a gradient optimiser takes the Aer path with finite differences.
The statevector itself is small. The pipeline's reasoning is that the gradient
routine builds a sparse matrix of the Hamiltonian on every call, which is what
runs out of memory. During development a 20-qubit run was killed for that
reason; the rerun did not repeat it.

## What It Meant in the Benchmark

From 12 to 16 qubits, the October 2026 rerun converged many times faster on the
analytic path than on Aer on the CPU. Step counts were about the same, so the
gain comes mostly from a cheaper step, not from fewer steps. The ratios are
inflated because the CPU Aer runs shared the host with the GPU runs. The tables
are in [Time to Convergence](benchmarking.md#time-to-convergence).

## Next Steps

- [Benchmarking](benchmarking.md) for timings and step counts
- [Simulation Methods](../usage/simulation-methods.md) for the Aer methods

## References

1. Jones, T. & Gacon, J. *Efficient calculation of gradients in classical simulations of variational quantum algorithms.* arXiv:2009.02823 (2020). [doi:10.48550/arXiv.2009.02823](https://doi.org/10.48550/arXiv.2009.02823)
