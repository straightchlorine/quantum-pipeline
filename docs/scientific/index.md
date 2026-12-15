---
title: "Scientific Background"
description: "Overview of the scientific pages: the VQE algorithm, the analytic gradient path, basis sets, the October 2026 benchmark results and the 20-qubit runs."
---

# Scientific Background

This section explains how the pipeline estimates the ground-state energy of a
molecule, and what the benchmark measured when it did.

VQE (the Variational Quantum Eigensolver) is a hybrid loop. A quantum circuit
prepares a trial state, and a classical optimiser adjusts the circuit until the
energy stops falling. The [VQE Algorithm](vqe-algorithm.md) page walks through it.

The results are from one workstation and a small set of molecules. What they do
and do not show is in
[Limits of the Current Results](benchmarking.md#limits-of-the-current-results).

<div class="grid cards" markdown>

-   :material-atom:{ .lg .middle } **VQE Algorithm**

    ---

    The loop, the three ansatze, the starting parameters and how runs fail.

    [:octicons-arrow-right-24: VQE Algorithm](vqe-algorithm.md)

-   :material-trending-down:{ .lg .middle } **Analytic Gradient Path**

    ---

    How the pipeline gets the energy and its exact gradient in one pass.

    [:octicons-arrow-right-24: Analytic Gradient Path](analytic-gradient.md)

-   :material-molecule:{ .lg .middle } **Basis Sets**

    ---

    The three basis sets, what their names mean and the qubits each needs.

    [:octicons-arrow-right-24: Basis Sets](basis-sets.md)

-   :material-chart-line:{ .lg .middle } **Benchmarking Results**

    ---

    Speed, where runs stop and what the Hartree-Fock start changes.

    [:octicons-arrow-right-24: Benchmarking Results](benchmarking.md)

-   :material-chip:{ .lg .middle } **At 20 Qubits**

    ---

    H\(_2\) in cc-pVDZ: throughput, convergence and the cost of the pre-optimisation.

    [:octicons-arrow-right-24: At 20 Qubits](benchmarking-20-qubits.md)

</div>
