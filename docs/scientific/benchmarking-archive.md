---
title: "Archived Thesis Benchmarks"
description: "The 2025 engineering-thesis benchmark results of the pipeline, kept as a record of what the thesis reported and where each number comes from."
---

# Archived Thesis Benchmarks

!!! warning "Archived"
    These are the results of the engineering thesis (pipeline version 1.x, 2025).
    They are kept as a record and are not current. The current results are on
    [Benchmarking Results](benchmarking.md).

## How These Numbers Were Obtained

- **Logs.** Every number comes from container logs kept from the runs. No log
  records the machine's RAM.
- **Timings.** Seconds per evaluation are the last log timestamp minus the first,
  divided by the number of logged cost evaluations. The overall figure is the
  unweighted mean of those per-run values. A logged line is one evaluation of the
  energy, not one optimiser iteration; the thesis calls them iterations.
- **Shots and seed.** 1,024 shots was that version's default and nothing overrode
  it, but no log states the count. No run was seeded: the initial parameters differ
  in every lane and every repeat.
- **No convergence.** Every finished run stopped on the evaluation limit and logged
  "convergence not achieved", after 14 to 21 optimiser steps (counts are exact
  multiples of the parameter count plus one).
- **Runs.** The thesis counts 24 STO-3G runs (6 CPU, 9 per GPU), including 6 repeats
  and 3 cut runs (logs pulled while they ran).

**Source markers.** *logs*: reproduced from the thesis logs. *text*: stated in the
thesis text only. *not reproduced*: the logs give a different value, shown beside
it. *data*: from the thesis data files, parsed from the same logs, not re-derived.

## Hardware and Parameters { #hardware-and-parameters }

| Name | Processor or GPU | Memory | Source |
|------|------------------|--------|-----|
| CPU | Intel Core i5-8500 (6 cores at 3.00 GHz) | 16 GB RAM | text |
| GPU1 | NVIDIA GTX 1060 (1,280 CUDA cores) | 6 GB | text |
| GPU2 | NVIDIA GTX 1050 Ti (768 CUDA cores) | 4 GB | text |

| Setting | Value | Source |
|---------|-------|-----|
| Basis set | STO-3G (cc-pVDZ for H\(_2\) only) | logs |
| Simulation | Statevector, on the CPU and on the GPU | text |
| Ansatz | EfficientSU2, 3 repetitions | logs |
| Initial parameters | Random, uniform on \([0, 2\pi]\) | text |
| Optimiser | L-BFGS-B, stopping tolerance \(10^{-6}\) on the energy change and on the gradient | logs |
| Limits | STO-3G: 100 evaluations and 100 iterations; cc-pVDZ: 50 iterations (set A), 100 (set B) | logs |

## Molecules and Iteration Counts { #molecules-and-iteration-counts }

The thesis table listed LiH, BeH\(_2\), H\(_2\)O and NH\(_3\) at 8, 10, 12 and 12
qubits. The parameter counts in the logs give 12, 14, 14 and 16 (parameters divided by 8).

| Molecule | Qubits | Parameters | Thesis text | Logs, first pass | Source |
|----------|--------|------------|-------------|------------------|-----|
| H\(_2\) | 4 | 32 | about 650 | 627 | not reproduced |
| HeH\(^+\) | 4 | 32 | about 630 | 572 | not reproduced |
| LiH | 12 | 96 | 1,455 | 1,455 | logs |
| BeH\(_2\) | 14 | 112 | 2,373 | 2,298 | not reproduced |
| H\(_2\)O | 14 | 112 | 2,185 | 2,185 | logs |
| NH\(_3\) | 16 | 128 | 2,410 | 2,410 | logs |

"First pass" is the mean over the three lanes of the first run of each molecule.
The thesis BeH\(_2\) figure is the CPU and GTX 1050 Ti count. The cc-pVDZ H\(_2\) runs
have 20 qubits and 160 parameters (logs).

- **CPU:** five molecules finished; NH\(_3\) was cut at 1,942 evaluations.
- **GPU1 and GPU2:** all six finished, then the list restarted for no cause the logs
  show. GPU1 logged H\(_2\) 528, HeH\(^+\) 693 and LiH cut at 669; GPU2 logged 495, 528
  and LiH cut at 207.
- **Totals:** 31,760 STO-3G and 6,238 cc-pVDZ evaluations (logs).

## Best Energies { #best-energies }

Each value is the lowest single sampled energy over all runs of that molecule on
that lane, repeats and cut runs included. The NH\(_3\) CPU value comes from the cut run.

| Molecule | CPU (Ha) | GTX 1060 (Ha) | GTX 1050 Ti (Ha) | Source |
|----------|----------|---------------|------------------|-----|
| H\(_2\) | -0.7924 | -1.0514 | -1.0680 | logs |
| HeH\(^+\) | -2.5513 | -3.6501 | -3.5615 | data |
| LiH | -5.3203 | -5.2310 | -6.0486 | logs |
| BeH\(_2\) | -12.9810 | -12.6049 | -12.4624 | logs |
| H\(_2\)O | -51.4429 | -59.3978 | -57.3218 | logs |
| NH\(_3\) | -47.8811 | -46.2565 | -50.3604 | logs |

The thesis compared the lowest value per molecule with an STO-3G reference:

| Molecule | Best VQE (Ha) | Reference (Ha) | Method | Thesis error | Source |
|----------|---------------|----------------|--------|--------------|-----|
| H\(_2\) | -1.07 | -1.117 | Hartree-Fock | 4.2 % | text |
| HeH\(^+\) | -3.65 | -2.927 | Full CI | 24.7 % | text |
| LiH | -6.05 | -7.882 | CCSD | 23.2 % | text |
| BeH\(_2\) | -12.98 | -15.15 | FCI/CAS | 14.3 % | text |
| H\(_2\)O | -59.40 | -74.963 | Hartree-Fock | 20.8 % | text |
| NH\(_3\) | -50.36 | -55.454 | Hartree-Fock | 9.2 % | text |

The best-energy columns are electronic energies, without nuclear repulsion. The
reference column is a total energy, so the percentages compare two different quantities.

## GPU Speedup at STO-3G { #gpu-speedup-at-sto-3g }

| Lane | Seconds per evaluation | Evaluations | Runs | Speedup | Source |
|------|------------------------|-------------|------|---------|-----|
| CPU | 4.259 | 8,832 | 6 | 1.00x | logs |
| GTX 1060 | 2.357 | 12,057 | 9 | 1.81x | logs |
| GTX 1050 Ti | 2.454 | 10,871 | 9 | 1.74x | logs |

Each time is a mean over the runs of that lane: 6 for the CPU, 9 for each GPU. The
speedup is the ratio of two such means.

No thesis script generates the per-molecule ranges. The logs column is the first-pass
CPU time divided by the GTX 1060 time and by the GTX 1050 Ti time.

| Molecule | Thesis text | Logs (GTX 1060, GTX 1050 Ti) | Source |
|----------|-------------|------------------------------|-----|
| H\(_2\) | 0.8-1.0x | 0.88x, 0.88x | text |
| HeH\(^+\) | 0.9-1.1x | 0.86x, 0.85x | text |
| LiH | 1.5-1.6x | 0.95x, 0.96x | not reproduced |
| BeH\(_2\) | 1.8-2.1x | 1.37x, 1.33x | not reproduced |
| H\(_2\)O | 1.3-1.4x | 1.36x, 1.33x | logs |
| NH\(_3\) | 1.3-1.4x | 1.36x, 1.28x | logs |

## cc-pVDZ Results { #cc-pvdz-results }

The thesis ran H\(_2\) in cc-pVDZ (20 qubits) on all three lanes at the same time. No
run finished: the logs were pulled after about 41.5 hours, and no run total was
stored, so every time below comes from log timestamps. The numbers are from set A;
set B, a later restart with a higher limit, is not included.

| Lane | Seconds per evaluation | Evaluations | Speedup | Lowest energy logged (Ha) | Source |
|------|------------------------|-------------|---------|---------------------------|-----|
| CPU | 206.19 | 724 | 1.00x | about 25.12 | logs |
| GTX 1060 | 50.55 | 2,957 | 4.08x | about 23.56 | logs |
| GTX 1050 Ti | 58.42 | 2,557 | 3.53x | about 25.51 | logs |

The speedups are the same whether taken from seconds per evaluation or from the
ratio of evaluation counts. The energies are electronic. The thesis figure caption
gives about -1 Ha as the correct value and says the runs stopped at 24 to 26 Ha.

## Conclusions Drawn at the Time { #conclusions-drawn-at-the-time }

- The thesis concluded that the GPUs gave a speedup of 1.74-1.81x at STO-3G and 3.53-4.08x at cc-pVDZ.
- The thesis concluded that the GTX 1060 with 6 GB of memory was the most efficient configuration.
- The thesis concluded that faster hardware completes more iterations in the same time and so reaches lower energies.
- The thesis concluded that the main cause of the energy differences was random initialisation, which trapped runs in local minima, and called it insufficient.
- The thesis concluded that the errors against the reference values were 4-25 %.
- The thesis concluded that all hardware converged to similar energies, with no loss of numerical accuracy on the GPU.
- The thesis concluded that H\(_2\) in cc-pVDZ did not reach the ground state.
