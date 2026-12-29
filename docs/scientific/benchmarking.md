---
title: "Benchmarking Results: VQE Speed, Accuracy"
description: "Benchmark results from the October 2026 rerun: GPU speedups, analytic-gradient timings, where VQE runs stop relative to Hartree-Fock and FCI, and the Hartree-Fock start."
---

# Benchmarking Results

This page reports VQE benchmarks run in October 2026 on one workstation with two
GPUs: speed per evaluation, time to convergence, where runs stop and what a
Hartree-Fock (HF) start changes. Runs are placed against the HF energy and the
exact energy from full configuration interaction (FCI), both explained under
[Ansatz Construction](vqe-algorithm.md#ansatz-construction).

!!! note "Data provenance"
    These results come from a rerun on an isolated host: the main run on
    2026-10-18, and a 20-qubit follow-up from 2026-10-19 to 2026-10-28.

## Results at a Glance { #headline-results }

| Question | Answer |
|----------|--------|
| [Is the GPU faster per evaluation?](#speed-per-evaluation) | Not at 4 qubits (0.89 to 1.00x). From 12 to 16 qubits it is 1.1 to 1.4x faster. |
| [How much faster is the analytic gradient?](#time-to-convergence) | 51 to 134x in mean wall time for LiH to NH\(_3\) (12 to 16 qubits). Each step is cheaper, and the number of steps stays about the same. CPU-Aer shared the host with the GPU lanes, which raises these ratios. |
| [Where do runs stop?](#converged-energies) | Mostly on the HF energy: 36 of 66 random-start runs. Only H\(_2\) reaches FCI (8 runs). HeH\(^+\) ends in the wrong electron-count sector (12 runs), and 10 stop elsewhere. |
| [Does the HF start help at STO-3G?](#hartree-fock-start-at-sto-3g) | Rarely. It reaches FCI in 1 of 18 runs and mostly stays on the plateau. It needs 1.3 to 12x fewer evaluations but more wall time. |
| [Do the lanes agree?](#reproducibility) | Yes, except one H\(_2\)O run. Without it, final energies differ by 1.4e-4 Ha or less. |
| [What happens at 20 qubits?](benchmarking-20-qubits.md) | The GPUs are 3.53x and 3.06x faster per evaluation. No run reaches FCI: all stop at the HF plateau, 34.7 mHa above FCI, or stop far above it. The HF start needs 17.3% fewer evaluations. |

## How It Was Measured

| Item | Value |
|------|-------|
| Host | Debian 13, Intel Core i5-8500 (6 cores @ 3.00 GHz), 31.5 GB (29.4 GiB) RAM |
| GPU1 | NVIDIA GTX 1060 (1280 CUDA cores, 6 GB VRAM), compute capability 6.1 |
| GPU2 | NVIDIA GTX 1050 Ti (768 CUDA cores, 4 GB VRAM), compute capability 6.1 |
| Software | driver 550.163.01, CUDA 12.6.3, Qiskit 2.5.2, Qiskit Aer 0.17.2, Qiskit Nature 0.8.0, SciPy 1.18.1, NumPy 2.5.4, PySCF 2.14.0 |

!!! note "Lane, cell and seed"
    A lane is one fixed way of running the simulation. A cell is one run: one
    molecule at one seed on one lane. The seed fixes the random starting
    parameters, and every lane gets the same ones for the same seed.

Four lanes ran the cells. Aer is the Qiskit simulator. Evaluation, optimiser step
and the analytic path are defined on [Analytic Gradient Path](analytic-gradient.md).

| Lane | What it runs | Qubit limit |
|------|--------------|-------------|
| CPU-Aer | Aer on the CPU, finite-difference gradient | 20 |
| GPU1 | Aer on the GTX 1060, finite-difference gradient | 20 |
| GPU2 | Aer on the GTX 1050 Ti, finite-difference gradient | 20 |
| CPU analytic | the analytic gradient path: energy and exact gradient in one pass | 16 |

!!! note "Quiet and at once"
    A lane runs quiet when it is alone on the host. Three lanes run at once when
    the three Aer lanes share the six CPU cores. A lane runs slower when it
    shares the host, so speeds are compared only within one phase.

A phase is one fixed setup of lanes, molecules, seeds and stop. The main run had
the first five phases below: 183 cells in 20 h 32 min, with no failures or
resumes. The follow-up added the last two, with 8 cells.

| Phase | What ran | Molecules | Seeds | Stop | Cells |
|-------|----------|-----------|-------|------|-------|
| Quiet run (B) | One lane at a time | 6 STO-3G | 1 | 200 evaluations | 24 |
| Three lanes at once (A) | Three Aer lanes at once, then the analytic lane | 6 STO-3G | 1-3 | 1,000 evaluations | 72 |
| Run to convergence (A2) | As A; NH\(_3\) seed 1 only on the Aer lanes | 6 STO-3G | 1-3 | \(10^{-6}\) stop, cap 18,000 evaluations | 66 |
| HF start (H) | Analytic lane only | 6 STO-3G | 1-3 | As A2 | 18 |
| 20-qubit speed (C) | Three Aer lanes at once | H\(_2\) cc-pVDZ | 1 | 1,000 evaluations | 3 |
| 20 qubits, random start (C2) | Analytic lane, GPU1, GPU2 | H\(_2\) cc-pVDZ | 1-3 on analytic, 1 on GPUs | \(10^{-6}\) stop, cap 24,000 evaluations | 5 |
| 20 qubits, HF start (C2H) | Analytic lane only | H\(_2\) cc-pVDZ | 1-3 | As C2 | 3 |

All runs used EfficientSU2 with 2 repetitions, exact expectation values (no shot
noise) and a random start uniform over \([0, 2\pi)\), unless the HF start is
named. The optimiser is L-BFGS-B. According to the
[SciPy documentation](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html),
it stops when the relative change in the energy between iterations, or the
largest gradient component, falls below \(10^{-6}\). The caps count evaluations.

## Molecules and Reference Energies

Parameters is the number of rotation angles in the circuit. Energies are total
energies, nuclear repulsion included, unless a table says electronic.

| Molecule | Qubits | Parameters | HF total (Ha) | FCI total (Ha) |
|----------|--------|------------|---------------|----------------|
| H\(_2\) | 4 | 24 | -1.116684 | -1.137270 |
| HeH\(^+\) | 4 | 24 | -2.841362 | -2.851004 |
| LiH | 12 | 72 | -7.862027 | -7.882403 |
| BeH\(_2\) | 14 | 84 | -15.560312 | -15.595177 |
| H\(_2\)O | 14 | 84 | -74.963023 | -75.012578 |
| NH\(_3\) | 16 | 96 | -55.453943 | -55.518879 |
| H\(_2\) in cc-pVDZ | 20 | 120 | -1.128715 | -1.163414 |

The gap between the two energy columns is the correlation energy, the part VQE
must recover to improve on HF. For LiH to NH\(_3\) it grows from 20.4 to 64.9
mHa, and for H\(_2\) it is 20.6 mHa. All are far above the 1.6 mHa that counts
as reaching FCI. Each run gets one of four labels from its final total energy:

| Class | Final total energy | Meaning |
|-------|--------------------|---------|
| Reached FCI | Within 1.6 mHa of FCI | The threshold Tilly et al. (2022) call chemical precision |
| HF plateau | Within 1 mHa of HF | VQE ended where a classical mean-field calculation ends. Not a barren plateau |
| Wrong sector | More than 1.6 mHa below FCI | A state with another electron count, see [Failure Modes](vqe-algorithm.md#failure-modes) |
| Elsewhere | Any other stop | For example BeH\(_2\) seed 2, 175 mHa above HF |

## Is the GPU Faster? { #speed-per-evaluation }

Only from 12 qubits up, and then by 1.1 to 1.4x per evaluation. At 4 qubits it is
not faster. The 20-qubit result is on [the second page](benchmarking-20-qubits.md).

Times come from the quiet run at seed 1. A speedup is the CPU-Aer time divided
by the GPU time, GPU1 first and GPU2 second. The last column is from three lanes
at once, mean over seeds 1-3. The analytic lane is left out: one evaluation
returns the energy and the whole gradient, so seconds per evaluation would compare
unlike things.

| Molecule | Qubits | CPU-Aer (s) | GPU1 (s) | GPU2 (s) | Speedup quiet, GPU1 / GPU2 | Speedup at once, GPU1 / GPU2 |
|----------|--------|-------------|----------|----------|----------------------------|------------------------------|
| H\(_2\) | 4 | 0.0056 | 0.0060 | 0.0063 | 0.93x / 0.89x | 0.92x / 0.93x |
| HeH\(^+\) | 4 | 0.0086 | 0.0086 | 0.0093 | 1.00x / 0.92x | 0.96x / 0.93x |
| LiH | 12 | 0.2028 | 0.1824 | 0.1871 | 1.11x / 1.08x | 1.09x / 1.09x |
| BeH\(_2\) | 14 | 0.2761 | 0.1999 | 0.2089 | 1.38x / 1.32x | 1.37x / 1.33x |
| H\(_2\)O | 14 | 0.5134 | 0.3933 | 0.3989 | 1.31x / 1.29x | 1.31x / 1.28x |
| NH\(_3\) | 16 | 2.6081 | 2.0561 | 2.0956 | 1.27x / 1.24x | 1.37x / 1.32x |

- **At 4 qubits** - the likely reason is a fixed cost per evaluation that
  outweighs the arithmetic. This was not measured.
- **Sharing the host** - it slows CPU-Aer more than the GPUs. On NH\(_3\),
  CPU-Aer goes from 2.61 to 2.87 s per evaluation and GPU1 from 2.06 to 2.09 s.
- **Growth with size** - from 12 to 16 qubits each extra qubit costs 1.83 to
  1.89x more on the three Aer lanes, close to the doubling of the statevector
  (\(2^n\) amplitudes).
- **Idle cards** - from nvidia-smi samples. At STO-3G peak memory was 71 MiB
  (GTX 1060) and 53 MiB (GTX 1050 Ti). In the run to convergence mean utilisation
  was 3.1% and 4.5%, and the cards read 0% in about two thirds of the samples.

The cards are older consumer GPUs of one generation, and the six molecules differ
in Hamiltonian, so the speedups are a trend, not a law per qubit. This corrects
the thesis figure, see [What This Changes](#what-this-changes-in-the-thesis-results).

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/f01_seconds_per_evaluation.svg"
       alt="Seconds per energy evaluation against qubit count for CPU-Aer, GPU1 and GPU2, log scale" width="800">
  <figcaption>Figure 1. Seconds for one energy evaluation, per molecule, on the three Aer lanes. The vertical axis is logarithmic: each gridline is ten times the one below. Molecules are ordered by size, so the horizontal axis is not a qubit scale. Where the lines touch, the GPU gives no gain. The gap on the right is the GPU lead at 20 qubits, measured with the three lanes running at once.</figcaption>
</figure>

## How Much Faster Is the Analytic Gradient? { #time-to-convergence }

From 12 to 16 qubits it converges 51 to 134 times faster than CPU-Aer in mean
wall time, because each step is cheaper, not because there are fewer steps.

The table gives the mean wall time of one run to the \(10^{-6}\) stop in the run
to convergence. The Aer lanes ran at once and the analytic lane afterwards.

| Molecule | CPU-Aer | GPU1 | GPU2 | Analytic | CPU-Aer / GPU1 | CPU-Aer / GPU2 | CPU-Aer / analytic |
|----------|---------|------|------|----------|----------------|----------------|--------------------|
| H\(_2\) | 9.1 s | 9.7 s | 9.7 s | 2.1 s | 0.94 | 0.93 | 4 |
| HeH\(^+\) | 8.5 s | 9.2 s | 9.2 s | 1.6 s | 0.93 | 0.92 | 5 |
| LiH | 14.1 min | 12.6 min | 12.7 min | 9.2 s | 1.12 | 1.11 | 92 |
| BeH\(_2\) | 17.8 min | 13.0 min | 13.4 min | 21.1 s | 1.37 | 1.33 | 51 |
| H\(_2\)O | 43.9 min | 33.8 min | 35.0 min | 30.9 s | 1.30 | 1.25 | 85 |
| NH\(_3\) (Aer: seed 1) | 451.9 min | 325.0 min | 318.5 min | 3.4 min (seeds 1-3) | 1.39 | 1.42 | 134 |

The three Aer lanes slowed each other: CPU-Aer on NH\(_3\) seed 1 took 3.08 s per
evaluation while the GPU lanes still ran and 2.61 s after, about 18% slower. The
CPU-Aer over analytic ratios include that. The NH\(_3\) ratio also divides the
CPU-Aer seed-1 run by the analytic mean of seeds 1-3. At seed 1 alone CPU-Aer
needs 27,111 s and the analytic lane 270 s, 100x.

### Steps to the Stop

An Aer lane spends (parameters + 1) evaluations per step. The analytic lane counts
differently; see
[Two Ways to Get a Gradient](analytic-gradient.md#two-ways-to-get-a-gradient).
All 48 Aer cells stopped at the end of a whole step, so their step counts compare
directly. The step costs come from the quiet run.

| Molecule | Aer evaluations to stop | Analytic steps to stop | Analytic step cheaper than a CPU-Aer step | than a GPU1 step |
|----------|-------------------------|------------------------|-------------------------------------------|------------------|
| H\(_2\) | 700-1,200 | 28-47 | 3.4x | 3.7x |
| HeH\(^+\) | 375-1,075 | 15-43 | 4.4x | 4.4x |
| LiH | 3,723-4,161 | 51-57 | 84.8x | 76.3x |
| BeH\(_2\) | 3,400-3,995 | 40-47 | 53.7x | 38.9x |
| H\(_2\)O | 4,760-5,270 | 48-61 | 89.5x | 68.6x |
| NH\(_3\) | 9,021-9,409 | 57-91 | 97.0x | 76.5x |

The step counts match closely: equal in 26 of the 48 cells, within 2 in 39, and 3
to 11 apart in the other 9. The worst case is H\(_2\)O seed 3, with 57 to 59
Aer steps against 48 analytic. The analytic path stops at 16 qubits (see
[The 16-Qubit Limit](analytic-gradient.md#the-16-qubit-limit)).

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/f04_wall_time_to_convergence.svg"
       alt="Wall time to convergence per lane as a ratio to CPU-Aer, and Aer steps against analytic steps" width="800">
  <figcaption>Figure 2. a) How many times faster than CPU-Aer each lane reached the stop, on a logarithmic axis; the line at 1x is CPU-Aer itself. Filled triangles are the analytic lane's whole run, hollow triangles the cost of one of its steps. The two sit close together, so the gain comes from a cheaper step. b) Steps to the stop on the Aer lanes against the analytic lane, one point per molecule and seed. Points on the diagonal took the same number of steps.</figcaption>
</figure>

### Planning a Campaign

As a scale from this host: 7 days of CPU-Aer time at 12 to 16 qubits would take
about 5 to 6.3 days on the GTX 1060, using the quiet speedups of 1.11x to 1.38x.
On the analytic path a LiH to NH\(_3\) run takes 9 seconds to 3.4 minutes on
average, so a hundred NH\(_3\) runs take about 6 hours.

## Where Do Runs Stop?

Mostly on the HF plateau.

### Converged Energies

Total energies in Ha where each random-start run to convergence stopped, after at
most 9,409 evaluations. An entry holds for all lanes present unless it says
otherwise.

| Molecule | Seed 1 | Seed 2 | Seed 3 |
|----------|--------|--------|--------|
| H\(_2\) | HF plateau | reached FCI, -1.13726 | reached FCI, -1.13727 |
| HeH\(^+\) | wrong sector, -3.01337 (162 mHa below FCI) | wrong sector, -3.01332 | wrong sector, -3.01335 |
| LiH | HF plateau, 0.00 to 0.02 mHa from HF | HF plateau, 0.13 to 0.14 mHa from HF | HF plateau, 0.02 to 0.05 mHa from HF |
| BeH\(_2\) | HF plateau | elsewhere, -15.385 (175 mHa above HF, 210 mHa above FCI) | HF plateau |
| H\(_2\)O | elsewhere, -74.699 (264 mHa above HF) | HF plateau | HF plateau; analytic lane elsewhere, 2.48 mHa above HF |
| NH\(_3\) | HF plateau | analytic lane only: elsewhere, 1.37 mHa above HF | analytic lane only: HF plateau |

No molecule above 4 qubits reaches FCI from a random start, on any lane. VQE
recovered none of the correlation energy for LiH to NH\(_3\). H\(_2\) is the
exception, with 8 of its 12 runs at FCI. HeH\(^+\) ends in another
electron-count sector in all 12 of its runs, so an energy below FCI is a fault,
not a success.

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/f07_converged_energy_outcome.svg"
       alt="Stacked bars per molecule showing how many runs reached FCI, stopped on the HF plateau, stopped elsewhere or ended in the wrong sector, for the random start and for the Hartree-Fock start" width="800">
  <figcaption>Figure 3. Where each run stopped. One bar per molecule; the number in a segment counts the runs with that outcome, and n is the number of runs (6 for NH3, because the Aer lanes ran it at seed 1 only). a) Random start, all four lanes. b) Hartree-Fock start, analytic lane only. Grey is the HF plateau, which fills most bars.</figcaption>
</figure>

### Why Runs Stop on the Plateau

The length of the energy gradient was measured at the random start (CPU-Aer,
three lanes at once) and at the stop of the run to convergence. At the start it
grows from 0.35 Ha/rad (H\(_2\), 4 qubits) to 6-12 Ha/rad (H\(_2\)O and NH\(_3\)).
At the stop it is at most 0.04 Ha/rad, near the 0.01 Ha/rad resolution of the
finite-difference estimate.

McClean et al. (2018) show that for a wide class of random circuits the gradient
shrinks exponentially with the number of qubits, a barren plateau. Here the
gradient at the start did not shrink as the molecule grew. The check used one
random start per seed and does not test the definition.

The gradient at the stop is small, not zero. The solver does not log why
L-BFGS-B stopped, so which stop rule ended each run is not known. Whether another
ansatz or optimiser would leave the plateau was not tested.

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/f13_gradient_at_random_start.svg"
       alt="Length of the energy gradient per molecule at the random start and at the stop, three seeds each, log scale" width="800">
  <figcaption>Figure 4. Length of the energy gradient per molecule on a logarithmic axis, three seeds each. Filled circles are measured at the random start, hollow circles at the stop. The filled circles rise with molecule size, so the starting gradient does not shrink. Hollow circles in the grey band are below what the finite-difference estimate can resolve.</figcaption>
</figure>

## Does the Hartree-Fock Start Help? { #hartree-fock-start-at-sto-3g }

Rarely at STO-3G. It reaches FCI in 1 of 18 runs, against 2 of 18 from a random
start, and the search it needed then cost more time than the VQE it saved.

!!! note "Pre-optimisation"
    A Hartree-Fock start needs starting angles at which the circuit prepares the
    HF state. The pipeline found them with a classical search before the VQE (see
    [Hartree-Fock Initialisation](vqe-algorithm.md#hartree-fock-initialization)).
    That search is the pre-optimisation, and its time counts in the wall time.
    Since version 3.5.0 the angles are worked out directly, in well under a second.

| Start (analytic lane, 18 runs) | HF plateau | Reached FCI | Wrong sector | Elsewhere |
|--------------------------------|------------|-------------|--------------|-----------|
| Random | 9 | 2 | 3 | 4 |
| Hartree-Fock | 14 | 1 | 1 | 2 |

- **It starts on the plateau and mostly stays.** The pre-optimised angles
  reproduce the HF state with fidelity 0.990550 to 1.000000. L-BFGS-B stops after
  3 to 5 evaluations at the HF energy in 7 of the 9 H\(_2\), HeH\(^+\) and LiH
  cells, as in [The Stall at 2 Repetitions](vqe-algorithm.md#the-stall-at-2-repetitions).
- **It fixes the stops above the plateau.** BeH\(_2\) seed 2, H\(_2\)O seed 1 and
  NH\(_3\) seed 2 move onto it, and so do two of the three HeH\(^+\) wrong-sector
  stops.
- **It breaks two runs.** H\(_2\) seed 3 reached FCI from a random start but stays
  on the plateau. H\(_2\)O seed 2 stops 1.60 mHa above HF, just outside the cut.
- **Evaluations drop 1.3 to 12x, wall time rises.** NH\(_3\) seed 1 falls from 91
  to 22 evaluations. The pre-optimisation takes 782-872 s per NH\(_3\) cell,
  against 62-71 s of VQE, and 71.7 of the phase's 78.4 minutes.

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/f08_hf_start_vs_random_start.svg"
       alt="BeH2 energy above FCI per evaluation for random and Hartree-Fock starts, and wall time with pre-optimisation" width="800">
  <figcaption>Figure 5. a) BeH2 on the analytic lane: energy above FCI after each evaluation, logarithmic axis, three seeds per start. The dashed line is the HF energy. Random starts (grey) descend over tens of evaluations. The HF start (purple) begins on the line. Its second evaluation, the first trial step of the optimiser, jumps up, and then it settles back on the line. b) Mean wall time per run. The pale part of the lower bar is the pre-optimisation, which outweighs the VQE time it saves.</figcaption>
</figure>

## Do the Lanes Agree? { #reproducibility }

Yes, to within the spread between two identical runs of one lane, with one
exception.

!!! note "Rerun noise floor"
    The noise floor is how far apart two identical runs of one lane end. In an
    earlier convergence run of this campaign (version 2.4.0, 2026-10-15 and 16)
    a first attempt and its retry differed by up to about 3.5e-4 Ha. A difference
    between lanes below this says nothing about the hardware.

Two runs of the same lane agree exactly for the first (parameters + 1)
evaluations. At the start of step 2 they differ by 2.3e-8 Ha (H\(_2\)) to 6.9e-6 Ha
(NH\(_3\)), as much as CPU-Aer differs from GPU1. At STO-3G the first evaluation is
identical on all 120 Aer-to-Aer cross-lane pairs checked.

Largest energy difference between lanes at the end of the run to convergence,
same seed, total energy in Ha:

| Molecule | GPU1 vs CPU-Aer | GPU2 vs CPU-Aer | Analytic vs CPU-Aer |
|----------|-----------------|-----------------|---------------------|
| H\(_2\) | 1.5e-07 | 1.3e-07 | 2.1e-07 |
| HeH\(^+\) | 2.3e-07 | 2.3e-07 | 1.2e-07 |
| LiH | 8.5e-06 | 2.7e-05 | 2.8e-05 |
| BeH\(_2\) | 4.5e-06 | 5.8e-05 | 7.9e-05 |
| H\(_2\)O | 6.3e-05 | 4.0e-05 | 2.1e-03 |
| NH\(_3\) | 1.4e-04 | 6.8e-05 | 9.4e-05 |

The one large value is H\(_2\)O seed 3, where the analytic lane stopped 2.48 mHa
above HF and CPU-Aer 0.40 mHa above HF. That is a different stop, not noise.
Without that cell every lane agrees with every other to 1.4e-4 Ha or better,
inside the noise floor.

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/f09_reproducibility.svg"
       alt="Energy difference from CPU-Aer per molecule for each lane, at the start of step 2 and at convergence, log scale, with the spread between identical reruns as a grey band" width="800">
  <figcaption>Figure 6. Energy difference from CPU-Aer per molecule on a logarithmic axis: lower means closer agreement. a) At the start of the second optimiser step, a GPU lane (square) differs from CPU-Aer about as much as a second CPU-Aer run does (hollow circle). b) At the end of the run to convergence, largest difference over three seeds. The grey band is the spread between identical reruns. The one point above it is the H2O run that stopped elsewhere.</figcaption>
</figure>

## At 20 Qubits

H\(_2\) in cc-pVDZ (20 qubits, 120 parameters) was run for speed and to
convergence from both starts. Throughput, convergence, the cost of the
pre-optimisation and the trapped runs are on
[Benchmarking at 20 Qubits](benchmarking-20-qubits.md).

## What This Changes in the Thesis Results { #what-this-changes-in-the-thesis-results }

The thesis runs used EfficientSU2 with 3 repetitions (32 parameters for H\(_2\),
96 for LiH, 112 for BeH\(_2\) and H\(_2\)O, 128 for NH\(_3\), 160 at 20 qubits), the
rerun 2. They also differed in estimator, seeding and stop. The thesis sampled the
energy with shots (1,024 by that version's default; the logs do not record it),
seeded no run, and ended every finished run on the evaluation cap with
"convergence not achieved". Its timings are quotients of log timestamps - first
to last evaluation line of a container log, divided by the number of lines - not
stored run records. The host had the same CPU model and cards as the rerun host.

| Thesis result | Rerun result | Verdict |
|---------------|--------------|---------|
| [GPU speedup 1.81x and 1.74x at STO-3G](benchmarking-archive.md#gpu-speedup-at-sto-3g) | [Speed per evaluation](#speed-per-evaluation) | Corrected: the thesis mean mixed six CPU runs with nine GPU runs |
| [GPU speedup per molecule: 1.3-1.4x for H\(_2\)O and NH\(_3\), 1.5-1.6x for LiH, 1.8-2.1x for BeH\(_2\)](benchmarking-archive.md#gpu-speedup-at-sto-3g) | [Speed per evaluation](#speed-per-evaluation) | Corrected: the thesis logs reproduce the H\(_2\)O and NH\(_3\) ranges, but give about 0.96x for LiH and 1.35x for BeH\(_2\) |
| [No GPU gain at 4 qubits, crossover near LiH](benchmarking-archive.md#gpu-speedup-at-sto-3g) | [Speed per evaluation](#speed-per-evaluation) | Confirmed |
| [GPU gain grows with qubits and basis size](benchmarking-archive.md#gpu-speedup-at-sto-3g) | [Speed per evaluation](#speed-per-evaluation), [20 qubits](benchmarking-20-qubits.md#throughput) | Confirmed |
| [GTX 1060 with 6 GB the most efficient configuration](benchmarking-archive.md#conclusions-drawn-at-the-time) | [Idle cards](#speed-per-evaluation) | Confirmed on a quiet host. Peak card memory is a small part of 4 and 6 GB, so memory does not limit these runs |
| [cc-pVDZ speedup 4.08x and 3.53x](benchmarking-archive.md#cc-pvdz-results) | [Throughput at 20 qubits](benchmarking-20-qubits.md#throughput) | Confirmed: above 3x, and at least as large when compared like for like |
| [cc-pVDZ seconds per evaluation 206.19, 50.55 and 58.42](benchmarking-archive.md#cc-pvdz-results) | [Throughput at 20 qubits](benchmarking-20-qubits.md#throughput) | Not comparable in absolute terms (shots against exact energies); the ratio holds |
| [cc-pVDZ H\(_2\) never reached the ground state](benchmarking-archive.md#cc-pvdz-results) | [Convergence at 20 qubits](benchmarking-20-qubits.md#to-convergence-phases-c2-and-c2h) | Confirmed: no cell reaches FCI. The thesis logs end at 23.6 to 25.5 Ha electronic |
| [Random start the main cause of poor energies, and insufficient](benchmarking-archive.md#conclusions-drawn-at-the-time) | [HF start](#hartree-fock-start-at-sto-3g) | Corrected: random-start runs that converge stop on the same plateau as the HF start |
| [Best energies and "4-25 % errors"](benchmarking-archive.md#best-energies) | [Converged energies](#converged-energies) | Corrected: the thesis best energies are the lowest sampled value, electronic, compared with total reference energies |
| [Faster hardware reaches lower energy through more iterations](benchmarking-archive.md#conclusions-drawn-at-the-time) | [Do the lanes agree?](#reproducibility) | Refuted: the lanes stop at the same energy; the thesis energies were a sampled, unseeded walk |
| [All hardware reached similar energies, no accuracy lost on the GPU](benchmarking-archive.md#conclusions-drawn-at-the-time) | [Do the lanes agree?](#reproducibility) | Confirmed, but only by the rerun: the unseeded, sampled thesis runs could not test it. The lanes agree up to the noise floor |
| [Iteration counts and seconds per iteration](benchmarking-archive.md#molecules-and-iteration-counts) | [Steps to the stop](#steps-to-the-stop) | Not comparable: the thesis runs ended on a cap after 14 to 21 optimiser steps, not at convergence |

The rerun did not retest other optimisers or noisy runs (it used L-BFGS-B and
exact expectation values), the 6-31G basis, cc-pVDZ beyond H\(_2\), or the other
thesis molecules.

## Limits of the Current Results

- **One run per cell.** Repeatability rests on three seeds and the noise floor.
  The outcome cut-offs are a working rule.
- **Few distinct HF starts.** The pre-optimisation lands on the same parameters
  for different seeds, so the 18 HF cells have 13 distinct outcomes.
- **Missing GPU samples.** None exist for the quiet run and the first 82.6
  minutes of the three-lanes-at-once run.
- **20 qubits.** Its limits are [on the second page](benchmarking-20-qubits.md#limits-at-20-qubits).

## References

1. Tilly, J. et al. *The Variational Quantum Eigensolver: A review of methods and best practices.* Physics Reports 986, 1-128 (2022). [doi:10.1016/j.physrep.2022.08.003](https://doi.org/10.1016/j.physrep.2022.08.003)
2. McClean, J.R. et al. *Barren plateaus in quantum neural network training landscapes.* Nature Communications 9, 4812 (2018). [doi:10.1038/s41467-018-07090-4](https://doi.org/10.1038/s41467-018-07090-4)
3. SciPy documentation, [`minimize(method='L-BFGS-B')`](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html).
