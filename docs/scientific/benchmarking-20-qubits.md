---
title: "Benchmarking at 20 Qubits"
description: "H2 in cc-pVDZ at 20 qubits: GPU throughput, convergence from a random and a Hartree-Fock start, the cost of the pre-optimisation and the trapped runs."
---

# Benchmarking at 20 Qubits

At 20 qubits (H\(_2\) in cc-pVDZ) the GPU lanes were 3.53x and 3.06x faster per
evaluation than CPU-Aer. No run reached FCI: all stopped on the HF plateau, 34.7
mHa above FCI, or far above it, and the HF start needed 17.3% fewer evaluations.

The setup, reference energies and terms are on
[Benchmarking Results](benchmarking.md#how-it-was-measured). The comparison with
the thesis is in [What This Changes](benchmarking.md#what-this-changes-in-the-thesis-results).

## Throughput

The analytic path stops at 16 qubits, so the speed run used the three Aer lanes at
once, on one seed, for 1,000 evaluations.

| Lane | Seconds per evaluation | Speedup over CPU-Aer | Lane wall time |
|------|------------------------|----------------------|----------------|
| CPU-Aer | 9.10 | 1x | 152.1 min |
| GPU1 (GTX 1060) | 2.58 | **3.53x** | 43.2 min |
| GPU2 (GTX 1050 Ti) | 2.97 | **3.06x** | 49.8 min |

- **The CPU-Aer mean mixes two rates.** For the first 244 evaluations, while the
  GPU lanes ran, it took 12.20 s each. For the other 756, alone, it took 8.12 s.
  Against the 12.20 s rate the speedups would be about 4.7x and 4.1x.
- **Growth from 16 to 20 qubits.** From NH\(_3\) to H\(_2\) in cc-pVDZ, CPU-Aer
  takes 3.5x longer per evaluation (3.1x at its solo rate), GPU1 1.25x and GPU2
  1.42x, while the statevector grows 16x. The likely reason is spare capacity on
  the cards: peak memory was 87 MiB and 69 MiB, mean utilisation 17.2% and 27.7%.
  This compares two molecules at one seed, so whether the lead keeps growing with
  size was not tested.

The three lanes start from the same seed and parameters, yet report different
first electronic energies: 26.5821 Ha (CPU-Aer), 26.5903 Ha (GPU1) and 26.5781 Ha
(GPU2). The likely reason is the Hamiltonian, not the GPU. H\(_2\) in cc-pVDZ has
two pairs of degenerate molecular orbitals, and PySCF may pick a different mix
within a pair in each process. Each cell then builds an equivalent but different
qubit Hamiltonian with the same eigenvalues, so final energies and the FCI target
still compare across lanes. At STO-3G the first evaluation is identical across
lanes (see [Do the Lanes Agree?](benchmarking.md#reproducibility)).

## Convergence from a Random Start and a Hartree-Fock Start { #to-convergence-phases-c2-and-c2h }

The random start (phase C2) and the HF start (phase C2H) ran to the
\(10^{-6}\) stop on one code version, well under the cap of 24,000 evaluations.

!!! note "The lane named analytic"
    At 20 qubits, above the analytic path's 16-qubit limit, the CPU analytic lane
    used finite differences like the Aer lanes. The tables keep its name.

!!! note "Distinct start"
    Seeds that end on the same starting parameters count as one start. The three
    HF-start cells did, so their result rests on one start, not three.

Seconds per evaluation exclude the pre-optimisation, and total wall time
includes it. Above HF is measured from the HF energy, 34.70 mHa above FCI.
Trapped means stopped far above the HF plateau (see [Trapped Minima](#trapped-minima)).

| Cell | Start | Evaluations (steps) | Above HF (mHa) | Outcome | Total wall time (of which pre-optimisation) | Seconds per evaluation (mean) |
|------|-------|---------------------|----------------|---------|---------------------------------------------|-------------------------------|
| C2 analytic, seed 1 | random | 13,673 (113) | +1416.78 | trapped | 37 h 30 min | 9.87 |
| C2 analytic, seed 2 | random | 9,438 (78) | +0.01 | HF plateau | 23 h 13 min | 8.85 |
| C2 analytic, seed 3 | random | 10,164 (84) | +0.00 | HF plateau | 25 h 57 min | 9.19 |
| C2 GPU1, seed 1 | random | 11,979 (99) | +1416.76 | trapped | 8 h 26 min | 2.53 |
| C2 GPU2, seed 1 | random | 14,157 (117) | +862.15 | trapped | 11 h 27 min | 2.91 |
| C2H analytic, seed 1 | HF | 8,349 (69) | +0.02 | HF plateau | 27 h 10 min (7 h 04 min) | 8.66 |
| C2H analytic, seed 2 | HF | 7,744 (64) | +0.02 | HF plateau | 23 h 56 min (5 h 47 min) | 8.44 |
| C2H analytic, seed 3 | HF | 8,228 (68) | +0.02 | HF plateau | 25 h 16 min (6 h 02 min) | 8.41 |

No cell reached FCI. The five cells that were not trapped stopped 34.70 to 34.72
mHa above FCI, so VQE captured none of the correlation energy from either start.
From a random start 2 of 5 cells reached the plateau, or 2 of 3 seeds, because all
three seed-1 cells were trapped. The HF start reached it in 3 of 3 cells, from one
distinct start. Seed 1 failed on all three lanes that ran it, so the failure
followed the starting point, not the hardware.

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/c2_1_energy_vs_evaluations.svg"
       alt="Energy above FCI against evaluations for all eight C2 and C2H cells, log scale, and the first 2000 evaluations linear" width="800">
  <figcaption>Figure 1. Energy above FCI for the eight cells. Dashed lines start from random parameters, solid lines from the HF start; colour is the lane, and s1 to s3 are the seeds. Lines move in steps because the energy changes once per optimiser step of 121 evaluations. a) The whole run, logarithmic axis: five cells settle on the dashed HF plateau and the three seed-1 cells stay far above it. b) The first 2,000 evaluations, linear axis: the HF start begins close to the plateau.</figcaption>
</figure>

## Evaluations and Steps

Every evaluation count is an exact multiple of 121 (parameters + 1), which gives
the step counts above. The analytic path counts differently; see
[Two Ways to Get a Gradient](analytic-gradient.md#two-ways-to-get-a-gradient).
During development a 20-qubit run on that path passed 11 GiB of memory and was
killed; the rerun did not repeat it (see
[The 16-Qubit Limit](analytic-gradient.md#the-16-qubit-limit)).

| Start | Cells that reached the plateau | Evaluations | Mean |
|-------|--------------------------------|-------------|------|
| HF | 3 | 8,349, 7,744, 8,228 | 8,107 |
| Random | 2 | 9,438, 10,164 | 9,801 |

The HF start needs 17.3% fewer evaluations, resting on two random plateau cells
and one distinct HF start. Over the six pairings of an HF cell with a random
plateau cell it is 11.5% to 23.8%, and 17.9% and 19.0% at seeds 2 and 3.

## Time and the Cost of the Pre-Optimisation

These runs used a search for the Hartree-Fock start, which version 3.5.0 replaced by
an exact start that takes no time.

At 20 qubits the [pre-optimisation](benchmarking.md#hartree-fock-start-at-sto-3g)
never reached its target: it ran to its limit in every cell, with identical
output and fidelity 0.956212. The first evaluation of the HF start is 507 mHa
above the HF energy (-1.33530 Ha electronic): near the HF state, not on it.

Per cell, the two random plateau cells took 24.58 h of VQE (24.6 h in total). The
three HF-start cells took 19.16 h of VQE plus 6.29 h of pre-optimisation, 25.5 h in
total. The HF start saves 5.43 h of VQE but ends 0.87 h slower per cell.

C2 analytic seed 1 shared the host for its first 11.4 h. Timed at the 8.60 s
median of everything run alone, it would take about 32.7 h instead of 37.5 h.

The expected time to one HF-plateau result is a plateau cell plus \((1-p)/p\)
trapped cells, where \(p\) is the success share:

| Scenario | Success share | Random start | HF start | HF / random |
|----------|---------------|--------------|----------|-------------|
| Analytic lane, 2 of 3 distinct random starts | 0.67 | 43.3 h | 25.5 h | 0.59 |
| Same, trapped seed 1 re-timed alone | 0.67 | 40.9 h | 25.5 h | 0.62 |
| Trap rate of all 5 cells, CPU-lane times | 0.40 | 80.8 h | 25.5 h | 0.31 |
| Trap rate of all 5 cells, GPU-lane times included | 0.40 | 53.3 h | 25.5 h | 0.48 |

The HF start is slower per cell and wins on expected time only because random
starts got trapped. That rests on three random starts and one HF start. The GPU
lanes produced no plateau cell and the pre-optimisation ran on the CPU lane only,
so there is no GPU expectation.

<figure>
  <img src="https://qp-docs.codextechnologies.org/mkdocs/2026-10-rerun/c2_3_time_breakdown.svg"
       alt="Wall time per cell split into pre-optimisation and VQE, and expected time to one plateau result" width="800">
  <figcaption>Figure 2. a) Wall time of each cell in hours, with its outcome. The hatched part is the pre-optimisation of the HF start. b) Expected hours to one HF-plateau result, counting the trapped runs paid for on the way. The three upper bars are the random start under the first, third and fourth scenarios of the table above, and the last bar is the HF start. Grey bars take the trap rate from all five random cells.</figcaption>
</figure>

## Trapped Minima

The three trapped cells were compared by final energy and with an FCI scan.

- **Analytic lane and GPU1, seed 1.** Both stop at -0.42570 Ha electronic (1416.8
  mHa above HF), 2.0e-5 Ha apart: the same basin from the same start.
- **GPU2, seed 1.** It stops at -0.98032 Ha electronic (862.1 mHa above HF), in
  another basin 0.555 Ha away. The cost moves by 1.3e-5 to 4.6e-5 Ha over the last
  1,000 evaluations: flat, but still creeping.
- **FCI scan.** It covered all 121 sectors of the 20 spin orbitals, with the
  lowest 8 roots of each. No eigenvalue lies within 10 mHa of either trapped
  value. The nearest are 10.8 mHa and 15.1 mHa away.

Neither value matches an eigenstate in any sector, so unlike HeH\(^+\) these are
not wrong-sector states. The likely mechanism is a flat region where the gradient
is too small for L-BFGS-B to make progress.

## What the Pipeline's Own Score Says

The pipeline scores convergence only against the HF energy, so a plateau run
scores 99.8 to 100 out of 100 although it is 34.7 mHa above FCI. A score of 100
means as good as Hartree-Fock, not converged to the ground state.

## Limits at 20 Qubits

- **Short throughput run.** One seed, 1,000 evaluations: the best electronic
  energy fell from about 26.58 Ha to between +2.42 and +2.49 Ha.
- **Different Hamiltonians.** The three lanes optimised equivalent but different
  problems, so their trajectories do not compare point by point.
- **Interrupted runs.** Both convergence runs were stopped once and resumed, with a
  50.9 h gap in which nothing ran.
- **One molecule.** Only H\(_2\) ran at 20 qubits.
