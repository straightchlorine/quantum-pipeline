---
title: "Basis Sets: STO-3G, 6-31G and cc-pVDZ"
description: "The three basis sets the pipeline accepts, what their names mean, how many qubits each needs for the benchmark molecules and which of them were benchmarked."
---

# Basis Sets

A basis set is the set of building blocks the electron cloud of a molecule is
described with (see [Algorithm Overview](vqe-algorithm.md#algorithm-overview)). A
bigger one describes the cloud more finely and needs more qubits.

<!-- TODO: once mathematical-foundations.md is reviewed, restore: [Mathematical Foundations](mathematical-foundations.md#from-basis-functions-to-qubits) covers that counting and what basis truncation costs in energy. -->

The pipeline accepts three basis sets with `--basis` (default `sto3g`) and rejects
any other name before a run starts. It hands the choice to
[PySCF](https://pyscf.org/user/gto.html), which computes the Hamiltonian, and
takes the Hartree-Fock data from it: the electron count, the orbital count, the
Hartree-Fock energy and the nuclear repulsion energy. With
[`--freeze-core`](../usage/configuration.md#-freeze-core) the counts cover only the
electrons and orbitals that are left. The data feeds the start
state of [ExcitationPreserving](vqe-algorithm.md#excitationpreserving), the
[Hartree-Fock start](vqe-algorithm.md#hartree-fock-initialization) and
[the pipeline's own score](benchmarking-20-qubits.md#what-the-pipelines-own-score-says).

<!-- TODO: restore ([Chemical accuracy](mathematical-foundations.md#chemical-accuracy)) -->

## What the Names Mean

| `--basis` | Name | What the name says |
|-----------|------|--------------------|
| `sto3g` | STO-3G | Each Slater-type orbital is approximated by three Gaussian functions. Introduced by Hehre, Stewart & Pople (1969) |
| `6-31g` | 6-31G | Six Gaussians for each core orbital; the valence orbitals are split into one of three Gaussians and one of a single Gaussian. Introduced by Hehre, Ditchfield & Pople (1972) |
| `cc-pvdz` | cc-pVDZ | Correlation-consistent polarised valence double-zeta. Introduced by Dunning (1989) |

## Qubits per Molecule and Basis Set

A qubit stands for one orbital slot and every basis function gives two, as the
note [What a qubit stands for](vqe-algorithm.md#ansatz-construction) explains. The
counts below are twice the number of basis functions PySCF returns, for the
geometries used in the benchmark.

| Molecule | `sto3g` | `6-31g` | `cc-pvdz` |
|----------|---------|---------|-----------|
| H\(_2\) | 4 | 8 | 20 |
| HeH\(^+\) | 4 | 8 | 20 |
| LiH | 12 | 22 | 38 |
| BeH\(_2\) | 14 | 26 | 48 |
| H\(_2\)O | 14 | 26 | 48 |
| NH\(_3\) | 16 | 30 | 58 |

Only some of these cells were run. The benchmark covers `sto3g` for all six
molecules and `cc-pvdz` for H\(_2\), with 20 qubits the largest size. The results
are in [Benchmarking Results](benchmarking.md#molecules-and-reference-energies)
and [Benchmarking at 20 Qubits](benchmarking-20-qubits.md).

The analytic gradient path stops at 16 qubits (see
[The 16-Qubit Limit](analytic-gradient.md#the-16-qubit-limit)). Above that, a
gradient optimiser uses finite differences on Aer.

## Which to Use

- **`sto3g`** - what the benchmark ran for every molecule, and the pipeline's
  default.
- **`cc-pvdz`** - benchmarked on H\(_2\) only. No run there reached FCI, from
  either start ([results](benchmarking-20-qubits.md#to-convergence-phases-c2-and-c2h)).
- **`6-31g`** - not part of the October 2026 rerun. Four single runs on H\(_2\)
  and HeH\(^+\) from the v2.0.0 verification are in the
  [changelog](../changelog.md#200).

## References

1. Hehre, W.J., Stewart, R.F. & Pople, J.A. *Self-Consistent Molecular-Orbital Methods. I. Use of Gaussian Expansions of Slater-Type Atomic Orbitals.* J. Chem. Phys. 51, 2657-2664 (1969). [doi:10.1063/1.1672392](https://doi.org/10.1063/1.1672392)
2. Hehre, W.J., Ditchfield, R. & Pople, J.A. *Self-Consistent Molecular Orbital Methods. XII. Further Extensions of Gaussian-Type Basis Sets for Use in Molecular Orbital Studies of Organic Molecules.* J. Chem. Phys. 56, 2257-2261 (1972). [doi:10.1063/1.1677527](https://doi.org/10.1063/1.1677527)
3. Dunning, T.H. *Gaussian basis sets for use in correlated molecular calculations. I. The atoms boron through neon and hydrogen.* J. Chem. Phys. 90, 1007-1023 (1989). [doi:10.1063/1.456153](https://doi.org/10.1063/1.456153)
