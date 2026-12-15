---
title: "Variational Quantum Eigensolver"
description: "How VQE estimates molecular ground-state energies: ansatz choices, random versus Hartree-Fock initialisation, the optimiser loop and failure modes."
---

# Variational Quantum Eigensolver

The Variational Quantum Eigensolver (VQE) is a hybrid quantum-classical algorithm
that approximates the ground-state energy of any given Hamiltonian. Here, it is the electronic
Hamiltonian of a molecule at fixed nuclear positions.

Originally proposed by Peruzzo et al. (2014). For a thorough explanation,
see Tilly et al. (2022) and the [Qiskit VQE tutorial](https://quantum.cloud.ibm.com/docs/en/tutorials/spin-chain-vqe) (a spin chain, not a molecule).

## Algorithm Overview

The VQE algorithm operates as a loop between a quantum processor/simulator and
a classical optimizer:

1. **Initialization** - Select a molecule, basis set, and ansatz.
   Initialize the variational parameters \(\theta\).
    - \(\theta\) - the vector of the parameters the algorithm will run and optimize
        the quantum circuit on. Random and Hartree-Fock initialization supported.

2. **State vector preparation** - Execute the quantum circuit, with parameters \(\theta\).
    - This is a state vector, noted as \(\lvert \psi(\theta) \rangle\).
    - Referred to as an [ansatz](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/ansaetze-and-variational-forms) -
        an educated guess as to where the minimum the algorithm is seeking
        resides.

3. **Energy Measurement** - Evaluate the expectation value
\(\langle \psi(\theta) | \hat{H} | \psi(\theta) \rangle\).
    - This notation can be understood as follows:
        - *Starting with a parametrized state vector, apply the molecule's Hamiltonian
        operator to get a new vector. Then take the overlap of the original
        state with that new vector. The result is the state's average energy.*

        - *If the two point in the same direction (the new vector is the original scaled
        by a number), this state is an energy eigenstate, a state with definite
        energy. The algorithm seeks the lowest such energy - the ground state.*

    - Hamiltonian operator \(\hat{H}\) applies the Hamiltonian \(H\) on a state vector,
        returning another vector.

    - Hamiltonian is an energy blueprint of a molecule. For a given run it stays
        fixed. It is built from molecule and a given **basis set**.

    - Basis set is a *resolution* of that blueprint. It defines a *set* of *basic* building
        blocks (*functions*) that one can approximate the shape of the electron cloud with.

4. **Classical Optimization** - Feed the measured energy back to a classical optimizer, returning updated parameters \(\theta'\).

5. **Convergence Check** - Stop when the optimizer's own stopping criterion fires at the configured threshold (e.g., \(10^{-6}\)),
    or when the evaluation budget runs out. Otherwise return to step 2.

### Flowchart

```mermaid
flowchart TD
    A["Initialize parameters #952;"] --> B["Prepare the ansatz"]
    B --> C["Measure expectation value"]
    C --> D[Return energy to the optimizer]
    D --> E{Converged?}
    E -->|No| F["Update the parameters"]
    F --> B
    E -->|Yes| G["Report ground-state energy"]

    style A fill:#7986cb,color:#ffffff
    style G fill:#66bb6a,color:#ffffff
    style E fill:#ffb74d,color:#ffffff
```

## Ansatz Construction

The **ansatz** is the parameterised quantum circuit that prepares the trial
state. It needs enough freedom to reach the ground state while staying shallow
enough for today's noisy quantum computers.

!!! note "What a qubit stands for"
    In this pipeline a qubit stands for one orbital slot, which is either
    occupied by an electron or empty. This is called the Jordan-Wigner mapping.
    Each basis function gives two slots, one for spin up and one for spin down,
    so the qubit count grows with the molecule and with the basis set.

An ansatz is built from two kinds of layer:

- **Rotation layer** - turns each qubit by an angle. Every angle is one entry of
  \(\theta\), so these are the numbers the optimiser changes.
- **Entangling layer** - gates between qubits, so that the state of one depends
  on the others.

One rotation layer plus one entangling layer is a repetition. `--ansatz-reps`
sets how many are stacked, and one last rotation layer closes the circuit. It
is the main depth knob.

Depth can be thought of as a schedule:

- Ten operations on ten different qubits at once have depth 1.
- Ten operations on one qubit, each waiting for the previous one, have depth 10.

Deeper circuits apply more gates in sequence. Each gate adds a little noise, so
current hardware, which Preskill (2018) calls NISQ (noisy intermediate-scale
quantum), favours shallow circuits. IBM Quantum Learning's
[Bits, gates, and circuits](https://quantum.cloud.ibm.com/learning/en/courses/utility-scale-quantum-computing/bits-gates-and-circuits)
covers the basics.

Three ansatze are available from Qiskit's circuit library and selected with
`--ansatz` (default `EfficientSU2`). With \(n\) qubits and \(r\) repetitions:

| | [EfficientSU2](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.EfficientSU2) (default) | [RealAmplitudes](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RealAmplitudes) | [ExcitationPreserving](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.ExcitationPreserving) |
|---|---|---|---|
| Rotation gates | [\(R_Y\)](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RYGate) and [\(R_Z\)](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RZGate) on every qubit | \(R_Y\) only | \(R_Z\) only |
| Entangling gates | [CNOTs](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CXGate) (controlled-NOT) down a chain of neighbours, Qiskit's reverse-linear pattern; fixed | The same CNOT chain; fixed | [\(XX+YY\)](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.XXPlusYYGate) between every pair of qubits (all-to-all); each carries an angle |
| Parameters | \(2n(r+1)\) | \(n(r+1)\) | \(n(r+1) + r\,n(n-1)/2\) |
| Keeps the electron count? | No (see [Failure Modes](#failure-modes)) | No (see [Failure Modes](#failure-modes)) | Yes, by design |
| Starting state | All-zero | All-zero | Hartree-Fock state, prepended by the pipeline |

!!! note "Hartree-Fock, FCI and correlation energy"
    According to Szabo & Ostlund (1996), Hartree-Fock (HF) is the answer of a
    classical method in which each electron feels only the average of the
    others, and full configuration interaction (FCI) is the exact answer within
    the chosen basis set. They define the correlation energy as the gap between
    the Hartree-Fock energy and the exact one. On these pages it means that gap
    within one basis set, from HF to FCI. It is what VQE is meant to recover: a
    run that ends at the HF energy has recovered none of it.

### EfficientSU2 (Default)

- **Why the default** - it is the most-tested option. It is built from \(R_Y\)
  and \(R_Z\) rotations on every qubit, and its depth grows in step with the
  qubit count and the repetitions.
- **What it costs** - nothing in it keeps the electron count fixed, so runs can
  end in states with the wrong number of electrons (see
  [Failure Modes](#failure-modes)). Its Hartree-Fock start also stalls in some
  runs at the default 2 repetitions (see
  [The Stall at 2 Repetitions](#the-stall-at-2-repetitions)).

`RealAmplitudes` is the same circuit with \(R_Y\) rotations only. As its name
says, the amplitudes of the state it makes stay real, and it has half the
parameters.

!!! note "Particle-number sector"
    A particle-number sector is the set of states with one fixed number of
    electrons. VQE rests on the variational principle (Tilly et al. 2022): no
    state with the molecule's own number of electrons has an energy below the
    ground state, so a lower measured energy is a closer answer. A state with a
    different number of electrons is outside that rule, which is why an energy
    below FCI counts as a fault.

### ExcitationPreserving

As its name says, it preserves the number of excitations - here, electrons. Its
\(XX+YY\) gates only move an electron between the two qubits they touch. The
pipeline does the rest automatically:

- **The electron count holds** - the circuit stays in one sector, so it cannot
  reach states with the wrong number of electrons.
- **It needs the right start** - since the count never changes, the pipeline
  prepends the Hartree-Fock state, which puts the electrons in the lowest
  orbitals. Without Hartree-Fock data the run fails rather than falling back.
- **All-to-all coupling** - the pipeline couples every pair of qubits. Its
  reasoning is that with neighbours only, the circuit could not do better than
  the Hartree-Fock state.

It has not been benchmarked across the molecule set. The pipeline has built the
circuit this way since version 2.1.0, so earlier results, such as the v2.0.0
verification in the [changelog](../changelog.md#200), say nothing about the ansatz.

### UCCSD (Not Implemented)

Tilly et al. (2022) describe the Unitary Coupled Cluster Singles and Doubles
ansatz as applying single and double excitations (moving one or two electrons to
empty orbitals) to the Hartree-Fock reference. The pipeline does not implement
it: that review reports UCC circuits as far deeper than hardware-efficient ones,
the family `EfficientSU2` belongs to.

## Parameter Initialisation

A local optimiser stops at the nearest minimum it reaches from its starting
point, and that need not be the lowest one. The starting angles \(\theta_0\)
therefore matter.

`--init-strategy` (default `random`) picks the start:

| Ansatz | `random` | `hf` |
|--------|----------|------|
| EfficientSU2, RealAmplitudes | Every angle uniform over \([0, 2\pi)\) | Angles found by a short classical search, so that the circuit outputs the Hartree-Fock state |
| ExcitationPreserving | Hartree-Fock state plus a wide random nudge | Hartree-Fock state plus a narrow random nudge |

The pipeline adds the nudge because zero angles give exactly the Hartree-Fock
state, and its reasoning is that an optimiser started exactly there has no
slope to follow. Both nudges keep the circuit in the right electron-number
sector. Their sizes are in
[Configuration](../usage/configuration.md#-init-strategy). For H\(_2\) at STO-3G
the random start of `ExcitationPreserving` at the default 2 repetitions sits
0.647 Ha above the Hartree-Fock energy without `--seed`, and between 0.09 and
0.85 Ha for seeds 1 to 3.

A random start is simple but rarely exact. In the October 2026 rerun most of
those runs stopped on the Hartree-Fock plateau; the outcomes are in
[Benchmarking](benchmarking.md#converged-energies).

### Hartree-Fock Initialisation { #hartree-fock-initialization }

Added in v1.4.0 and refined in v2.0.0, `--init-strategy hf` starts VQE from the
classical Hartree-Fock solution instead of a random point.

#### How It Works

A short classical search looks for angles at which the ansatz itself prepares
the Hartree-Fock state. It maximises the fidelity, which measures how closely
two states match (1 means identical). The number of attempts, their length and
the fidelity at which the search stops are listed in
[Configuration](../usage/configuration.md#-init-strategy).

#### Why Not Prepend the Circuit

The first attempt, in v1.4.0, put the Hartree-Fock circuit in front of
`EfficientSU2` and set every angle to zero. It did not work. At zero angles the
rotations do nothing, but the CNOT gates still act and change the Hartree-Fock
state (see the [changelog](../changelog.md#140)). The search above finds angles
where the ansatz itself produces it.

#### The Stall at 2 Repetitions

- **What happens** - the search reproduces Hartree-Fock, so the optimiser starts
  on the best classical answer. With `EfficientSU2` at the default 2
  repetitions, the energy there barely changes when the angles move. A gradient
  optimiser such as L-BFGS-B sees a slope below its tolerance, declares
  convergence and returns the Hartree-Fock energy as the result.
- **Why it goes unnoticed** - the run finishes without an error. Only the energy
  is too high.
- **Spotting it** - a stalled run ends at the molecule's Hartree-Fock energy, in
  the [reference table](benchmarking.md#molecules-and-reference-energies). A run
  that escapes ends near FCI. The measured stall rates are in the table below.
- **Remedies** - raise the repetitions with `--ansatz-reps 3`, switch to
  `--ansatz ExcitationPreserving`, or change `--seed`. More repetitions make a
  stall rarer but do not rule it out.

The rates below are for H\(_2\) at STO-3G with `--init-strategy hf` and
`EfficientSU2`, on the analytic path with L-BFGS-B, up to 200 evaluations and
seeds 0-9, measured in December 2026. The seeds that did not stall reached FCI.
An earlier measurement in October 2026 gave 5 and 1.

| Repetitions | Seeds that stalled at the Hartree-Fock energy |
|-------------|-----------------------------------------------|
| 2 (default) | 7 of 10 |
| 3 | 2 of 10 |

**Limits.** The search covers `EfficientSU2` and `RealAmplitudes`. It falls back
to random initialisation, with a warning, only when no Hartree-Fock data is
available. It also costs time, and the fidelity it reaches degrades with system
size. The measured values are in
[Benchmarking](benchmarking.md#hartree-fock-start-at-sto-3g) and, at 20 qubits,
[Benchmarking at 20 Qubits](benchmarking-20-qubits.md#time-and-the-cost-of-the-pre-optimisation).

## Failure Modes

VQE can miss the ground state for three reasons that matter in this pipeline.

- **Local minima** - the optimiser stops at the nearest minimum it reaches, as
  described under [Parameter Initialisation](#parameter-initialisation). Where
  the runs stopped is in
  [Benchmarking](benchmarking.md#why-runs-stop-on-the-plateau).
- **Wrong particle-number sector** - `EfficientSU2` and `RealAmplitudes` have
  nothing that keeps the electron count fixed. In the October 2026 rerun the
  HeH\(^+\) runs ended below the exact energy, which is a fault, not a success;
  see [Converged Energies](benchmarking.md#converged-energies).
- **Barren plateaus** - according to McClean et al. (2018), for a wide class of
  random circuits the gradient becomes exponentially small as the number of
  qubits grows, so the optimiser gets no direction. The October 2026 rerun found
  none at 4 to 16 qubits with 2 repetitions; see
  [Benchmarking](benchmarking.md#why-runs-stop-on-the-plateau). Stopping on the
  Hartree-Fock energy is a different failure, covered there too.

Measured outcomes are in [Benchmarking Results](benchmarking.md).

## Next Steps

The flags are in [Configuration](../usage/configuration.md), and the optimisers
in [Optimizers](../usage/optimizers.md). How the gradient is computed is
described in [Analytic Gradient Path](analytic-gradient.md). For practical
guidance on running VQE simulations, see the
[Quick Start](../getting-started/quick-start.md) and
[Examples](../usage/examples.md).

## References

1. Peruzzo, A. et al. *A variational eigenvalue solver on a photonic quantum processor.* Nature Communications 5, 4213 (2014). [doi:10.1038/ncomms5213](https://doi.org/10.1038/ncomms5213)
2. Tilly, J. et al. *The Variational Quantum Eigensolver: A review of methods and best practices.* Physics Reports 986, 1-128 (2022). [doi:10.1016/j.physrep.2022.08.003](https://doi.org/10.1016/j.physrep.2022.08.003)
3. Preskill, J. *Quantum Computing in the NISQ era and beyond.* Quantum 2, 79 (2018). [doi:10.22331/q-2018-08-06-79](https://doi.org/10.22331/q-2018-08-06-79)
4. Szabo, A. & Ostlund, N.S. *Modern Quantum Chemistry: Introduction to Advanced Electronic Structure Theory.* Dover Publications (1996). ISBN 978-0-486-69186-2
5. McClean, J.R. et al. *Barren plateaus in quantum neural network training landscapes.* Nature Communications 9, 4812 (2018). [doi:10.1038/s41467-018-07090-4](https://doi.org/10.1038/s41467-018-07090-4)
