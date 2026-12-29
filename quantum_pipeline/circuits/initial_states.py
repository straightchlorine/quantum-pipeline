"""Hartree-Fock start of the VQE circuits.

ExcitationPreserving takes the Hartree-Fock circuit as its initial_state;
EfficientSU2 and RealAmplitudes reach the same state through their angles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit.circuit import QuantumCircuit


@dataclass
class HFData:
    """Hartree-Fock data extracted from a PySCF electronic structure problem."""

    num_particles: tuple[int, int]
    num_spatial_orbitals: int
    reference_energy: float | None = None
    nuclear_repulsion_energy: float | None = None
    # Energy of the frozen core orbitals in Ha:
    # None - no core was frozen;
    # 0.0 - the molecule has no core orbital to freeze
    core_energy: float | None = None
    # Total energy in Ha of second-order perturbation theory (MP2), for comparison only.
    mp2_energy: float | None = None


def _occupied(hf_data: HFData) -> list[int]:
    """The qubits that are 1 in the HF state."""
    n = hf_data.num_spatial_orbitals
    up, down = hf_data.num_particles
    return [*range(up), *range(n, n + down)]


def build_hf_initial_state(hf_data: HFData) -> QuantumCircuit:
    """Circuit that prepares the HF state: the lowest orbitals of each spin are occupied.

    Under Jordan-Wigner an occupied orbital is a qubit in state 1; the spin-up orbitals come
    first, then the spin-down ones.
    """
    circuit = QuantumCircuit(2 * hf_data.num_spatial_orbitals)
    circuit.x(_occupied(hf_data))
    return circuit


def hf_angles(ansatz: QuantumCircuit, hf_data: HFData) -> np.ndarray:
    """Angles at which EfficientSU2 or RealAmplitudes prepares the HF state exactly.

    With the other angles at zero only the CX gates act, and they flip qubits. Undone from the HF
    state, last gate first, they give the qubits that have to be set before them. The first layer
    has one RY per qubit, and an angle of pi sets its qubit.
    """
    circuit = ansatz.decompose()
    ones = set(_occupied(hf_data))
    for gate in reversed(circuit.data):
        if gate.operation.name == 'cx':
            control, target = (circuit.find_bit(qubit).index for qubit in gate.qubits)
            if control in ones:
                ones ^= {target}

    angles = np.zeros(ansatz.num_parameters)
    angles[list(ones)] = np.pi
    return angles
