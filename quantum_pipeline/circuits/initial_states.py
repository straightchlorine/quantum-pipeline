"""
initial_states.py

Hartree-Fock initial state preparation for VQE ansatz.

ExcitationPreserving takes the circuit as its initial_state; for EfficientSU2 and
RealAmplitudes it is the target state of the Hartree-Fock parameter search.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def build_hf_initial_state(hf_data: HFData) -> QuantumCircuit:
    """Circuit that prepares the HF state: the lowest orbitals of each spin are occupied.

    Under Jordan-Wigner an occupied orbital is a qubit in state 1; the spin-up orbitals come
    first, then the spin-down ones.
    """
    n = hf_data.num_spatial_orbitals
    up, down = hf_data.num_particles

    circuit = QuantumCircuit(2 * n)
    circuit.x([*range(up), *range(n, n + down)])
    return circuit
