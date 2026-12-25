"""Tests for the Hartree-Fock start circuit."""

import pytest
from qiskit.quantum_info import Statevector

from quantum_pipeline.circuits import HFData, build_hf_initial_state
from quantum_pipeline.mappers import JordanWignerMapper


@pytest.mark.parametrize(
    ('num_particles', 'num_spatial_orbitals', 'occupied'),
    [
        # qubits 0..n-1 hold the spin-up orbitals, n..2n-1 the spin-down ones
        pytest.param((1, 1), 2, {0, 2}, id='H2'),
        pytest.param((2, 2), 6, {0, 1, 6, 7}, id='LiH'),
        pytest.param((2, 1), 3, {0, 1, 3}, id='open-shell'),
    ],
)
def test_lowest_orbitals_of_each_spin_are_occupied(num_particles, num_spatial_orbitals, occupied):
    hf_data = HFData(num_particles=num_particles, num_spatial_orbitals=num_spatial_orbitals)

    circuit = build_hf_initial_state(hf_data, JordanWignerMapper())

    assert circuit.num_qubits == 2 * num_spatial_orbitals
    # one basis state with probability 1; its bit string is read from the right
    ((bits, probability),) = Statevector(circuit).probabilities_dict().items()
    assert probability == pytest.approx(1.0)
    assert {q for q, bit in enumerate(reversed(bits)) if bit == '1'} == occupied
