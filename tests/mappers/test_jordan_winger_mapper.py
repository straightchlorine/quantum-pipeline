"""The mapped Hamiltonian against PySCF's own exact solver, on real molecules."""

import numpy as np
import pytest
from pyscf import fci
from qiskit.quantum_info import SparsePauliOp

from quantum_pipeline.drivers.hartree_fock import ElectronicIntegrals
from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.structures.molecule import MoleculeInfo

H2 = MoleculeInfo(['H', 'H'], [[0, 0, 0], [0, 0, 0.7414]])
H3_CATION = MoleculeInfo(['H', 'H', 'H'], [[0, 0, 0], [0, 0, 0.87], [0, 0.7534, 0.435]], charge=1)
LIH = MoleculeInfo(['Li', 'H'], [[0, 0, 0], [0, 0, 1.5949]])
OH_ANION = MoleculeInfo(['O', 'H'], [[0, 0, 0], [0, 0, 0.9643]], charge=-1)
OH_RADICAL = MoleculeInfo(['O', 'H'], [[0, 0, 0], [0, 0, 0.9697]], multiplicity=2)


def _integrals(molecule):
    return VQERunner('x.json', freeze_core=True).provide_hamiltonian(molecule)


@pytest.mark.parametrize(
    'molecule',
    [H2, H3_CATION, LIH, OH_ANION, OH_RADICAL],
    ids=['H2', 'H3+', 'LiH', 'OH-', 'OH'],
)
def test_lowest_energies_equal_full_ci(molecule):
    """PySCF never sees our operator: it solves the same integrals its own way."""
    integrals, hf_data = _integrals(molecule)
    n, (up, down) = hf_data.num_spatial_orbitals, hf_data.num_particles
    exact, _ = fci.direct_spin1.kernel(*integrals, n, (up, down), nroots=3, conv_tol=1e-12)

    matrix = JordanWignerMapper().map(integrals).to_matrix(sparse=True)
    states = np.arange(4**n)
    in_sector = (np.bitwise_count(states % 2**n) == up) & (np.bitwise_count(states >> n) == down)
    block = matrix[in_sector][:, in_sector].toarray()

    np.testing.assert_allclose(np.linalg.eigvalsh(block)[:3], exact, atol=1e-9)


def test_h2_operator_has_the_textbook_form():
    """15 terms on 4 qubits, with one coefficient for all four double-excitation terms."""
    operator = JordanWignerMapper().map(_integrals(H2)[0])
    terms = dict(operator.to_list())

    assert len(terms) == 15
    assert operator.paulis.to_labels() == operator.sort().paulis.to_labels()
    assert [terms[label] for label in ('XXXX', 'XXYY', 'YYXX', 'YYYY')] == pytest.approx(
        [0.0453222] * 4, abs=1e-6
    )
    assert not operator.coeffs.imag.any()


def test_rounding_noise_adds_no_terms():
    """Integrals that symmetry makes zero come out of PySCF as about 1e-9."""
    integrals, _ = _integrals(H2)
    noisy = ElectronicIntegrals(
        integrals.one_body + 5e-9 * (integrals.one_body == 0), integrals[1]
    )
    noisy.two_body[np.abs(noisy.two_body) < 1e-12] = 5e-9

    assert len(JordanWignerMapper().map(noisy)) == 15


def test_one_orbital_with_one_electron():
    """h = -1 Ha per electron: H = -1 (n_up + n_down)."""
    integrals = ElectronicIntegrals(np.array([[-1.0]]), np.zeros((1, 1, 1, 1)))

    expected = SparsePauliOp(['II', 'IZ', 'ZI'], [-1.0, 0.5, 0.5])
    assert JordanWignerMapper().map(integrals).equiv(expected)
