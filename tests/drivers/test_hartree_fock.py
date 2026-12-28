"""Hartree-Fock settings that decide which molecule PySCF really solves."""

from dataclasses import replace

import numpy as np
import pytest
from pyscf import fci

from quantum_pipeline.drivers import hartree_fock
from quantum_pipeline.drivers.hartree_fock import (
    count_core_orbitals,
    exact_energy,
    mp2_energy,
    run_hartree_fock,
)
from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.structures.molecule import MoleculeInfo
from tests.molecules import H2, LIH, WATER


@pytest.mark.parametrize(
    ('last_with_the_smaller_core', 'first_with_the_larger_core', 'closed_shell_electrons'),
    [
        ('He', 'Li', 2),
        ('Ne', 'Na', 10),
        ('Ar', 'K', 18),
        ('Kr', 'Rb', 36),
        ('Xe', 'Cs', 54),
        ('Rn', 'Fr', 86),
    ],
)
def test_a_period_adds_the_shells_of_the_noble_gas_before_it(
    last_with_the_smaller_core, first_with_the_larger_core, closed_shell_electrons
):
    core = closed_shell_electrons // 2

    assert count_core_orbitals([first_with_the_larger_core]) == core
    assert count_core_orbitals([last_with_the_smaller_core]) < core


def test_core_orbitals_add_up_over_the_atoms():
    assert count_core_orbitals(['Na', 'Cl', 'O', 'H']) == 5 + 5 + 1


def test_bohr_and_angstrom_give_the_same_molecule():
    bohr = MoleculeInfo(['H', 'H'], [[0, 0, 0], [0, 0, 0.7414 / 0.529177210903]], units='Bohr')

    energies = [run_hartree_fock(m, 'sto3g').e_tot for m in (H2, bohr)]

    assert energies == pytest.approx([-1.1166844] * 2, abs=1e-6)


def test_an_atom_without_a_position_is_an_error():
    """Dropping the atom would give the energy of another molecule."""
    with pytest.raises(ValueError, match='shorter'):
        run_hartree_fock(MoleculeInfo(['H', 'H', 'He'], [[0, 0, 0], [0, 0, 0.74]]), 'sto3g')


@pytest.mark.parametrize(
    ('charge', 'multiplicity', 'electrons'),
    [(-1, 1, (5, 5)), (0, 2, (5, 4)), (1, 3, (5, 3))],
    ids=['anion', 'radical', 'triplet-cation'],
)
def test_charge_and_multiplicity_set_the_electrons(charge, multiplicity, electrons):
    oh = MoleculeInfo(['O', 'H'], [[0, 0, 0], [0, 0, 0.97]], multiplicity, charge)

    assert run_hartree_fock(oh, 'sto3g').mol.nelec == electrons


def test_unknown_unit_is_an_error():
    with pytest.raises(ValueError, match="units must be 'angstrom' or 'bohr', got 'nm'"):
        MoleculeInfo(['H'], [[0, 0, 0]], units='nm')


@pytest.mark.parametrize(
    ('num_core', 'expected'), [(0, -7.8748908), (1, -7.8746629)], ids=['all-electrons', 'frozen']
)
def test_mp2_energy_freezes_the_same_orbitals(num_core, expected):
    assert mp2_energy(run_hartree_fock(LIH, 'sto3g'), num_core) == pytest.approx(
        expected, abs=1e-6
    )


def _exact_total(molecule, **settings):
    runner = VQERunner('x.json', **settings)
    integrals, hf_data = runner.provide_hamiltonian(molecule)
    return runner._exact_total_energy(integrals, hf_data)


@pytest.mark.parametrize(
    ('freeze_core', 'expected'), [(False, -7.8824034), (True, -7.8821760)], ids=['full', 'frozen']
)
def test_exact_energy_belongs_to_the_orbitals_that_are_solved(freeze_core, expected):
    assert _exact_total(LIH, freeze_core=freeze_core) == pytest.approx(expected, abs=1e-6)


def test_exact_energy_of_two_separated_atoms_is_the_sum_of_the_atoms():
    """Hartree-Fock gets this wrong by 0.4 Ha, so it is a real test of the correlation part."""
    atom = MoleculeInfo(['H'], [[0, 0, 0]], multiplicity=2)
    apart = MoleculeInfo(['H', 'H'], [[0, 0, 0], [0, 0, 50.0]])

    assert _exact_total(apart) == pytest.approx(2 * _exact_total(atom), abs=1e-6)


def test_exact_energy_does_not_depend_on_the_requested_spin():
    """The circuit is free to reach the singlet of H2, so the triplet is no lower bound."""
    singlet, triplet = (replace(H2, multiplicity=m) for m in (1, 3))

    assert _exact_total(triplet) == pytest.approx(_exact_total(singlet), abs=1e-9)
    assert _exact_total(singlet) == pytest.approx(-1.1372702, abs=1e-6)


def test_exact_energy_is_the_lowest_state_of_a_stretched_molecule():
    """BH with one more electron, at 2.5 times its bond length: a solver asked for one state ends
    above the lowest one."""
    boron_hydride = MoleculeInfo(['B', 'H'], [[0, 0, 0], [0, 0, 2.5 * 1.2324]])
    electrons = 5
    integrals, _ = VQERunner('x.json', freeze_core=True).provide_hamiltonian(boron_hydride)

    matrix = JordanWignerMapper().map(integrals).to_matrix(sparse=True)
    states = np.arange(matrix.shape[0])
    in_sector = np.bitwise_count(states) == electrons
    lowest = np.linalg.eigvalsh(matrix[in_sector][:, in_sector].toarray())[0]

    assert exact_energy(integrals, electrons) == pytest.approx(lowest, abs=1e-8)


@pytest.fixture
def search(monkeypatch):
    """The iterative solver, which is otherwise only used above 16 qubits."""
    monkeypatch.setattr(hartree_fock, 'MAX_DIRECT_DETERMINANTS', 0)


def test_search_reaches_a_lowest_state_of_another_symmetry(search):
    """LiN at 1.3 Angstrom with one more electron. A search that starts from single determinants ends
    21 mHa too high. The value is from a full diagonalisation of the qubit Hamiltonian."""
    lithium_nitride = MoleculeInfo(['Li', 'N'], [[0, 0, 0], [0, 0, 1.3]])
    integrals, hf_data = VQERunner('x.json', freeze_core=True).provide_hamiltonian(lithium_nitride)
    electrons = sum(hf_data.num_particles) + 1

    assert exact_energy(integrals, electrons) == pytest.approx(-11.5594675, abs=1e-6)


@pytest.mark.parametrize(
    ('converged', 'expected'),
    [([True, False, False, False], -1.1372702), ([False, True, True, True], None)],
    ids=['only the lowest state', 'all but the lowest state'],
)
def test_search_needs_the_lowest_state_to_converge(search, monkeypatch, converged, expected):
    kernel = fci.direct_spin1.FCI.kernel

    def partly_converged(self, *args, **kwargs):
        found = kernel(self, *args, **kwargs)
        self.converged = np.array(converged)
        return found

    monkeypatch.setattr(fci.direct_spin1.FCI, 'kernel', partly_converged)

    assert _exact_total(H2) == (expected and pytest.approx(expected, abs=1e-6))


def test_no_exact_energy_for_a_problem_that_is_too_large():
    """Water in 6-31G: 10 electrons in 26 qubits, 1.7 million determinants."""
    assert _exact_total(WATER, basis_set='6-31g') is None
