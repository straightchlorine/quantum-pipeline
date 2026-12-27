"""Hartree-Fock settings that decide which molecule PySCF really solves."""

import pytest

from quantum_pipeline.drivers.hartree_fock import (
    count_core_orbitals,
    exact_energy,
    mp2_energy,
    run_hartree_fock,
)
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.structures.molecule import MoleculeInfo

LIH = MoleculeInfo(['Li', 'H'], [[0, 0, 0], [0, 0, 1.5949]])
WATER = MoleculeInfo(['O', 'H', 'H'], [[0, 0, 0], [0, 0.757, 0.586], [0, -0.757, 0.586]])


@pytest.mark.parametrize(
    ('symbols', 'expected'),
    [
        (['H', 'He'], 0),
        (['Li'], 1),
        (['Ne'], 1),
        (['Na'], 5),
        (['Cl', 'H'], 5),
        (['K'], 9),
        (['Br'], 9),
        (['I'], 18),
        (['O', 'O'], 2),
    ],
)
def test_core_is_the_closed_shells_below_the_valence_shell(symbols, expected):
    assert count_core_orbitals(symbols) == expected


def test_bohr_and_angstrom_give_the_same_molecule():
    angstrom = MoleculeInfo(['H', 'H'], [[0, 0, 0], [0, 0, 0.7414]])
    bohr = MoleculeInfo(['H', 'H'], [[0, 0, 0], [0, 0, 0.7414 / 0.529177210903]], units='Bohr')

    energies = [run_hartree_fock(m, 'sto3g').e_tot for m in (angstrom, bohr)]

    assert energies == pytest.approx([-1.1166844] * 2, abs=1e-6)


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
    singlet, triplet = (
        MoleculeInfo(['H', 'H'], [[0, 0, 0], [0, 0, 0.7414]], multiplicity=m) for m in (1, 3)
    )

    assert _exact_total(triplet) == pytest.approx(_exact_total(singlet), abs=1e-9)
    assert _exact_total(singlet) == pytest.approx(-1.1372702, abs=1e-6)


def test_no_exact_energy_for_a_problem_that_is_too_large():
    """Water in 6-31G: 10 electrons in 26 qubits, 1.7 million determinants."""
    integrals, hf_data = VQERunner('x.json', '6-31g').provide_hamiltonian(WATER)

    assert exact_energy(integrals, sum(hf_data.num_particles)) is None
