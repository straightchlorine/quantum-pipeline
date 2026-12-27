"""Hartree-Fock settings that decide which molecule PySCF really solves."""

import pytest

from quantum_pipeline.drivers.hartree_fock import count_core_orbitals, run_hartree_fock
from quantum_pipeline.structures.molecule import MoleculeInfo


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
