import json
from itertools import combinations

import numpy as np
import pytest
from pyscf.data.elements import MASSES, charge
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from qiskit_nature.units import DistanceUnit

from quantum_pipeline.drivers.molecule_loader import load_molecule

GRID = 'data/molecules.grid.json'
SPECIES = {'H2', 'H3+', 'LiH', 'BH', 'HF', 'OH-', 'BeH2', 'NH2-', 'H2O', 'NH3', 'BH3'}
ORBITALS = {'H': 1, 'Li': 5, 'Be': 5, 'B': 5, 'N': 5, 'O': 5, 'F': 5}
CORES = {'H': 0, 'Li': 1, 'Be': 1, 'B': 1, 'N': 1, 'O': 1, 'F': 1}
ANGLE_ROWS = {'BeH2', 'NH2-', 'H2O', 'NH3', 'BH3'}


def _entries():
    with open(GRID) as f:
        return json.load(f)


def _angle(a, b, c):
    v1, v2 = np.asarray(b) - a, np.asarray(c) - a
    return float(np.degrees(np.arccos(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))))


def test_file_has_the_eleven_screened_species():
    assert {e['name'] for e in _entries()} == SPECIES


def test_every_entry_loads_as_molecule_info():
    molecules = load_molecule(GRID)
    assert len(molecules) == 11
    assert all(isinstance(m, MoleculeInfo) and m.units == DistanceUnit.ANGSTROM for m in molecules)


def test_origin_convention_holds_per_row():
    for e in _entries():
        coords = np.asarray(e['coords'])
        if e['name'] == 'H3+':
            assert np.allclose(coords.mean(axis=0), 0.0, atol=1e-6)
            continue
        assert e['coords'][0] == [0.0, 0.0, 0.0]
        heaviest = max(e['symbols'], key=lambda s: MASSES[charge(s)])
        assert e['symbols'][0] == heaviest or e['name'] == 'H2'


def test_symmetry_equivalent_bond_lengths_agree():
    for e in _entries():
        c = np.asarray(e['coords'])
        if e['name'] == 'H3+':
            d = [np.linalg.norm(c[i] - c[j]) for i, j in combinations(range(3), 2)]
        else:
            d = [np.linalg.norm(c[i] - c[0]) for i in range(1, len(c))]
        assert max(d) - min(d) < 1e-5, e['name']


def test_equilibrium_bond_lengths_match_the_documented_values():
    for e in _entries():
        c = np.asarray(e['coords'])
        bond = np.linalg.norm(c[1] - c[2] if e['name'] == 'H3+' else c[1] - c[0])
        assert bond == pytest.approx(e['experimental_bond_length_angstrom'], abs=1e-6), e['name']
        assert e['reference']


def test_every_species_is_a_closed_shell_singlet():
    for e in _entries():
        electrons = sum(charge(s) for s in e['symbols']) - e['charge']
        assert e['multiplicity'] == 1 and electrons % 2 == 0, e['name']


def test_masses_match_the_standard_atomic_weight_table():
    for e in _entries():
        assert e['masses'] == [MASSES[charge(s)] for s in e['symbols']], e['name']


def test_expected_qubits_follows_the_frozen_core_counting_rule():
    for e in _entries():
        orbitals = sum(ORBITALS[s] for s in e['symbols'])
        cores = sum(CORES[s] for s in e['symbols'])
        assert e['expected_qubits'] == 2 * (orbitals - cores), e['name']


def test_qubit_convention_is_declared():
    assert {e['qubit_convention'] for e in _entries()} == {'frozen_core_jordan_wigner'}


def test_scales_are_the_three_stretch_factors():
    for e in _entries():
        assert e['scales'] and e['scales'] == sorted(e['scales']), e['name']
        assert set(e['scales']) <= {1.0, 1.25, 1.5}, e['name']


def test_equilibrium_angles_match_the_documented_values():
    for e in _entries():
        c = e['coords']
        if e['name'] == 'H3+':
            angles = [_angle(c[i], c[j], c[k]) for i, j, k in ((0, 1, 2), (1, 0, 2), (2, 0, 1))]
            assert angles == pytest.approx([60.0] * 3, abs=1e-4)
        elif e['name'] in ANGLE_ROWS:
            assert _angle(c[0], c[1], c[2]) == pytest.approx(e['bond_angle_degrees'], abs=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize('scale', [1.0, 1.25, 1.5])
def test_every_species_builds_a_hamiltonian_at_each_scale(scale):
    from qiskit_nature.second_q.drivers.pyscfd.pyscfdriver import PySCFDriver
    from qiskit_nature.second_q.mappers import JordanWignerMapper
    from qiskit_nature.second_q.transformers import FreezeCoreTransformer

    from quantum_pipeline.drivers.geometry import scale_geometry

    for entry, molecule in zip(_entries(), load_molecule(GRID), strict=True):
        driver = PySCFDriver.from_molecule(scale_geometry(molecule, scale), basis='sto3g')
        problem = FreezeCoreTransformer().transform(driver.run())
        assert driver._calc.converged, entry['name']
        qubits = JordanWignerMapper().map(problem.hamiltonian.second_q_op()).num_qubits
        assert qubits == entry['expected_qubits'], entry['name']
