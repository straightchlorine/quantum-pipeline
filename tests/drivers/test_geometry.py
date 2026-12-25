from dataclasses import replace

import numpy as np
import pytest
from qiskit_nature.second_q.drivers.pyscfd.pyscfdriver import PySCFDriver
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo

from quantum_pipeline.drivers.geometry import center_of_mass, scale_geometry

H2O = MoleculeInfo(
    symbols=['O', 'H', 'H'],
    coords=[(0.0, 0.0, 0.0), (0.0, 0.757684, 0.586895), (0.0, -0.757684, 0.586895)],
    masses=[15.999, 1.008, 1.008],
)


def _distances(molecule):
    coords = np.asarray(molecule.coords, dtype=float)
    return np.array(
        [
            np.linalg.norm(coords[i] - coords[j])
            for i in range(len(coords))
            for j in range(i + 1, len(coords))
        ]
    )


def test_scale_one_returns_the_same_object():
    assert scale_geometry(H2O, 1.0) is H2O


@pytest.mark.parametrize('scale', [0.0, -1.25])
def test_rejects_non_positive_scale(scale):
    with pytest.raises(ValueError, match='must be positive'):
        scale_geometry(H2O, scale)


@pytest.mark.parametrize('scale', [1.25, 1.5])
def test_every_pairwise_distance_is_multiplied_by_the_scale(scale):
    ratio = _distances(scale_geometry(H2O, scale)) / _distances(H2O)
    assert np.allclose(ratio, scale, rtol=1e-12, atol=0.0)


def _angle_at_atom_zero(molecule):
    c = np.asarray(molecule.coords, dtype=float)
    v1, v2 = c[1] - c[0], c[2] - c[0]
    return float(np.degrees(np.arccos((v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))))


def test_bond_angle_is_preserved():
    # Dilation is a similarity transform: the angle must survive to rounding, not to 1e-4, and
    # the shipped H2O geometry is itself 6.2e-5 degrees off the literature literal.
    assert _angle_at_atom_zero(scale_geometry(H2O, 1.5)) == pytest.approx(
        _angle_at_atom_zero(H2O), abs=1e-9
    )


def test_atoms_move_away_from_the_centre_of_mass():
    # distances alone would not notice a mirrored molecule
    h2 = MoleculeInfo(symbols=['H', 'H'], coords=[(0, 0, 0), (0, 0, 0.7)], masses=[1.0, 1.0])
    assert np.allclose(scale_geometry(h2, 1.5).coords, [(0, 0, -0.175), (0, 0, 0.875)])


def test_center_of_mass_is_invariant():
    assert np.allclose(center_of_mass(scale_geometry(H2O, 1.5)), center_of_mass(H2O), atol=1e-12)


def test_input_molecule_is_not_mutated():
    before = [tuple(c) for c in H2O.coords]
    scale_geometry(H2O, 1.25)
    assert [tuple(c) for c in H2O.coords] == before


def test_masses_fall_back_to_the_standard_table():
    massless = MoleculeInfo(symbols=H2O.symbols, coords=H2O.coords)
    assert np.allclose(center_of_mass(massless), center_of_mass(H2O), atol=1e-12)


def test_mass_count_mismatch_raises():
    broken = MoleculeInfo(symbols=['H', 'H'], coords=H2O.coords[:2], masses=[1.008])
    with pytest.raises(ValueError, match='coordinates but'):
        center_of_mass(broken)


def test_homonuclear_center_of_mass_is_the_midpoint():
    h2 = MoleculeInfo(symbols=['H', 'H'], coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.7414)])
    assert np.allclose(center_of_mass(h2), [0.0, 0.0, 0.3707], atol=1e-12)


def test_scaled_coords_are_json_lists_of_floats():
    # The Avro writer rejects tuples and numpy scalars; the loader ships lists of floats.
    coords = scale_geometry(H2O, 1.25).coords
    assert all(type(row) is list and all(type(v) is float for v in row) for row in coords)


@pytest.mark.parametrize('scale', [1.25, 1.5])
def test_nuclear_repulsion_scales_as_one_over_the_factor(scale):
    # Isotropic dilation multiplies every 1/r_ij by exactly 1/scale; this is the cheapest
    # end-to-end proof that the dilation reached PySCF unmangled.
    base = PySCFDriver.from_molecule(H2O, basis='sto3g').run().nuclear_repulsion_energy
    dilated = (
        PySCFDriver.from_molecule(scale_geometry(H2O, scale), basis='sto3g')
        .run()
        .nuclear_repulsion_energy
    )
    assert dilated == pytest.approx(base / scale, rel=1e-12)


def test_energy_does_not_depend_on_the_dilation_centre():
    # Pins the rationale for choosing the centre of mass: it is a free choice, because the
    # alternatives differ by a rigid translation.
    about_com = scale_geometry(H2O, 1.25)
    about_origin = replace(H2O, coords=[(1.25 * x, 1.25 * y, 1.25 * z) for x, y, z in H2O.coords])
    energies = [
        PySCFDriver.from_molecule(m, basis='sto3g').run().reference_energy
        for m in (about_com, about_origin)
    ]
    assert energies[0] == pytest.approx(energies[1], abs=1e-10)
