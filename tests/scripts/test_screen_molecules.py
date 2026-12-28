"""The screening table, from a molecule file to the JSON rows."""

import json
from dataclasses import asdict

import pytest
import screen_molecules

from quantum_pipeline.drivers import hartree_fock
from quantum_pipeline.structures.molecule import MoleculeInfo
from tests.molecules import H2, H3_CATION, LIH, OH_ANION, WATER

HELIUM = MoleculeInfo(['He'], [[0, 0, 0]])


@pytest.fixture
def screen(tmp_path, monkeypatch):
    def rows(*entries, basis='sto3g'):
        (tmp_path / 'in.json').write_text(json.dumps(entries))
        arguments = (
            f'screen --file {tmp_path}/in.json --output {tmp_path}/out.json --basis {basis}'
        )
        monkeypatch.setattr('sys.argv', arguments.split())
        screen_molecules.main()
        return json.loads((tmp_path / 'out.json').read_text())

    return rows


def test_one_row_per_scale_with_the_energies_of_that_geometry(screen, capsys):
    near, far = screen({'name': 'H2', **asdict(H2), 'scales': [1.0, 1.5]})

    assert (near['geometry_scale'], near['qubits'], near['electrons']) == (1.0, 4, 2)
    assert near['hf_energy'] == pytest.approx(-1.1166844, abs=1e-6)
    assert near['exact_energy'] == pytest.approx(-1.1372702, abs=1e-6)
    assert near['correlation_energy'] == pytest.approx(0.0205858, abs=1e-6)
    # stretched, the two electrons are correlated more
    assert far['geometry_scale'] == 1.5
    assert far['correlation_energy'] == pytest.approx(0.0436654, abs=1e-6)

    printed = capsys.readouterr().out.splitlines()[1].split()
    assert printed == ['H2', '1.00', '4', '-1.137270', '0.020586', '+0.5986']


@pytest.mark.parametrize(
    ('name', 'molecule', 'exact', 'gap'),
    [
        # better off with one electron more
        ('H3+', H3_CATION, -1.2612579, -0.0333348),
        # better off with one electron less; its core orbital is frozen
        ('OH-', OH_ANION, -74.0803847, -0.3057566),
        # one orbital, so there is no third electron to add
        ('He', HELIUM, -2.8077840, 0.8760355),
    ],
)
def test_gap_to_the_better_neighbour(screen, name, molecule, exact, gap):
    (row,) = screen({'name': name, **asdict(molecule)})

    assert row['geometry_scale'] == 1.0
    assert row['exact_energy'] == pytest.approx(exact, abs=1e-6)
    assert row['neighbour_gap'] == pytest.approx(gap, abs=1e-6)


def test_no_gap_when_one_neighbour_is_too_large(screen, monkeypatch, capsys):
    """LiH has 25 determinants, and 50 with one electron more."""
    monkeypatch.setattr(hartree_fock, 'MAX_DETERMINANTS', 30)

    (row,) = screen({'name': 'LiH', **asdict(LIH)})

    assert row['exact_energy'] == pytest.approx(-7.8821760, abs=1e-6)
    assert row['neighbour_gap'] is None
    assert capsys.readouterr().out.splitlines()[1].endswith(' none')


def test_molecule_that_is_too_large_keeps_its_row(screen):
    """Water in 6-31G has 245,025 determinants with a frozen core."""
    (row,) = screen({'name': 'H2O', **asdict(WATER)}, basis='6-31g')

    assert row['name'] == 'H2O'
    assert 'too large' in row['error']


def test_molecule_without_a_hartree_fock_solution_keeps_its_row(screen, capsys):
    stretched = MoleculeInfo(['F', 'H'], [[0, 0, 0], [0, 0, 0.9168]])

    (row,) = screen({'name': 'HF', **asdict(stretched), 'scales': [3.0]})

    assert (row['name'], row['geometry_scale']) == ('HF', 3.0)
    assert 'did not converge' in row['error']
    assert 'did not converge' in capsys.readouterr().out
