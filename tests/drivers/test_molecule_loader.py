import json

import pytest
from qiskit_nature.units import DistanceUnit

from quantum_pipeline.drivers.molecule_loader import load_molecule, load_molecule_names


@pytest.fixture
def molecule_file(tmp_path):
    def write(content):
        path = tmp_path / 'molecules.json'
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        return str(path)

    return write


def test_every_field_of_every_molecule_is_read(molecule_file):
    path = molecule_file(
        [
            {
                'symbols': ['H', 'Cl'],
                'coords': [[0, 0, 0], [0, 0, 2.4]],
                'multiplicity': 2,
                'charge': 1,
                'units': 'bohr',
                'masses': [1.008, 35.45],
            },
            {'symbols': ['O'], 'coords': [[1, 2, 3]]},
        ]
    )

    first, second = load_molecule(path)

    assert first.symbols == ['H', 'Cl']
    assert first.coords == [[0, 0, 0], [0, 0, 2.4]]
    assert (first.multiplicity, first.charge) == (2, 1)
    assert first.units == DistanceUnit.BOHR
    assert first.masses == [1.008, 35.45]

    # only symbols and coords are required
    assert second.symbols == ['O']
    assert second.coords == [[1, 2, 3]]
    assert (second.multiplicity, second.charge) == (1, 0)
    assert second.units == DistanceUnit.ANGSTROM
    assert second.masses is None


@pytest.mark.parametrize('missing', ['symbols', 'coords'])
def test_missing_field_is_an_error_that_shows_the_molecule(molecule_file, missing):
    molecule = {'name': 'broken', 'symbols': ['H'], 'coords': [[0, 0, 0]]}
    del molecule[missing]

    with pytest.raises(ValueError, match=r'Missing required fields.*broken'):
        load_molecule(molecule_file([molecule]))


def test_file_that_is_not_json_is_an_error(molecule_file):
    with pytest.raises(json.JSONDecodeError):
        load_molecule(molecule_file('This is not a valid JSON'))


def test_missing_file_is_an_error():
    with pytest.raises(FileNotFoundError):
        load_molecule('/path/to/nonexistent/file.json')


def test_names_fall_back_to_the_joined_symbols(molecule_file):
    path = molecule_file([{'name': 'HeH+', 'symbols': ['He', 'H']}, {'symbols': ['H', 'H']}])

    assert load_molecule_names(path) == ['HeH+', 'HH']
