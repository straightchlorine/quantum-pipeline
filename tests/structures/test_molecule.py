"""The molecule block at the start of every run's log."""

from quantum_pipeline.structures.molecule import MoleculeInfo


def test_text_shows_the_atoms_one_per_line():
    cation = MoleculeInfo(['He', 'H'], [[0, 0, 0], [0, 0, 1.46]], 1, 1, 'Bohr', [4.0026, 1.008])

    assert str(cation).split('\n') == [
        'Molecule:',
        '\tMultiplicity: 1',
        '\tCharge: 1',
        '\tUnit: Bohr',
        '\tGeometry:',
        '\t\tHe\t[0, 0, 0]',
        '\t\tH\t[0, 0, 1.46]',
        '\tMasses:',
        '\t\tHe\t4.0026',
        '\t\tH\t1.008',
    ]


def test_masses_are_left_out_when_not_given():
    assert 'Masses' not in str(MoleculeInfo(['H'], [[0, 0, 0]]))
