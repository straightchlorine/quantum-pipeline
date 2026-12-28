"""Molecules that several tests use, at their equilibrium geometry in angstrom."""

from quantum_pipeline.structures.molecule import MoleculeInfo

H2 = MoleculeInfo(['H', 'H'], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
LIH = MoleculeInfo(['Li', 'H'], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5949]])
H3_CATION = MoleculeInfo(
    ['H', 'H', 'H'], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.87], [0.0, 0.7534, 0.435]], charge=1
)
OH_ANION = MoleculeInfo(['O', 'H'], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.9643]], charge=-1)
WATER = MoleculeInfo(['O', 'H', 'H'], [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])
