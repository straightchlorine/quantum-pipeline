"""Molecules that several tests use, at their equilibrium geometry in angstrom."""

from quantum_pipeline.structures.molecule import MoleculeInfo

H2 = MoleculeInfo(['H', 'H'], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]])
LIH = MoleculeInfo(['Li', 'H'], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5949]])
