"""Geometry transforms applied to a loaded molecule before the driver runs: isotropic
dilation about the centre of mass, a similarity transform, not a rigid one - it multiplies
every interatomic distance.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from pyscf.data.elements import MASSES, charge

if TYPE_CHECKING:
    from quantum_pipeline.structures.molecule import MoleculeInfo


def atom_masses(molecule: MoleculeInfo) -> np.ndarray:
    """The masses given with the molecule, or the standard atomic masses."""
    if molecule.masses is not None:
        return np.asarray(molecule.masses, dtype=float)

    return np.array([MASSES[charge(symbol)] for symbol in molecule.symbols], dtype=float)


def center_of_mass(molecule: MoleculeInfo) -> np.ndarray:
    """Mass-weighted centroid, in the molecule's own distance unit."""
    masses = atom_masses(molecule)

    coords = np.asarray(molecule.coords, dtype=float)
    if masses.shape[0] != coords.shape[0]:
        raise ValueError(
            f'{coords.shape[0]} coordinates but {masses.shape[0]} masses for {molecule.symbols}'
        )

    # warn_return_any needs this annotation; the ndarray expression types as Any otherwise.
    com: np.ndarray = (masses[:, None] * coords).sum(axis=0) / masses.sum()
    return com


def scale_geometry(molecule: MoleculeInfo, scale: float) -> MoleculeInfo:
    """Dilate every atomic position about the centre of mass by `scale`.

    Every interatomic distance is multiplied by exactly `scale` and every bond angle is
    preserved, so one factor expresses bond stretch for diatomics and polyatomics alike.
    The centre is mass-weighted for reproducibility only: dilating about any other point
    differs by a rigid translation, which no electronic energy can see.
    """
    if scale <= 0.0:
        raise ValueError(f'geometry scale must be positive, got {scale}')

    if scale == 1.0:
        # com + 1.0 * (x - com) is not bit-identical to x in binary floating point.
        return molecule

    origin = center_of_mass(molecule)
    scaled = origin + scale * (np.asarray(molecule.coords, dtype=float) - origin)

    # tolist() keeps builtin floats in lists: the Avro writer rejects tuples.
    return replace(molecule, coords=scaled.tolist())
