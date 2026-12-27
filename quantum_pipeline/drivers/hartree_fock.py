"""Hartree-Fock and the integrals of the orbitals that are left to solve, both from PySCF."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from pyscf import ao2mo, gto, scf

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np
    from pyscf.mcscf.casci import CASCI

    from quantum_pipeline.structures.molecule import MoleculeInfo

# (atomic number of a noble gas, orbitals its shell adds to the core of heavier atoms)
_CORE_SHELLS = ((2, 1), (10, 4), (18, 4), (36, 9), (54, 9), (86, 16))


class ElectronicIntegrals(NamedTuple):
    """One- and two-electron integrals over spatial molecular orbitals, in Ha.

    `two_body[p, q, r, s]` is (pq|rs) in chemists' notation, without the factor 1/2.
    """

    one_body: np.ndarray
    two_body: np.ndarray


def count_core_orbitals(symbols: Iterable[str]) -> int:
    """Orbitals in closed noble-gas shells below the valence shell: 0 for H, 1 for Li to Ne."""
    numbers = [gto.charge(symbol) for symbol in symbols]
    return sum(size for z in numbers for noble_gas, size in _CORE_SHELLS if z > noble_gas)


def run_hartree_fock(molecule: MoleculeInfo, basis: str) -> scf.hf.SCF:
    """Restricted Hartree-Fock; PySCF switches to ROHF when electrons are unpaired."""
    mol = gto.M(
        atom=list(zip(molecule.symbols, molecule.coords, strict=True)),
        unit=molecule.units,
        basis=basis,
        charge=molecule.charge,
        spin=molecule.multiplicity - 1,
        verbose=0,
        # PySCF would read our own command line otherwise
        parse_arg=False,
    )
    return scf.RHF(mol).run()


def active_integrals(active: CASCI) -> tuple[ElectronicIntegrals, float]:
    """Integrals of the active orbitals, and the energy of everything outside them.

    That energy is the nuclear repulsion plus the frozen core. The field the core puts on
    the active electrons is already in the one-body integrals.
    """
    one_body, constant = active.get_h1eff()
    two_body = ao2mo.restore(1, active.get_h2eff(), active.ncas)
    return ElectronicIntegrals(one_body, two_body), float(constant)
