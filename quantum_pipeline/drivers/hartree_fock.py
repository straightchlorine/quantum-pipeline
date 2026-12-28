"""What PySCF gives a run: Hartree-Fock, the integrals left to solve, and the energies to compare with."""

from __future__ import annotations

from math import comb
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from pyscf import ao2mo, fci, gto, lib, mp, scf

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pyscf.mcscf.casci import CASCI

    from quantum_pipeline.structures.molecule import MoleculeInfo

# (atomic number of a noble gas, orbitals its shell adds to the core of heavier atoms)
_CORE_SHELLS = ((2, 1), (10, 4), (18, 4), (36, 9), (54, 9), (86, 16))


# Size of the largest exact problem. Every molecule of up to 20 qubits fits: at most 63504.
MAX_DETERMINANTS = 100_000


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


def mp2_energy(mean_field: scf.hf.SCF, num_core: int) -> float:
    """Total energy in Ha of second-order perturbation theory, with the same orbitals frozen."""
    return float(mp.MP2(mean_field, frozen=num_core or None).run().e_tot)


def exact_energy(integrals: ElectronicIntegrals, num_electrons: int) -> float | None:
    """Lowest energy these integrals allow with this many electrons, in Ha.

    Like the energy a run minimises, it leaves out the nuclear repulsion and the frozen core.
    None when the problem is too large, or when the solver does not converge.
    """
    num_orbitals = len(integrals.one_body)

    # The circuit may flip spins, so the reference is the lowest state of any spin.
    # Every one of them has a component with the electrons split evenly.
    down = num_electrons // 2
    up = num_electrons - down

    determinants = comb(num_orbitals, up) * comb(num_orbitals, down)
    if determinants > MAX_DETERMINANTS:
        return None

    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-10
    solver.max_cycle = 300

    # Asked for one state only, the solver can end in an excited one, as for C2 at its normal bond
    # length.
    with lib.with_omp_threads(1):
        energies, _ = solver.kernel(
            *integrals, num_orbitals, (up, down), nroots=min(4, determinants)
        )

    # the higher states may stay unconverged
    lowest = np.argmin(energies)
    converged = np.atleast_1d(solver.converged)[lowest]
    return float(np.atleast_1d(energies)[lowest]) if converged else None
