"""Jordan-Wigner mapping of the electronic Hamiltonian to qubits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from quantum_pipeline.mappers.mapper import Mapper

if TYPE_CHECKING:
    from quantum_pipeline.drivers.hartree_fock import ElectronicIntegrals

# Ha. Smaller integrals are zero by symmetry and hold only rounding noise.
INTEGRAL_CUTOFF = 1e-8


def _hopping(p: int, q: int, n: int) -> SparsePauliOp:
    """Electrons moving between orbitals p <= q, both spins and both directions.

    For p == q it counts the electrons in the orbital.
    """
    terms: list[tuple[str, list[int], float]] = []
    for spin in (0, n):
        if p == q:
            terms += [('', [], 0.5), ('Z', [p + spin], -0.5)]
        else:
            qubits = list(range(p + spin, q + spin + 1))
            terms += [(pauli + 'Z' * (q - p - 1) + pauli, qubits, 0.5) for pauli in 'XY']

    return SparsePauliOp.from_sparse_list(terms, num_qubits=2 * n)


class JordanWignerMapper(Mapper):
    """One qubit per spin orbital: spin up on qubits 0 to n-1, spin down on n to 2n-1."""

    def map(self, integrals: ElectronicIntegrals) -> SparsePauliOp:
        """Map the electronic Hamiltonian to a qubit operator with sorted Pauli terms.

        With E_pq the hopping from orbital q to p, summed over spin, the Hamiltonian is
        H = sum h_pq E_pq + 1/2 sum (pq|rs) (E_pq E_rs - delta_qr E_ps).
        The integrals are real, so E_pq and E_qp always share a coefficient and are mapped
        together, once per orbital pair.
        """
        one_body, two_body = integrals
        n = len(one_body)

        # the delta term is a one-body term
        one_body = one_body - 0.5 * np.einsum('prrq->pq', two_body)

        one_body = np.where(np.abs(one_body) < INTEGRAL_CUTOFF, 0.0, one_body)
        two_body = np.where(np.abs(two_body) < INTEGRAL_CUTOFF, 0.0, two_body)

        hopping = {(p, q): _hopping(p, q, n) for p in range(n) for q in range(p, n)}
        identity = SparsePauliOp('I' * 2 * n)

        products = []
        for (p, q), operator in hopping.items():
            field = [one_body[p, q] * identity]
            field += [
                0.5 * two_body[p, q, r, s] * other
                for (r, s), other in hopping.items()
                if two_body[p, q, r, s]
            ]
            products.append(operator @ SparsePauliOp.sum(field).simplify(atol=0))

        return SparsePauliOp.sum(products).simplify().sort()
