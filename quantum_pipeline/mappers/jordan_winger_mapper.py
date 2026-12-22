"""
jordan_wigner_mapper.py

Module defines a class for mapping fermionic operators to qubit operators
using the Jordan-Wigner transformation.
"""

from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.mappers import JordanWignerMapper as JordanWignerMapperQiskit
from qiskit_nature.second_q.operators import FermionicOp

from quantum_pipeline.mappers.mapper import Mapper


class JordanWignerMapper(Mapper):
    def map(self, operator):
        """
        Maps a fermionic operator to a qubit operator.

        Args:
            operator: The fermionic operator to map (Qiskit's FermionicOp).

        Returns:
            Qubit operator (Qiskit's PauliSumOp).

        Raises:
            ValueError: If the input operator is invalid or None.
        """
        if operator is None:
            raise ValueError('The input operator must not be None.')

        # empty operator has no orbitals to map.
        if operator.register_length == 0:
            return SparsePauliOp([''], coeffs=[0j])

        # The driver hands over the terms in an order set by Python's string hashing.
        # That changes from one process to the next.
        # Then the mapper adds the terms up in that order, and floating-point sums round differently
        # in a different order, so the same seed would give slightly different coefficients.
        # Different run, in each new process.
        #
        # Sorting the terms before mapping makes the coefficients the same every time;
        # sorting after fixes the order of the Pauli terms in the result.
        ordered = FermionicOp(
            dict(sorted(operator.items())), num_spin_orbitals=operator.num_spin_orbitals
        )
        return JordanWignerMapperQiskit().map(ordered).sort()

    def get_qiskit_mapper(self):
        return JordanWignerMapperQiskit()
