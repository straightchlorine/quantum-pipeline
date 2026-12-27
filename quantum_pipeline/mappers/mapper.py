from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qiskit.quantum_info import SparsePauliOp

    from quantum_pipeline.drivers.hartree_fock import ElectronicIntegrals


class Mapper(ABC):
    """Base class for operator mappers."""

    @abstractmethod
    def map(self, integrals: ElectronicIntegrals) -> SparsePauliOp:
        """Map the electronic Hamiltonian to a qubit operator."""
        ...
