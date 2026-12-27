"""H2 in the form the solver takes it."""

from types import SimpleNamespace

import pytest

from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.runners.vqe_runner import VQERunner
from tests.molecules import H2


@pytest.fixture(scope='session')
def h2_cell():
    """Read-only for the tests, so one Hartree-Fock run serves them all."""
    integrals, hf_data = VQERunner('x.json').provide_hamiltonian(H2)
    return SimpleNamespace(qubit_op=JordanWignerMapper().map(integrals), hf_data=hf_data)
