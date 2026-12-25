"""Tests for Jordan-Wigner mapper implementation."""

import numpy as np
import pytest
from qiskit_nature.second_q.mappers import JordanWignerMapper as JordanWignerMapperQiskit
from qiskit_nature.second_q.operators import FermionicOp

from quantum_pipeline.mappers import JordanWignerMapper

MOLECULAR_LIKE = {
    '': 0.5,
    '+_0 -_0': 1.1,
    '+_1 -_1': 0.7,
    '+_0 -_1': 0.3,
    '+_1 -_0': 0.3,
    '+_0 +_1 -_1 -_0': 0.2,
}


@pytest.fixture
def mapper():
    return JordanWignerMapper()


@pytest.mark.parametrize(
    'terms',
    [
        pytest.param({'+_0': 1.0}, id='creation'),
        pytest.param({'+_0 -_0': 1.0}, id='number'),
        pytest.param({'+_0 -_1': 1.0 + 0.5j, '+_1 -_0': 1.0 - 0.5j}, id='complex'),
        pytest.param({'+_0 -_1': 0.0, '+_1 -_0': -2.0}, id='zero-and-negative'),
        pytest.param({'+_0 +_1 -_2 -_3': 1.5, '': 0.5}, id='two-body-and-constant'),
        pytest.param({'+_10 -_11': 1.0}, id='high-index'),
        pytest.param(MOLECULAR_LIKE, id='molecular'),
    ],
)
def test_result_equals_the_qiskit_mapping(mapper, terms):
    """Sorting must not change the operator, only the order of its terms."""
    op = FermionicOp(terms)

    ours = mapper.map(op)

    assert ours.num_qubits == op.register_length
    difference = (ours - JordanWignerMapperQiskit().map(op)).simplify()
    np.testing.assert_allclose(difference.coeffs, 0, atol=1e-12)


def test_empty_operator_maps_to_zero(mapper):
    qubit_op = mapper.map(FermionicOp({}))

    assert qubit_op.num_qubits == 0
    assert qubit_op.coeffs.tolist() == [0]


def test_none_is_rejected(mapper):
    with pytest.raises(ValueError, match='The input operator must not be None'):
        mapper.map(None)


def test_input_term_order_does_not_change_the_operator(mapper):
    """The driver's term order follows string hashes, so the mapper must not depend on it."""
    forward = mapper.map(FermionicOp(MOLECULAR_LIKE))
    backward = mapper.map(FermionicOp(dict(reversed(MOLECULAR_LIKE.items()))))

    assert forward.paulis.to_labels() == backward.paulis.to_labels()
    np.testing.assert_array_equal(forward.coeffs, backward.coeffs)


def test_output_terms_are_sorted(mapper):
    qubit_op = mapper.map(FermionicOp(MOLECULAR_LIKE))

    assert qubit_op.paulis.to_labels() == qubit_op.sort().paulis.to_labels()


def test_get_qiskit_mapper(mapper):
    assert isinstance(mapper.get_qiskit_mapper(), JordanWignerMapperQiskit)
