"""Results written as Avro bytes and read back. Only the calls to the registry are replaced."""

import json
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_nature.units import DistanceUnit

from quantum_pipeline.stream.serialization.interfaces.vqe import (
    MoleculeInfoInterface,
    VQEDecoratedResultInterface,
    VQEInitialDataInterface,
)


@pytest.fixture
def interface(registry):
    return VQEDecoratedResultInterface(registry)


def _fields(result):
    """All fields as nested dictionaries, without the circuit: its parameters are new objects."""
    fields = asdict(result)
    initial_data = fields['vqe_result']['initial_data']
    del initial_data['ansatz']
    initial_data['hamiltonian'] = [tuple(term) for term in initial_data['hamiltonian']]
    return fields


class TestRoundTrip:
    def test_every_field_survives(self, interface, decorated_result):
        restored = interface.from_avro_bytes(interface.to_avro_bytes(decorated_result))

        np.testing.assert_equal(_fields(restored), _fields(decorated_result))
        assert isinstance(restored.vqe_result.optimal_parameters, np.ndarray)

    def test_own_version_is_read_without_asking_the_registry(
        self, interface, registry, decorated_result
    ):
        message = interface.to_avro_bytes(decorated_result)

        with patch.object(registry, 'fetch_schema_by_id') as fetch:
            interface.from_avro_bytes(message)

        fetch.assert_not_called()

    @pytest.mark.parametrize('one_gate', [False, True])
    def test_parameters_go_to_the_same_gates(self, interface, decorated_result, one_gate):
        """The solver sends the ansatz as a single gate, or gate by gate once transpiled."""
        run = decorated_result.vqe_result
        if one_gate:
            circuit = QuantumCircuit(2)
            circuit.append(run.initial_data.ansatz.to_gate(), [0, 1])
            run.initial_data.ansatz = circuit

        restored = interface.from_avro_bytes(interface.to_avro_bytes(decorated_result)).vqe_result

        before, after = (
            Statevector(r.initial_data.ansatz.assign_parameters(r.optimal_parameters))
            for r in (run, restored)
        )
        assert before.equiv(after)

    @pytest.mark.parametrize('value', [None, 0])
    def test_absent_and_zero_stay_apart(self, interface, decorated_result, value):
        """A zero core energy means "nothing to freeze", an absent one "not frozen"."""
        names = (
            ['maxcv', 'nuclear_repulsion_energy', 'success', 'nfev', 'nit', 'core_energy'],
            ['default_shots', 'seed'],
            ['energy_delta', 'parameter_delta_norm', 'cumulative_min_energy'],
        )

        def parts(result):
            run = result.vqe_result
            return zip((run, run.initial_data, run.iteration_list[1]), names, strict=True)

        for part, fields in parts(decorated_result):
            for field in fields:
                setattr(part, field, value)

        restored = interface.from_avro_bytes(interface.to_avro_bytes(decorated_result))

        for part, fields in parts(restored):
            for field in fields:
                assert (getattr(part, field) is None) == (value is None), field
                assert not getattr(part, field), field

    def test_run_without_monitoring_or_masses(self, interface, decorated_result):
        molecule = replace(decorated_result.molecule, masses=None)
        plain = replace(
            decorated_result, molecule=molecule, performance_start=None, performance_end=None
        )

        restored = interface.from_avro_bytes(interface.to_avro_bytes(plain))

        assert restored.molecule.masses is None
        assert restored.performance_start is None
        assert restored.performance_end is None


class TestHeader:
    def test_starts_with_the_id_of_the_whole_schema(self, interface, registry, decorated_result):
        message = interface.to_avro_bytes(decorated_result)

        schema_id = registry.cache['experiment.vqe'].id
        assert message[:5] == b'\x00' + schema_id.to_bytes(4, 'big')

    def test_other_first_byte_is_refused(self, interface):
        with pytest.raises(ValueError, match='magic byte'):
            interface.from_avro_bytes(b'\x01\x00\x00\x00\x05')


class TestRegistration:
    def test_every_part_is_registered_once(self, interface, registry, decorated_result):
        for _ in range(2):
            interface.to_avro_bytes(decorated_result)

        assert registry.publish_schema.call_count == 5
        assert sorted(registry.cache) == [
            'experiment.vqe',
            'vqe_initial',
            'vqe_molecule',
            'vqe_process',
            'vqe_result',
        ]

    def test_no_message_without_an_id_but_the_next_one_tries_again(
        self, interface, registry, decorated_result
    ):
        """Without the id in its header nobody could read the message."""
        with (
            patch.object(registry, 'publish_schema', return_value=False),
            pytest.raises(KeyError, match='unreachable'),
        ):
            interface.to_avro_bytes(decorated_result)

        assert registry.cache['experiment.vqe'].id is None

        message = interface.to_avro_bytes(decorated_result)

        assert interface.from_avro_bytes(message).molecule_id == 3


class TestUnusualInput:
    @pytest.mark.parametrize(
        ('value', 'plain'),
        [
            (np.int32(42), 42),
            (np.int64(42), 42),
            (np.float32(0.5), 0.5),
            (np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]]),
            ({'a': [np.float64(0.5), {'b': np.array([1.5])}]}, {'a': [0.5, {'b': [1.5]}]}),
            ('text', 'text'),
        ],
    )
    def test_numpy_values_become_plain_ones(self, interface, value, plain):
        converted = interface._convert_to_primitives(value)

        assert converted == plain
        json.dumps(converted)  # refuses numpy numbers, which compare equal to plain ones

    def test_hamiltonian_that_numpy_turned_into_text(self, registry):
        """np.array of (label, number) pairs holds strings unless it is told otherwise."""
        interface = VQEInitialDataInterface(registry)

        terms = interface._serialize_hamiltonian(np.array([('ZZ', 0.5 - 0.25j)]))

        assert terms == [{'label': 'ZZ', 'coefficients': {'real': 0.5, 'imaginary': -0.25}}]

    @pytest.mark.parametrize('unit', DistanceUnit)
    def test_unit_of_the_coordinates(self, registry, decorated_result, unit):
        interface = MoleculeInfoInterface(registry)
        molecule = replace(decorated_result.molecule, units=unit)

        assert interface.from_avro_bytes(interface.to_avro_bytes(molecule)).units is unit

    @pytest.mark.parametrize(
        ('coords', 'expected'),
        [([], []), ([0.0, 0.0, 0.0, 0.0, 0.0, 0.7], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]])],
    )
    def test_empty_and_flat_coordinates(self, registry, decorated_result, coords, expected):
        interface = MoleculeInfoInterface(registry)
        data = interface.serialize(decorated_result.molecule)
        data['molecule_data']['coords'] = coords

        assert interface.deserialize(data).coords == expected

    def test_broken_monitoring_data_does_not_lose_the_result(self, interface, decorated_result):
        data = interface.serialize(decorated_result)
        data.update(performance_start='{"system":', performance_end='{"system":')

        restored = interface.deserialize(data)

        assert (restored.performance_start, restored.performance_end) == (None, None)
        assert restored.vqe_result.minimum == decorated_result.vqe_result.minimum
