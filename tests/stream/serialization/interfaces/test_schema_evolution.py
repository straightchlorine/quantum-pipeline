"""Schema evolution tests for QUA-19.

Verifies Avro backward compatibility:
- Old Avro records (without QUA-15 fields) can be read with the new schema.
- New fields receive their declared defaults (null / 'random' / 'EfficientSU2').
- New records round-trip correctly with all fields populated.

Tests operate at the binary Avro level (writer schema != reader schema) to
mimic what happens when the existing ~38k thesis-1 records are processed by
the updated pipeline.
"""

import io
import json
import unittest
from unittest.mock import patch

import avro.schema
import numpy as np
from avro.io import BinaryDecoder, BinaryEncoder, DatumReader, DatumWriter

from quantum_pipeline.stream.serialization.interfaces.vqe import (
    VQEInitialDataInterface,
    VQEResultInterface,
)
from quantum_pipeline.structures.vqe_observation import (
    ITERATION_KIND_EVALUATION,
    ITERATION_KIND_STEP,
    STOP_REASON_MAX_STEPS,
    VQEInitialData,
    VQEProcess,
    VQEResult,
)
from quantum_pipeline.utils.schema_registry import SchemaRecord


class MockSchemaRegistry:
    def __init__(self):
        self.cache: dict[str, SchemaRecord] = {}

    def serialize_schema(self, schema):
        return avro.schema.parse(json.dumps(schema) if isinstance(schema, dict) else schema)

    def register_schema(self, schema_name, schema_dict):
        cached = self.cache.get(schema_name)
        if cached is not None and cached.id is not None:
            return
        self.cache[schema_name] = SchemaRecord(id=1, schema=json.dumps(schema_dict))


# Pre-QUA-15 writer schemas: no ML fields, used as the writer side of evolution reads.

OLD_VQE_INITIAL_SCHEMA = {
    'type': 'record',
    'name': 'VQEInitialData',
    'fields': [
        {'name': 'backend', 'type': 'string'},
        {'name': 'num_qubits', 'type': 'int'},
        {
            'name': 'hamiltonian',
            'type': {
                'type': 'array',
                'items': {
                    'type': 'record',
                    'name': 'HamiltonianTerm',
                    'fields': [
                        {'name': 'label', 'type': 'string'},
                        {
                            'name': 'coefficients',
                            'type': {
                                'type': 'record',
                                'name': 'ComplexNumber',
                                'fields': [
                                    {'name': 'real', 'type': 'double'},
                                    {'name': 'imaginary', 'type': 'double'},
                                ],
                            },
                        },
                    ],
                },
            },
        },
        {'name': 'num_parameters', 'type': 'int'},
        {'name': 'initial_parameters', 'type': {'type': 'array', 'items': 'double'}},
        {'name': 'optimizer', 'type': 'string'},
        {'name': 'ansatz', 'type': 'string'},
        {'name': 'noise_backend', 'type': 'string'},
        {'name': 'default_shots', 'type': 'int'},
        {'name': 'ansatz_reps', 'type': 'int'},
        # init_strategy, seed, ansatz_name intentionally absent (old schema)
    ],
}

_VQE_PROCESS_SCHEMA = {
    'type': 'record',
    'name': 'VQEProcess',
    'fields': [
        {'name': 'iteration', 'type': 'int'},
        {'name': 'parameters', 'type': {'type': 'array', 'items': 'double'}},
        {'name': 'result', 'type': 'double'},
        {'name': 'std', 'type': 'double'},
        {'name': 'energy_delta', 'type': ['null', 'double'], 'default': None},
        {'name': 'parameter_delta_norm', 'type': ['null', 'double'], 'default': None},
        {'name': 'cumulative_min_energy', 'type': ['null', 'double'], 'default': None},
    ],
}

OLD_VQE_RESULT_SCHEMA = {
    'type': 'record',
    'name': 'VQEResult',
    'fields': [
        {'name': 'initial_data', 'type': OLD_VQE_INITIAL_SCHEMA},
        {'name': 'iteration_list', 'type': {'type': 'array', 'items': _VQE_PROCESS_SCHEMA}},
        {'name': 'minimum', 'type': 'double'},
        {'name': 'optimal_parameters', 'type': {'type': 'array', 'items': 'double'}},
        {'name': 'maxcv', 'type': ['null', 'double'], 'default': None},
        {'name': 'minimization_time', 'type': 'double'},
        # nuclear_repulsion_energy, success, nfev, nit intentionally absent
    ],
}


def _avro_bytes(schema_dict: dict, record: dict) -> bytes:
    parsed = avro.schema.parse(json.dumps(schema_dict))
    buf = io.BytesIO()
    encoder = BinaryEncoder(buf)
    DatumWriter(parsed).write(record, encoder)
    return buf.getvalue()


def _read_avro_bytes(writer_schema_dict: dict, reader_schema_dict: dict, data: bytes) -> dict:
    """Read Avro bytes with schema evolution (writer != reader)."""
    writer_schema = avro.schema.parse(json.dumps(writer_schema_dict))
    reader_schema = avro.schema.parse(json.dumps(reader_schema_dict))
    buf = io.BytesIO(data)
    decoder = BinaryDecoder(buf)
    return DatumReader(writer_schema, reader_schema).read(decoder)


class TestVQEInitialDataSchemaEvolution(unittest.TestCase):
    """Schema evolution for VQEInitialData — new fields: init_strategy, seed, ansatz_name."""

    def setUp(self):
        self.registry = MockSchemaRegistry()
        self.interface = VQEInitialDataInterface(self.registry)
        self.new_schema = self.interface.schema

    def _old_record(self):
        return {
            'backend': 'qasm_simulator',
            'num_qubits': 4,
            'hamiltonian': [{'label': 'ZZ', 'coefficients': {'real': -1.0, 'imaginary': 0.0}}],
            'num_parameters': 4,
            'initial_parameters': [0.1, 0.2, 0.3, 0.4],
            'optimizer': 'L-BFGS-B',
            'ansatz': 'OPENQASM 3.0;',
            'noise_backend': 'none',
            'default_shots': 1024,
            'ansatz_reps': 1,
        }

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_old_record_reads_with_new_schema(self, mock_loads):
        """Old Avro bytes (no ML fields) must be readable with the new schema."""
        mock_loads.return_value = object()
        old_bytes = _avro_bytes(OLD_VQE_INITIAL_SCHEMA, self._old_record())
        record = _read_avro_bytes(OLD_VQE_INITIAL_SCHEMA, self.new_schema, old_bytes)

        self.assertIsNone(record.get('seed'))
        self.assertEqual(record.get('init_strategy'), 'random')
        # Avro's schema default is null; the 'EfficientSU2' fallback comes from deserialize().
        self.assertIsNone(record.get('ansatz_name'))

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_old_record_deserializes_with_safe_defaults(self, mock_loads):
        """Deserialize old record; init_strategy defaults to 'random', ansatz_name to 'EfficientSU2'."""
        mock_loads.return_value = object()
        old_bytes = _avro_bytes(OLD_VQE_INITIAL_SCHEMA, self._old_record())
        record = _read_avro_bytes(OLD_VQE_INITIAL_SCHEMA, self.new_schema, old_bytes)

        deserialized = self.interface.deserialize(record)
        self.assertEqual(deserialized.init_strategy, 'random')
        self.assertEqual(deserialized.ansatz_name, 'EfficientSU2')
        self.assertIsNone(deserialized.seed)

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_new_record_round_trips(self, mock_loads, mock_dumps):
        """New records with all ML fields round-trip without data loss."""
        mock_circuit = object()
        mock_loads.return_value = mock_circuit
        mock_dumps.return_value = 'OPENQASM 3.0;'

        obj = VQEInitialData(
            backend='qasm_simulator',
            num_qubits=4,
            hamiltonian=np.array([('ZZ', complex(-1.0, 0.0))], dtype=object),
            num_parameters=4,
            initial_parameters=np.array([0.1, 0.2, 0.3, 0.4]),
            optimizer='L-BFGS-B',
            ansatz=mock_circuit,
            ansatz_reps=1,
            noise_backend='none',
            default_shots=1024,
            init_strategy='hf',
            seed=42,
            ansatz_name='RealAmplitudes',
        )
        serialized = self.interface.serialize(obj)
        deserialized = self.interface.deserialize(serialized)

        self.assertEqual(deserialized.init_strategy, 'hf')
        self.assertEqual(deserialized.seed, 42)
        self.assertEqual(deserialized.ansatz_name, 'RealAmplitudes')


class TestVQEResultSchemaEvolution(unittest.TestCase):
    """Schema evolution for VQEResult — new fields: nuclear_repulsion_energy, success, nfev, nit, core_energy."""

    def setUp(self):
        self.registry = MockSchemaRegistry()
        self.interface = VQEResultInterface(self.registry)
        self.new_schema = self.interface.schema

    def _old_record(self):
        return {
            'initial_data': {
                'backend': 'qasm_simulator',
                'num_qubits': 4,
                'hamiltonian': [{'label': 'ZZ', 'coefficients': {'real': -1.0, 'imaginary': 0.0}}],
                'num_parameters': 4,
                'initial_parameters': [0.1, 0.2, 0.3, 0.4],
                'optimizer': 'L-BFGS-B',
                'ansatz': 'OPENQASM 3.0;',
                'noise_backend': 'none',
                'default_shots': 1024,
                'ansatz_reps': 1,
            },
            'iteration_list': [
                {
                    'iteration': 0,
                    'parameters': [0.1, 0.2, 0.3, 0.4],
                    'result': -1.1,
                    'std': 0.01,
                    'energy_delta': None,
                    'parameter_delta_norm': None,
                    'cumulative_min_energy': -1.1,
                }
            ],
            'minimum': -1.1,
            'optimal_parameters': [0.1, 0.2, 0.3, 0.4],
            'maxcv': None,
            'minimization_time': 5.0,
            # nuclear_repulsion_energy, success, nfev, nit absent
        }

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_old_record_reads_with_new_schema(self, mock_loads):
        """Old Avro bytes (no nuclear_repulsion_energy / success / nfev / nit) must be readable."""
        mock_loads.return_value = object()
        old_bytes = _avro_bytes(OLD_VQE_RESULT_SCHEMA, self._old_record())
        record = _read_avro_bytes(OLD_VQE_RESULT_SCHEMA, self.new_schema, old_bytes)

        self.assertIsNone(record.get('nuclear_repulsion_energy'))
        self.assertIsNone(record.get('success'))
        self.assertIsNone(record.get('nfev'))
        self.assertIsNone(record.get('nit'))

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_old_record_deserializes_without_crash(self, mock_loads):
        """Deserializing old record must not raise and must produce None for new fields."""
        mock_loads.return_value = object()
        old_bytes = _avro_bytes(OLD_VQE_RESULT_SCHEMA, self._old_record())
        record = _read_avro_bytes(OLD_VQE_RESULT_SCHEMA, self.new_schema, old_bytes)

        result = self.interface.deserialize(record)
        self.assertIsNone(result.nuclear_repulsion_energy)
        self.assertIsNone(result.success)
        self.assertIsNone(result.nfev)
        self.assertIsNone(result.nit)
        self.assertAlmostEqual(float(result.minimum), -1.1)

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_new_record_round_trips_ml_fields(self, mock_loads, mock_dumps):
        """New records with all ML fields round-trip correctly."""
        mock_circuit = object()
        mock_loads.return_value = mock_circuit
        mock_dumps.return_value = 'OPENQASM 3.0;'

        initial_data = VQEInitialData(
            backend='qasm_simulator',
            num_qubits=4,
            hamiltonian=np.array([('ZZ', complex(-1.0, 0.0))], dtype=object),
            num_parameters=4,
            initial_parameters=np.array([0.1, 0.2, 0.3, 0.4]),
            optimizer='L-BFGS-B',
            ansatz=mock_circuit,
            ansatz_reps=1,
            noise_backend='none',
            default_shots=1024,
            seed=42,
        )
        process = VQEProcess(
            iteration=0,
            parameters=np.array([0.1, 0.2, 0.3, 0.4]),
            result=np.float64(-1.1),
            std=np.float64(0.01),
        )
        obj = VQEResult(
            initial_data=initial_data,
            iteration_list=[process],
            minimum=np.float64(-1.1),
            optimal_parameters=np.array([0.1, 0.2, 0.3, 0.4]),
            maxcv=None,
            minimization_time=np.float64(5.0),
            nuclear_repulsion_energy=np.float64(0.715),
            success=True,
            nfev=20,
            nit=2,
        )
        serialized = self.interface.serialize(obj)
        deserialized = self.interface.deserialize(serialized)

        self.assertAlmostEqual(float(deserialized.nuclear_repulsion_energy), 0.715)
        self.assertTrue(deserialized.success)
        self.assertEqual(deserialized.nfev, 20)
        self.assertEqual(deserialized.nit, 2)

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_null_ml_fields_round_trip(self, mock_loads, mock_dumps):
        """New records with None ML fields (e.g. gradient-free optimizers) round-trip correctly."""
        mock_circuit = object()
        mock_loads.return_value = mock_circuit
        mock_dumps.return_value = 'OPENQASM 3.0;'

        initial_data = VQEInitialData(
            backend='qasm_simulator',
            num_qubits=4,
            hamiltonian=np.array([('ZZ', complex(-1.0, 0.0))], dtype=object),
            num_parameters=4,
            initial_parameters=np.array([0.1, 0.2, 0.3, 0.4]),
            optimizer='Nelder-Mead',
            ansatz=mock_circuit,
            ansatz_reps=1,
            noise_backend='none',
            default_shots=1024,
        )
        process = VQEProcess(
            iteration=0,
            parameters=np.array([0.1, 0.2, 0.3, 0.4]),
            result=np.float64(-1.1),
            std=np.float64(0.01),
        )
        obj = VQEResult(
            initial_data=initial_data,
            iteration_list=[process],
            minimum=np.float64(-1.1),
            optimal_parameters=np.array([0.1, 0.2, 0.3, 0.4]),
            maxcv=None,
            minimization_time=np.float64(5.0),
            nuclear_repulsion_energy=None,
            success=None,
            nfev=None,
            nit=None,
        )
        serialized = self.interface.serialize(obj)
        deserialized = self.interface.deserialize(serialized)

        self.assertIsNone(deserialized.nuclear_repulsion_energy)
        self.assertIsNone(deserialized.success)
        self.assertIsNone(deserialized.nfev)
        self.assertIsNone(deserialized.nit)


class TestTrajectoryFieldsNotYetSerialised(unittest.TestCase):
    """Phase 08 extends the Avro schema; until then the trajectory fields are dropped."""

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_trajectory_fields_are_dropped_and_the_rest_survives(self, mock_loads, mock_dumps):
        """Both serializers build their dict field by field, so unknown attributes fall back to defaults."""
        mock_circuit = object()
        mock_loads.return_value = mock_circuit
        mock_dumps.return_value = 'OPENQASM 3.0;'

        interface = VQEResultInterface(MockSchemaRegistry())
        initial_data = VQEInitialData(
            backend='qasm_simulator',
            num_qubits=4,
            hamiltonian=np.array([('ZZ', complex(-1.0, 0.0))], dtype=object),
            num_parameters=2,
            initial_parameters=np.array([0.1, 0.2]),
            optimizer='L-BFGS-B',
            ansatz=mock_circuit,
            ansatz_reps=1,
            noise_backend='none',
            default_shots=None,
            seed=42,
        )
        step = VQEProcess(
            iteration=0,
            parameters=np.array([0.1, 0.2]),
            result=np.float64(-1.1),
            std=np.float64(0.0),
            wall_time=0.5,
            iteration_kind=ITERATION_KIND_STEP,
            grad_norm=np.float64(0.3),
        )
        obj = VQEResult(
            initial_data=initial_data,
            iteration_list=[step],
            minimum=np.float64(-1.1),
            optimal_parameters=np.array([0.1, 0.2]),
            maxcv=None,
            minimization_time=np.float64(5.0),
            nuclear_repulsion_energy=np.float64(0.715),
            success=False,
            nfev=20,
            nit=2,
            stop_reason=STOP_REASON_MAX_STEPS,
            step_list=[step],
            budget_hit=True,
            optimizer_message='scipy words',
            minimum_evaluation=1,
        )

        record = interface.serialize(obj)
        for name in (
            'stop_reason',
            'step_list',
            'budget_hit',
            'optimizer_message',
            'minimum_evaluation',
        ):
            self.assertNotIn(name, record)
        for name in ('wall_time', 'iteration_kind', 'grad_norm'):
            self.assertNotIn(name, record['iteration_list'][0])

        restored = interface.deserialize(record)
        self.assertIsNone(restored.stop_reason)
        self.assertEqual(restored.step_list, [])
        self.assertIsNone(restored.budget_hit)
        self.assertIsNone(restored.optimizer_message)
        self.assertIsNone(restored.minimum_evaluation)
        row = restored.iteration_list[0]
        self.assertIsNone(row.wall_time)
        self.assertEqual(row.iteration_kind, ITERATION_KIND_EVALUATION)
        self.assertIsNone(row.grad_norm)

        self.assertAlmostEqual(float(restored.minimum), -1.1)
        self.assertAlmostEqual(float(restored.nuclear_repulsion_energy), 0.715)
        self.assertIs(restored.success, False)
        self.assertEqual((restored.nfev, restored.nit), (20, 2))
        self.assertAlmostEqual(float(row.result), -1.1)
        np.testing.assert_array_equal(restored.optimal_parameters, [0.1, 0.2])


if __name__ == '__main__':
    unittest.main()
