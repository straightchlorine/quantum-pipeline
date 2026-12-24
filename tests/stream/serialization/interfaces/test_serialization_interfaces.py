import io
import json
import unittest
from unittest.mock import MagicMock, Mock, patch

import avro.io
import avro.schema
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from qiskit_nature.units import DistanceUnit

from quantum_pipeline.stream.serialization.interfaces.vqe import (
    AvroInterfaceBase,
    MoleculeInfoInterface,
    VQEDecoratedResultInterface,
    VQEInitialDataInterface,
    VQEProcessInterface,
    VQEResultInterface,
)
from quantum_pipeline.structures.vqe_observation import (
    VQEDecoratedResult,
    VQEInitialData,
    VQEProcess,
    VQEResult,
)
from quantum_pipeline.utils.schema_registry import SchemaRecord


class MockSchemaRegistry:
    """Stand-in for SchemaRegistry: same cache/register_schema/serialize_schema contract,
    minus the network calls. `_publish` is the seam tests override to simulate a failed
    registry POST (id stays None, so `register_schema` retries on the next call)."""

    def __init__(self):
        self.cache: dict[str, SchemaRecord] = {}

    def serialize_schema(self, schema):
        return avro.schema.parse(json.dumps(schema) if isinstance(schema, dict) else schema)

    def register_schema(self, schema_name, schema_dict):
        cached = self.cache.get(schema_name)
        if cached is not None and cached.id is not None:
            return
        new_id = self._publish(schema_name, schema_dict)
        self.cache[schema_name] = SchemaRecord(id=new_id, schema=json.dumps(schema_dict))

    def _publish(self, schema_name, schema_dict):
        return 123


class TestAvroInterfaceBase(unittest.TestCase):
    def setUp(self):
        self.registry = MockSchemaRegistry()

        class ConcreteAvroInterface(AvroInterfaceBase):
            @property
            def schema(self):
                return {
                    'type': 'record',
                    'name': 'TestRecord',
                    'fields': [
                        {'name': 'value', 'type': 'int'},
                    ],
                }

            def serialize(self, obj):
                return {'value': obj.value}

            def deserialize(self, data):
                mock = Mock()
                mock.value = data['value']
                return mock

        self.interface = ConcreteAvroInterface(self.registry)

    def test_convert_to_primitives_numpy_int(self):
        result = self.interface._convert_to_primitives(np.int32(42))
        self.assertEqual(result, 42)
        self.assertIsInstance(result, int)

        result = self.interface._convert_to_primitives(np.int64(42))
        self.assertEqual(result, 42)
        self.assertIsInstance(result, int)

    def test_convert_to_primitives_numpy_float(self):
        result = self.interface._convert_to_primitives(np.float32(3.14))
        self.assertAlmostEqual(result, 3.14, places=6)
        self.assertIsInstance(result, float)

        result = self.interface._convert_to_primitives(np.float64(3.14))
        self.assertAlmostEqual(result, 3.14)
        self.assertIsInstance(result, float)

    def test_convert_to_primitives_ndarray(self):
        arr = np.array([1, 2, 3])
        result = self.interface._convert_to_primitives(arr)
        self.assertEqual(result, [1, 2, 3])
        self.assertIsInstance(result, list)

    def test_convert_to_primitives_nested_structures(self):
        data = {
            'array': np.array([1, 2, 3]),
            'integer': np.int64(42),
            'float': np.float32(3.14),
            'list': [np.int32(1), np.int64(2), np.float32(3.0)],
            'nested': {'array': np.array([4, 5, 6])},
        }

        result = self.interface._convert_to_primitives(data)

        self.assertEqual(result['array'], [1, 2, 3])
        self.assertEqual(result['integer'], 42)
        self.assertAlmostEqual(result['float'], 3.14, places=6)
        self.assertEqual(result['list'], [1, 2, 3.0])
        self.assertEqual(result['nested']['array'], [4, 5, 6])

    def test_convert_to_numpy(self):
        data = [1, 2, 3]
        result = self.interface._convert_to_numpy(data)
        self.assertTrue(np.array_equal(result, np.array([1, 2, 3])))

    def test_convert_to_numpy_ndarray_and_none(self):
        # Issue #125: ndarray in must be ndarray out; None passes through.
        data = np.array([1.0, 2.0])
        result = self.interface._convert_to_numpy(data)
        self.assertIsInstance(result, np.ndarray)
        self.assertTrue(np.array_equal(result, data))
        self.assertIsNone(self.interface._convert_to_numpy(None))

    def test_to_avro_bytes(self):
        test_obj = Mock()
        test_obj.value = 42
        # ConcreteAvroInterface never registers its schema, so seed the id the way a
        # successful registry publish would.
        self.registry.cache[self.interface.SCHEMA_NAME] = SchemaRecord(
            id=123, schema=json.dumps(self.interface.schema)
        )

        result = self.interface.to_avro_bytes(test_obj)

        self.assertIsInstance(result, bytes)
        self.assertEqual(result[:5], b'\x00\x00\x00\x00\x7b')

    def test_to_avro_bytes_without_cached_id_raises(self):
        """A payload without the Confluent header is undecodable downstream, so an
        unregistered schema must fail loudly instead of producing a broken message."""
        test_obj = Mock()
        test_obj.value = 42

        with self.assertRaises(KeyError):
            self.interface.to_avro_bytes(test_obj)

    def test_from_avro_bytes(self):
        # confluent schema registry header
        test_bytes = b'\x00\x00\x00\x00{'

        mock_result = Mock()
        mock_result.value = 42
        self.registry.fetch_schema_by_id = Mock()

        with (
            patch.object(self.interface, 'deserialize', return_value=mock_result),
            patch('avro.schema.parse'),
            patch('avro.io.DatumReader.read', return_value={'value': 42}),
        ):
            result = self.interface.from_avro_bytes(test_bytes)
            self.assertEqual(result.value, 42)

            self.interface.deserialize.assert_called_once_with({'value': 42})

    def test_from_avro_bytes_invalid_magic(self):
        test_bytes = b'\x01\x00\x00\x00{'

        with self.assertRaises(ValueError):
            self.interface.from_avro_bytes(test_bytes)


class TestDecodingOlderMessages(unittest.TestCase):
    """A message from an older version decodes with the schema named by the id in its header."""

    def test_missing_field_gets_its_default(self):
        scale = {'name': 'geometry_scale', 'type': 'double', 'default': 1.0}
        old = {'type': 'record', 'name': 'Sample', 'fields': [{'name': 'value', 'type': 'int'}]}
        new = {**old, 'fields': [*old['fields'], scale]}

        registry = MockSchemaRegistry()
        registry.fetch_schema_by_id = Mock(return_value=json.dumps(old))

        class Interface(AvroInterfaceBase):
            SCHEMA_NAME = 'sample'
            schema = new

            def serialize(self, obj):
                return obj

            def deserialize(self, data):
                return data

        body = io.BytesIO()
        avro.io.DatumWriter(avro.schema.parse(json.dumps(old))).write(
            {'value': 42}, avro.io.BinaryEncoder(body)
        )

        decoded = Interface(registry).from_avro_bytes(b'\x00\x00\x00\x00\x07' + body.getvalue())

        self.assertEqual(decoded, {'value': 42, 'geometry_scale': 1.0})
        registry.fetch_schema_by_id.assert_called_once_with(7)


class TestSchemaRegistrationGuard(unittest.TestCase):
    """register_schema short-circuits once a schema's id is cached, so a failed publish
    is retried on the next message and the Confluent header appears once the registry
    comes back up."""

    def test_failed_registration_is_retried_on_next_message(self):
        registry = MockSchemaRegistry()
        # a rejected POST leaves the cached id at None, which is what the guard keys on
        registry._publish = Mock(return_value=None)
        interface = VQEProcessInterface(registry)
        process = VQEProcess(
            iteration=0,
            parameters=np.array([0.1, 0.2, 0.3]),
            result=np.float64(-74.0),
            std=np.float64(0.02),
        )

        for _ in range(2):
            with self.assertRaises(KeyError):
                interface.to_avro_bytes(process)

        self.assertEqual(registry._publish.call_count, 2)
        self.assertIsNone(registry.cache[interface.SCHEMA_NAME].id)

    def test_composite_schema_registers_each_subschema_once(self):
        registry = MockSchemaRegistry()
        registry._publish = Mock(wraps=registry._publish)
        interface = VQEDecoratedResultInterface(registry)

        self.assertIsInstance(interface.schema, dict)
        self.assertIsInstance(interface.schema, dict)

        self.assertEqual(registry._publish.call_count, 5)
        self.assertEqual(
            sorted(registry.cache),
            ['experiment.vqe', 'vqe_initial', 'vqe_molecule', 'vqe_process', 'vqe_result'],
        )


class TestVQEProcessInterface(unittest.TestCase):
    def setUp(self):
        self.registry = MockSchemaRegistry()
        self.interface = VQEProcessInterface(self.registry)

        self.vqe_process = VQEProcess(
            iteration=5,
            parameters=np.array([0.1, 0.2, 0.3]),
            result=np.float64(-74.5),
            std=np.float64(0.01),
        )

    def test_schema(self):
        schema = self.interface.schema

        self.assertIsInstance(schema, dict)
        self.assertEqual(schema['name'], 'VQEProcess')
        self.assertEqual(len(schema['fields']), 7)

    def test_serialize(self):
        serialized = self.interface.serialize(self.vqe_process)

        self.assertEqual(serialized['iteration'], 5)
        self.assertEqual(serialized['parameters'], [0.1, 0.2, 0.3])
        self.assertEqual(serialized['result'], -74.5)
        self.assertEqual(serialized['std'], 0.01)
        self.assertIsNone(serialized['energy_delta'])
        self.assertIsNone(serialized['parameter_delta_norm'])
        self.assertIsNone(serialized['cumulative_min_energy'])

        self.assertIsInstance(serialized['parameters'], list)
        self.assertIsInstance(serialized['result'], float)
        self.assertIsInstance(serialized['std'], float)

    def test_serialize_with_derived_fields(self):
        proc = VQEProcess(
            iteration=2,
            parameters=np.array([0.4, 0.5, 0.6]),
            result=np.float64(-75.0),
            std=np.float64(0.005),
            energy_delta=np.float64(-0.5),
            parameter_delta_norm=np.float64(0.52),
            cumulative_min_energy=np.float64(-75.0),
        )
        serialized = self.interface.serialize(proc)

        self.assertAlmostEqual(serialized['energy_delta'], -0.5)
        self.assertAlmostEqual(serialized['parameter_delta_norm'], 0.52)
        self.assertAlmostEqual(serialized['cumulative_min_energy'], -75.0)
        self.assertIsInstance(serialized['energy_delta'], float)

    def test_deserialize(self):
        data = {'iteration': 5, 'parameters': [0.1, 0.2, 0.3], 'result': -74.5, 'std': 0.01}

        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.iteration, 5)
        self.assertTrue(np.array_equal(deserialized.parameters, np.array([0.1, 0.2, 0.3])))
        self.assertEqual(deserialized.result, np.float64(-74.5))
        self.assertEqual(deserialized.std, np.float64(0.01))
        self.assertIsNone(deserialized.energy_delta)
        self.assertIsNone(deserialized.parameter_delta_norm)
        self.assertIsNone(deserialized.cumulative_min_energy)

    def test_deserialize_with_derived_fields(self):
        data = {
            'iteration': 3,
            'parameters': [0.1, 0.2],
            'result': -75.0,
            'std': 0.01,
            'energy_delta': -0.5,
            'parameter_delta_norm': 0.3,
            'cumulative_min_energy': -75.0,
        }
        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.energy_delta, np.float64(-0.5))
        self.assertEqual(deserialized.parameter_delta_norm, np.float64(0.3))
        self.assertEqual(deserialized.cumulative_min_energy, np.float64(-75.0))

    def test_roundtrip(self):
        serialized = self.interface.serialize(self.vqe_process)
        deserialized = self.interface.deserialize(serialized)

        self.assertEqual(deserialized.iteration, self.vqe_process.iteration)
        self.assertTrue(np.array_equal(deserialized.parameters, self.vqe_process.parameters))
        self.assertEqual(deserialized.result, self.vqe_process.result)
        self.assertEqual(deserialized.std, self.vqe_process.std)
        self.assertIsNone(deserialized.energy_delta)

    def test_roundtrip_with_derived_fields(self):
        proc = VQEProcess(
            iteration=2,
            parameters=np.array([0.4, 0.5]),
            result=np.float64(-75.0),
            std=np.float64(0.005),
            energy_delta=np.float64(-0.5),
            parameter_delta_norm=np.float64(0.14),
            cumulative_min_energy=np.float64(-75.0),
        )
        serialized = self.interface.serialize(proc)
        deserialized = self.interface.deserialize(serialized)

        self.assertEqual(deserialized.energy_delta, proc.energy_delta)
        self.assertEqual(deserialized.parameter_delta_norm, proc.parameter_delta_norm)
        self.assertEqual(deserialized.cumulative_min_energy, proc.cumulative_min_energy)


class TestVQEInitialDataInterface(unittest.TestCase):
    def setUp(self):
        self.registry = MockSchemaRegistry()
        self.interface = VQEInitialDataInterface(self.registry)

        mock_circuit = MagicMock(spec=QuantumCircuit)
        mock_circuit.__str__.return_value = 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];'

        self.vqe_initial_data = VQEInitialData(
            backend='fake_backend',
            num_qubits=2,
            hamiltonian=np.array([('ZZ', complex(1.0, 0.0)), ('X', complex(0.5, 0.0))]),
            num_parameters=3,
            initial_parameters=np.array([0.1, 0.2, 0.3]),
            optimizer='SPSA',
            ansatz=mock_circuit,
            ansatz_reps=1,
            noise_backend='fake_noise_backend',
            default_shots=1024,
        )

    def test_schema(self):
        schema = self.interface.schema

        self.assertIsInstance(schema, dict)
        self.assertEqual(schema['name'], 'VQEInitialData')
        self.assertEqual(len(schema['fields']), 14)
        field_names = [f['name'] for f in schema['fields']]
        self.assertIn('seed', field_names)
        self.assertIn('ansatz_name', field_names)
        self.assertIn('exact_estimator', field_names)

    def test_serialize_hamiltonian(self):
        hamiltonian = np.array([('ZZ', complex(1.0, 0.0)), ('X', complex(0.5, 0.5))])
        serialized = self.interface._serialize_hamiltonian(hamiltonian)

        self.assertEqual(len(serialized), 2)
        self.assertEqual(serialized[0]['label'], 'ZZ')
        self.assertEqual(serialized[0]['coefficients']['real'], 1.0)
        self.assertEqual(serialized[0]['coefficients']['imaginary'], 0.0)
        self.assertEqual(serialized[1]['label'], 'X')
        self.assertEqual(serialized[1]['coefficients']['real'], 0.5)
        self.assertEqual(serialized[1]['coefficients']['imaginary'], 0.5)

    def test_deserialize_hamiltonian(self):
        data = [
            {'label': 'ZZ', 'coefficients': {'real': 1.0, 'imaginary': 0.0}},
            {'label': 'X', 'coefficients': {'real': 0.5, 'imaginary': 0.5}},
        ]

        deserialized = self.interface._deserialize_hamiltonian(data)

        self.assertEqual(deserialized[0][0], 'ZZ')
        self.assertEqual(deserialized[0][1], complex(1.0, 0.0))
        self.assertEqual(deserialized[1][0], 'X')
        self.assertEqual(deserialized[1][1], complex(0.5, 0.5))

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    def test_serialize(self, mock_dumps):
        mock_dumps.return_value = 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];'

        serialized = self.interface.serialize(self.vqe_initial_data)

        self.assertEqual(serialized['backend'], 'fake_backend')
        self.assertEqual(serialized['num_qubits'], 2)
        self.assertEqual(len(serialized['hamiltonian']), 2)
        self.assertEqual(serialized['num_parameters'], 3)
        self.assertEqual(serialized['initial_parameters'], [0.1, 0.2, 0.3])
        self.assertEqual(serialized['optimizer'], 'SPSA')
        self.assertEqual(serialized['ansatz_reps'], 1)
        self.assertEqual(serialized['noise_backend'], 'fake_noise_backend')
        self.assertEqual(serialized['default_shots'], 1024)
        self.assertIsNone(serialized['seed'])

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    def test_serialize_with_seed(self, mock_dumps):
        mock_dumps.return_value = 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];'
        self.vqe_initial_data.seed = 42

        serialized = self.interface.serialize(self.vqe_initial_data)

        self.assertEqual(serialized['seed'], 42)
        self.assertIsInstance(serialized['seed'], int)

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_deserialize(self, mock_loads):
        mock_circuit = MagicMock(spec=QuantumCircuit)
        mock_loads.return_value = mock_circuit

        data = {
            'backend': 'fake_backend',
            'num_qubits': 2,
            'hamiltonian': [
                {'label': 'ZZ', 'coefficients': {'real': 1.0, 'imaginary': 0.0}},
                {'label': 'X', 'coefficients': {'real': 0.5, 'imaginary': 0.0}},
            ],
            'num_parameters': 3,
            'initial_parameters': [0.1, 0.2, 0.3],
            'optimizer': 'SPSA',
            'ansatz': 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];',
            'ansatz_reps': 1,
            'noise_backend': 'fake_noise_backend',
            'default_shots': 1024,
        }

        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.backend, 'fake_backend')
        self.assertEqual(deserialized.num_qubits, 2)
        self.assertEqual(len(deserialized.hamiltonian), 2)
        self.assertEqual(deserialized.num_parameters, 3)
        self.assertTrue(np.array_equal(deserialized.initial_parameters, np.array([0.1, 0.2, 0.3])))
        self.assertEqual(deserialized.optimizer, 'SPSA')
        self.assertEqual(deserialized.ansatz, mock_circuit)
        self.assertEqual(deserialized.ansatz_reps, 1)
        self.assertEqual(deserialized.noise_backend, 'fake_noise_backend')
        self.assertEqual(deserialized.default_shots, 1024)
        self.assertIsNone(deserialized.seed)

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_deserialize_with_seed(self, mock_loads):
        mock_circuit = MagicMock(spec=QuantumCircuit)
        mock_loads.return_value = mock_circuit

        data = {
            'backend': 'fake_backend',
            'num_qubits': 2,
            'hamiltonian': [
                {'label': 'ZZ', 'coefficients': {'real': 1.0, 'imaginary': 0.0}},
            ],
            'num_parameters': 3,
            'initial_parameters': [0.1, 0.2, 0.3],
            'optimizer': 'SPSA',
            'ansatz': 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];',
            'ansatz_reps': 1,
            'noise_backend': 'fake_noise_backend',
            'default_shots': 1024,
            'seed': 42,
        }

        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.seed, 42)

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    def test_serialize_includes_ansatz_name(self, mock_dumps):
        mock_dumps.return_value = 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];'
        self.vqe_initial_data.ansatz_name = 'RealAmplitudes'

        serialized = self.interface.serialize(self.vqe_initial_data)

        self.assertEqual(serialized['ansatz_name'], 'RealAmplitudes')

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_deserialize_with_ansatz_name(self, mock_loads):
        mock_circuit = MagicMock(spec=QuantumCircuit)
        mock_loads.return_value = mock_circuit

        data = {
            'backend': 'fake_backend',
            'num_qubits': 2,
            'hamiltonian': [
                {'label': 'ZZ', 'coefficients': {'real': 1.0, 'imaginary': 0.0}},
            ],
            'num_parameters': 3,
            'initial_parameters': [0.1, 0.2, 0.3],
            'optimizer': 'SPSA',
            'ansatz': 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];',
            'ansatz_reps': 1,
            'noise_backend': 'fake_noise_backend',
            'default_shots': 1024,
            'ansatz_name': 'ExcitationPreserving',
        }

        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.ansatz_name, 'ExcitationPreserving')

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    def test_deserialize_without_ansatz_name_defaults_to_efficient_su2(self, mock_loads):
        """Test deserialization without ansatz_name defaults to EfficientSU2 (backward compat)."""
        mock_circuit = MagicMock(spec=QuantumCircuit)
        mock_loads.return_value = mock_circuit

        data = {
            'backend': 'fake_backend',
            'num_qubits': 2,
            'hamiltonian': [
                {'label': 'ZZ', 'coefficients': {'real': 1.0, 'imaginary': 0.0}},
            ],
            'num_parameters': 3,
            'initial_parameters': [0.1, 0.2, 0.3],
            'optimizer': 'SPSA',
            'ansatz': 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];',
            'ansatz_reps': 1,
            'noise_backend': 'fake_noise_backend',
            'default_shots': 1024,
            # ansatz_name intentionally absent (old Avro records)
        }

        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.ansatz_name, 'EfficientSU2')


class TestMoleculeInfoInterface(unittest.TestCase):
    def setUp(self):
        self.registry = MockSchemaRegistry()
        self.interface = MoleculeInfoInterface(self.registry)

        self.molecule = MoleculeInfo(
            symbols=['H', 'H'],
            coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)],
            multiplicity=1,
            charge=0,
            units=DistanceUnit.ANGSTROM,
            masses=[1.0, 1.0],
        )

    def test_schema(self):
        schema = self.interface.schema

        self.assertIsInstance(schema, dict)
        self.assertEqual(schema['name'], 'MoleculeInfo')
        self.assertEqual(len(schema['fields']), 1)

    def test_serialize(self):
        serialized = self.interface.serialize(self.molecule)

        self.assertEqual(serialized['molecule_data']['symbols'], ['H', 'H'])
        self.assertEqual(
            serialized['molecule_data']['coords'], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)]
        )
        self.assertEqual(serialized['molecule_data']['multiplicity'], 1)
        self.assertEqual(serialized['molecule_data']['charge'], 0)
        self.assertEqual(serialized['molecule_data']['units'], 'angstrom')
        self.assertEqual(serialized['molecule_data']['masses'], [1.0, 1.0])

    def test_deserialize(self):
        data = {
            'molecule_data': {
                'symbols': ['H', 'H'],
                'coords': [(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)],
                'multiplicity': 1,
                'charge': 0,
                'units': 'angstrom',
                'masses': [1.0, 1.0],
            }
        }

        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.symbols, ['H', 'H'])
        self.assertEqual(deserialized.coords, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        self.assertEqual(deserialized.multiplicity, 1)
        self.assertEqual(deserialized.charge, 0)
        self.assertEqual(deserialized.units, DistanceUnit.ANGSTROM)
        self.assertTrue(np.array_equal(deserialized.masses, [1.0, 1.0]))

    def test_deserialize_empty_coords(self):
        """Issue #126: empty coords must stay empty instead of raising IndexError."""
        data = {
            'molecule_data': {
                'symbols': [],
                'coords': [],
                'multiplicity': 1,
                'charge': 0,
                'units': 'angstrom',
                'masses': None,
            }
        }

        deserialized = self.interface.deserialize(data)

        self.assertEqual(len(deserialized.coords), 0)

    def test_deserialize_flattened_coords(self):
        """Avro can deliver coords flattened; deserialize must reshape them back to (n_atoms, 3)."""
        data = {
            'molecule_data': {
                'symbols': ['H', 'H'],
                'coords': [0.0, 0.0, 0.0, 0.0, 0.0, 0.74],
                'multiplicity': 1,
                'charge': 0,
                'units': 'angstrom',
                'masses': None,
            }
        }

        deserialized = self.interface.deserialize(data)

        self.assertEqual(deserialized.symbols, ['H', 'H'])
        self.assertEqual(len(deserialized.coords), 2)
        self.assertEqual(deserialized.multiplicity, 1)
        self.assertEqual(deserialized.charge, 0)
        self.assertEqual(deserialized.units, DistanceUnit.ANGSTROM)
        self.assertIsNone(deserialized.masses)


class TestVQEResultInterface(unittest.TestCase):
    def setUp(self):
        self.registry = MockSchemaRegistry()
        self.interface = VQEResultInterface(self.registry)

        mock_circuit = MagicMock(spec=QuantumCircuit)

        initial_data = VQEInitialData(
            backend='fake_backend',
            num_qubits=2,
            hamiltonian=np.array([('ZZ', complex(1.0, 0.0)), ('X', complex(0.5, 0.0))]),
            num_parameters=3,
            initial_parameters=np.array([0.1, 0.2, 0.3]),
            optimizer='SPSA',
            ansatz=mock_circuit,
            ansatz_reps=1,
            noise_backend='fake_noise_backend',
            default_shots=1024,
        )

        process1 = VQEProcess(
            iteration=0,
            parameters=np.array([0.1, 0.2, 0.3]),
            result=np.float64(-74.0),
            std=np.float64(0.02),
        )

        process2 = VQEProcess(
            iteration=1,
            parameters=np.array([0.15, 0.25, 0.35]),
            result=np.float64(-74.5),
            std=np.float64(0.01),
        )

        self.vqe_result = VQEResult(
            initial_data=initial_data,
            iteration_list=[process1, process2],
            minimum=np.float64(-74.5),
            optimal_parameters=np.array([0.15, 0.25, 0.35]),
            maxcv=np.float64(0.001),
            minimization_time=np.float64(10.5),
        )

        self.patch_initial = patch.object(self.interface.initial_data_interface, 'serialize')
        self.patch_process = patch.object(self.interface.process_interface, 'serialize')
        self.mock_initial = self.patch_initial.start()
        self.mock_process = self.patch_process.start()

        self.mock_initial.return_value = {'mock': 'initial_data'}
        self.mock_process.return_value = {'mock': 'process'}

    def tearDown(self):
        self.patch_initial.stop()
        self.patch_process.stop()

    def test_schema(self):
        schema = self.interface.schema

        self.assertIsInstance(schema, dict)
        self.assertEqual(schema['name'], 'VQEResult')
        self.assertEqual(len(schema['fields']), 11)
        field_names = [f['name'] for f in schema['fields']]
        for field in ('nuclear_repulsion_energy', 'success', 'nfev', 'nit', 'core_energy'):
            self.assertIn(field, field_names)

    def test_serialize(self):
        serialized = self.interface.serialize(self.vqe_result)

        self.assertEqual(serialized['initial_data'], {'mock': 'initial_data'})
        self.assertEqual(serialized['iteration_list'], [{'mock': 'process'}, {'mock': 'process'}])
        self.assertEqual(serialized['minimum'], -74.5)
        self.assertEqual(serialized['optimal_parameters'], [0.15, 0.25, 0.35])
        self.assertEqual(serialized['maxcv'], 0.001)
        self.assertEqual(serialized['minimization_time'], 10.5)
        self.assertIsNone(serialized['nuclear_repulsion_energy'])
        self.assertIsNone(serialized['success'])
        self.assertIsNone(serialized['nfev'])
        self.assertIsNone(serialized['nit'])

        self.mock_initial.assert_called_once_with(self.vqe_result.initial_data)
        self.assertEqual(self.mock_process.call_count, 2)

    def test_serialize_core_energy_zero_is_not_none(self):
        self.vqe_result.core_energy = np.float64(0.0)

        serialized = self.interface.serialize(self.vqe_result)

        self.assertEqual(serialized['core_energy'], 0.0)
        self.assertIsNotNone(serialized['core_energy'])

    def test_serialize_with_ml_fields(self):
        self.vqe_result.nuclear_repulsion_energy = np.float64(0.7199)
        self.vqe_result.success = True
        self.vqe_result.nfev = 150
        self.vqe_result.nit = 42
        self.vqe_result.core_energy = np.float64(-7.8)

        serialized = self.interface.serialize(self.vqe_result)

        self.assertAlmostEqual(serialized['core_energy'], -7.8)
        self.assertIsInstance(serialized['core_energy'], float)
        self.assertAlmostEqual(serialized['nuclear_repulsion_energy'], 0.7199)
        self.assertIsInstance(serialized['nuclear_repulsion_energy'], float)
        self.assertTrue(serialized['success'])
        self.assertIsInstance(serialized['success'], bool)
        self.assertEqual(serialized['nfev'], 150)
        self.assertIsInstance(serialized['nfev'], int)
        self.assertEqual(serialized['nit'], 42)
        self.assertIsInstance(serialized['nit'], int)

    def test_deserialize(self):
        with (
            patch.object(
                self.interface.initial_data_interface, 'deserialize'
            ) as mock_initial_deserialize,
            patch.object(
                self.interface.process_interface, 'deserialize'
            ) as mock_process_deserialize,
        ):
            mock_initial_deserialize.return_value = self.vqe_result.initial_data
            mock_process_deserialize.return_value = self.vqe_result.iteration_list[0]

            data = {
                'initial_data': {'mock': 'initial_data'},
                'iteration_list': [{'mock': 'process'}, {'mock': 'process'}],
                'minimum': -74.5,
                'optimal_parameters': [0.15, 0.25, 0.35],
                'maxcv': 0.001,
                'minimization_time': 10.5,
            }

            deserialized = self.interface.deserialize(data)

            self.assertEqual(deserialized.initial_data, self.vqe_result.initial_data)
            self.assertEqual(len(deserialized.iteration_list), 2)
            self.assertEqual(deserialized.minimum, np.float64(-74.5))
            self.assertTrue(
                np.array_equal(deserialized.optimal_parameters, np.array([0.15, 0.25, 0.35]))
            )
            self.assertEqual(deserialized.maxcv, np.float64(0.001))
            self.assertEqual(deserialized.minimization_time, np.float64(10.5))
            self.assertIsNone(deserialized.nuclear_repulsion_energy)
            self.assertIsNone(deserialized.success)
            self.assertIsNone(deserialized.nfev)
            self.assertIsNone(deserialized.nit)
            self.assertIsNone(deserialized.core_energy)

            mock_initial_deserialize.assert_called_once_with({'mock': 'initial_data'})
            self.assertEqual(mock_process_deserialize.call_count, 2)

    def test_deserialize_with_ml_fields(self):
        with (
            patch.object(self.interface.initial_data_interface, 'deserialize') as mock_initial_d,
            patch.object(self.interface.process_interface, 'deserialize') as mock_process_d,
        ):
            mock_initial_d.return_value = self.vqe_result.initial_data
            mock_process_d.return_value = self.vqe_result.iteration_list[0]

            data = {
                'initial_data': {'mock': 'initial_data'},
                'iteration_list': [{'mock': 'process'}],
                'minimum': -74.5,
                'optimal_parameters': [0.15, 0.25, 0.35],
                'maxcv': None,
                'minimization_time': 10.5,
                'nuclear_repulsion_energy': 0.7199,
                'success': True,
                'nfev': 150,
                'nit': 42,
                'core_energy': -7.8,
            }

            deserialized = self.interface.deserialize(data)

            self.assertAlmostEqual(float(deserialized.core_energy), -7.8)
            self.assertAlmostEqual(float(deserialized.nuclear_repulsion_energy), 0.7199)
            self.assertTrue(deserialized.success)
            self.assertEqual(deserialized.nfev, 150)
            self.assertEqual(deserialized.nit, 42)
            self.assertIsNone(deserialized.maxcv)

    def test_deserialize_backward_compat_missing_ml_fields(self):
        """Test that deserialization handles old Avro records missing new ML fields (backward compat)."""
        with (
            patch.object(self.interface.initial_data_interface, 'deserialize') as mock_initial_d,
            patch.object(self.interface.process_interface, 'deserialize') as mock_process_d,
        ):
            mock_initial_d.return_value = self.vqe_result.initial_data
            mock_process_d.return_value = self.vqe_result.iteration_list[0]

            # Old record without new fields (Avro default=null fills them in at read time,
            # but we test the deserialization code handles absent keys safely)
            data = {
                'initial_data': {'mock': 'initial_data'},
                'iteration_list': [{'mock': 'process'}],
                'minimum': -74.5,
                'optimal_parameters': [0.15, 0.25, 0.35],
                'maxcv': None,
                'minimization_time': 10.5,
                # nuclear_repulsion_energy, success, nfev, nit absent
            }

            deserialized = self.interface.deserialize(data)

            self.assertIsNone(deserialized.nuclear_repulsion_energy)
            self.assertIsNone(deserialized.success)
            self.assertIsNone(deserialized.nfev)
            self.assertIsNone(deserialized.nit)


class TestVQEDecoratedResultInterface(unittest.TestCase):
    def setUp(self):
        self.registry = MockSchemaRegistry()
        self.interface = VQEDecoratedResultInterface(self.registry)

        mock_vqe_result = MagicMock(spec=VQEResult)
        mock_molecule = MagicMock(spec=MoleculeInfo)
        mock_molecule.symbols = ['H', 'H']

        self.vqe_decorated_result = VQEDecoratedResult(
            vqe_result=mock_vqe_result,
            molecule=mock_molecule,
            basis_set='sto-3g',
            hamiltonian_time=np.float64(1.5),
            mapping_time=np.float64(0.5),
            vqe_time=np.float64(10.5),
            total_time=np.float64(12.5),
            molecule_id=1,
        )

        self.patch_result = patch.object(self.interface.result_interface, 'serialize')
        self.patch_molecule = patch.object(self.interface.molecule_interface, 'serialize')
        self.mock_result = self.patch_result.start()
        self.mock_molecule = self.patch_molecule.start()

        self.mock_result.return_value = {'mock': 'vqe_result'}
        self.mock_molecule.return_value = {'mock': 'molecule'}

    def tearDown(self):
        self.patch_result.stop()
        self.patch_molecule.stop()

    def test_schema(self):
        schema = self.interface.schema

        self.assertIsInstance(schema, dict)
        self.assertEqual(schema['name'], 'VQEDecoratedResult')
        self.assertEqual(
            len(schema['fields']), 11
        )  # 9 core fields + performance_start/performance_end

    def test_serialize(self):
        self.vqe_decorated_result.geometry_scale = 1.25
        serialized = self.interface.serialize(self.vqe_decorated_result)

        self.assertEqual(serialized['vqe_result'], {'mock': 'vqe_result'})
        self.assertEqual(serialized['molecule'], {'mock': 'molecule'})
        self.assertEqual(serialized['basis_set'], 'sto-3g')
        self.assertEqual(serialized['hamiltonian_time'], 1.5)
        self.assertEqual(serialized['mapping_time'], 0.5)
        self.assertEqual(serialized['vqe_time'], 10.5)
        self.assertEqual(serialized['total_time'], 12.5)
        self.assertEqual(serialized['molecule_id'], 1)
        self.assertEqual(serialized['geometry_scale'], 1.25)

        self.mock_result.assert_called_once_with(self.vqe_decorated_result.vqe_result)
        self.mock_molecule.assert_called_once_with(self.vqe_decorated_result.molecule)

    def test_serialize_with_performance_data(self):
        performance_start = {
            'timestamp': '2024-01-01T12:00:00',
            'system': {'cpu': {'percent': 25.5}, 'memory': {'used': 1024 * 1024 * 100}},
            'gpu': [{'index': 0, 'utilization_gpu': 80.0}],
        }
        performance_end = {
            'timestamp': '2024-01-01T12:01:00',
            'system': {'cpu': {'percent': 35.2}, 'memory': {'used': 1024 * 1024 * 150}},
            'gpu': [{'index': 0, 'utilization_gpu': 95.0}],
        }

        self.vqe_decorated_result.performance_start = performance_start
        self.vqe_decorated_result.performance_end = performance_end

        serialized = self.interface.serialize(self.vqe_decorated_result)

        # Check that performance data is serialized as JSON strings
        self.assertIsNotNone(serialized['performance_start'])
        self.assertIsNotNone(serialized['performance_end'])

        import json

        deserialized_start = json.loads(serialized['performance_start'])
        deserialized_end = json.loads(serialized['performance_end'])

        self.assertEqual(deserialized_start['system']['cpu']['percent'], 25.5)
        self.assertEqual(deserialized_end['system']['cpu']['percent'], 35.2)
        self.assertEqual(deserialized_start['gpu'][0]['utilization_gpu'], 80.0)

    def test_serialize_with_none_performance_data(self):
        self.vqe_decorated_result.performance_start = None
        self.vqe_decorated_result.performance_end = None

        serialized = self.interface.serialize(self.vqe_decorated_result)

        self.assertIsNone(serialized['performance_start'])
        self.assertIsNone(serialized['performance_end'])

    def test_deserialize(self):
        with (
            patch.object(
                self.interface.result_interface, 'deserialize'
            ) as mock_result_deserialize,
            patch.object(
                self.interface.molecule_interface, 'deserialize'
            ) as mock_molecule_deserialize,
        ):
            mock_result_deserialize.return_value = self.vqe_decorated_result.vqe_result
            mock_molecule_deserialize.return_value = self.vqe_decorated_result.molecule

            data = {
                'vqe_result': {'mock': 'vqe_result'},
                'molecule': {'mock': 'molecule'},
                'basis_set': 'sto-3g',
                'hamiltonian_time': 1.5,
                'mapping_time': 0.5,
                'vqe_time': 10.5,
                'total_time': 12.5,
                'molecule_id': 1,
            }

            deserialized = self.interface.deserialize(data)

            self.assertEqual(deserialized.vqe_result, self.vqe_decorated_result.vqe_result)
            self.assertEqual(deserialized.molecule, self.vqe_decorated_result.molecule)
            self.assertEqual(deserialized.basis_set, 'sto-3g')
            self.assertEqual(deserialized.hamiltonian_time, np.float64(1.5))
            self.assertEqual(deserialized.mapping_time, np.float64(0.5))
            self.assertEqual(deserialized.vqe_time, np.float64(10.5))
            self.assertEqual(deserialized.total_time, np.float64(12.5))
            self.assertEqual(deserialized.molecule_id, 1)

            mock_result_deserialize.assert_called_once_with({'mock': 'vqe_result'})
            mock_molecule_deserialize.assert_called_once_with({'mock': 'molecule'})

    def test_deserialize_with_performance_data(self):
        import json

        performance_start = {
            'timestamp': '2024-01-01T12:00:00',
            'system': {'cpu': {'percent': 25.5}, 'memory': {'used': 104857600}},
            'gpu': [{'index': 0, 'utilization_gpu': 80.0}],
        }
        performance_end = {
            'timestamp': '2024-01-01T12:01:00',
            'system': {'cpu': {'percent': 35.2}, 'memory': {'used': 157286400}},
            'gpu': [{'index': 0, 'utilization_gpu': 95.0}],
        }

        with (
            patch.object(
                self.interface.result_interface, 'deserialize'
            ) as mock_result_deserialize,
            patch.object(
                self.interface.molecule_interface, 'deserialize'
            ) as mock_molecule_deserialize,
        ):
            mock_result_deserialize.return_value = self.vqe_decorated_result.vqe_result
            mock_molecule_deserialize.return_value = self.vqe_decorated_result.molecule

            data = {
                'vqe_result': {'mock': 'vqe_result'},
                'molecule': {'mock': 'molecule'},
                'basis_set': 'sto-3g',
                'hamiltonian_time': 1.5,
                'mapping_time': 0.5,
                'vqe_time': 10.5,
                'total_time': 12.5,
                'molecule_id': 1,
                'performance_start': json.dumps(performance_start),
                'performance_end': json.dumps(performance_end),
            }

            deserialized = self.interface.deserialize(data)

            self.assertIsNotNone(deserialized.performance_start)
            self.assertIsNotNone(deserialized.performance_end)
            self.assertEqual(deserialized.performance_start['system']['cpu']['percent'], 25.5)
            self.assertEqual(deserialized.performance_end['system']['cpu']['percent'], 35.2)
            self.assertEqual(deserialized.performance_start['gpu'][0]['utilization_gpu'], 80.0)
            # a record from before 3.2.0
            self.assertEqual(deserialized.geometry_scale, 1.0)

    def test_deserialize_with_none_performance_data(self):
        with (
            patch.object(
                self.interface.result_interface, 'deserialize'
            ) as mock_result_deserialize,
            patch.object(
                self.interface.molecule_interface, 'deserialize'
            ) as mock_molecule_deserialize,
        ):
            mock_result_deserialize.return_value = self.vqe_decorated_result.vqe_result
            mock_molecule_deserialize.return_value = self.vqe_decorated_result.molecule

            data = {
                'vqe_result': {'mock': 'vqe_result'},
                'molecule': {'mock': 'molecule'},
                'basis_set': 'sto-3g',
                'hamiltonian_time': 1.5,
                'mapping_time': 0.5,
                'vqe_time': 10.5,
                'total_time': 12.5,
                'molecule_id': 1,
                'performance_start': None,
                'performance_end': None,
            }

            deserialized = self.interface.deserialize(data)

            self.assertIsNone(deserialized.performance_start)
            self.assertIsNone(deserialized.performance_end)

    def test_to_avro_bytes(self):
        mock_data = {
            'vqe_result': {
                'initial_data': {
                    'backend': 'fake_backend',
                    'num_qubits': 2,
                    'hamiltonian': [
                        {'label': 'ZZ', 'coefficients': {'real': 1.0, 'imaginary': 0.0}},
                        {'label': 'X', 'coefficients': {'real': 0.5, 'imaginary': 0.0}},
                    ],
                    'num_parameters': 3,
                    'initial_parameters': [0.1, 0.2, 0.3],
                    'optimizer': 'SPSA',
                    'ansatz': 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];',
                    'noise_backend': 'fake_noise_backend',
                    'default_shots': 1024,
                    'ansatz_reps': 1,
                    'exact_estimator': False,
                },
                'iteration_list': [
                    {'iteration': 0, 'parameters': [0.1, 0.2, 0.3], 'result': -74.0, 'std': 0.02},
                    {
                        'iteration': 1,
                        'parameters': [0.15, 0.25, 0.35],
                        'result': -74.5,
                        'std': 0.01,
                    },
                ],
                'minimum': -74.5,
                'optimal_parameters': [0.15, 0.25, 0.35],
                'maxcv': 0.001,
                'minimization_time': 10.5,
            },
            'molecule': {
                'molecule_data': {
                    'symbols': ['H', 'H'],
                    'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
                    'multiplicity': 1,
                    'charge': 0,
                    'units': 'angstrom',
                    'masses': [1.0, 1.0],
                }
            },
            'basis_set': 'sto-3g',
            'hamiltonian_time': 1.5,
            'mapping_time': 0.5,
            'vqe_time': 10.5,
            'total_time': 12.5,
            'molecule_id': 1,
            'geometry_scale': 1.0,
        }

        with patch.object(self.interface, 'serialize') as mock_serialize:
            mock_serialize.return_value = mock_data
            result = self.interface.to_avro_bytes(self.vqe_decorated_result)
            mock_serialize.assert_called_once_with(self.vqe_decorated_result)
            self.assertIsInstance(result, bytes)

    def test_from_avro_bytes_with_valid_confluent_header(self):
        # header (magic byte + schema ID)
        test_bytes = b'\x00\x00\x00\x00{data}'

        dummy_data = {
            'vqe_result': {
                'initial_data': {
                    'backend': 'fake_backend',
                    'num_qubits': 2,
                    'hamiltonian': [
                        {'label': 'ZZ', 'coefficients': {'real': 1.0, 'imaginary': 0.0}},
                        {'label': 'X', 'coefficients': {'real': 0.5, 'imaginary': 0.0}},
                    ],
                    'num_parameters': 3,
                    'initial_parameters': [0.1, 0.2, 0.3],
                    'optimizer': 'SPSA',
                    'ansatz': 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];',
                    'noise_backend': 'fake_noise_backend',
                    'default_shots': 1024,
                    'ansatz_reps': 1,
                    'exact_estimator': False,
                },
                'iteration_list': [
                    {'iteration': 0, 'parameters': [0.1, 0.2, 0.3], 'result': -74.0, 'std': 0.02},
                    {
                        'iteration': 1,
                        'parameters': [0.15, 0.25, 0.35],
                        'result': -74.5,
                        'std': 0.01,
                    },
                ],
                'minimum': -74.5,
                'optimal_parameters': [0.15, 0.25, 0.35],
                'maxcv': 0.001,
                'minimization_time': 10.5,
            },
            'molecule': {
                'molecule_data': {
                    'symbols': ['H', 'H'],
                    'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
                    'multiplicity': 1,
                    'charge': 0,
                    'units': 'angstrom',
                    'masses': [1.0, 1.0],
                }
            },
            'basis_set': 'sto-3g',
            'hamiltonian_time': 1.5,
            'mapping_time': 0.5,
            'vqe_time': 10.5,
            'total_time': 12.5,
            'molecule_id': 1,
        }

        with (
            patch.object(self.interface, 'deserialize') as mock_deserialize,
            patch('avro.schema.parse'),
            patch('avro.io.DatumReader.read', return_value=dummy_data),
        ):
            mock_deserialize.return_value = self.vqe_decorated_result

            result = self.interface.from_avro_bytes(test_bytes)

            mock_deserialize.assert_called_once_with(dummy_data)

            self.assertEqual(result, self.vqe_decorated_result)


class TestEndToEndSerialization(unittest.TestCase):
    def setUp(self):
        self.registry = MockSchemaRegistry()

        mock_circuit = MagicMock(spec=QuantumCircuit)
        mock_circuit.__str__.return_value = 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];'

        initial_data = VQEInitialData(
            backend='fake_backend',
            num_qubits=2,
            hamiltonian=np.array([('ZZ', complex(1.0, 0.0)), ('X', complex(0.5, 0.0))]),
            num_parameters=3,
            initial_parameters=np.array([0.1, 0.2, 0.3]),
            optimizer='SPSA',
            ansatz=mock_circuit,
            ansatz_reps=1,
            noise_backend='fake_noise_backend',
            default_shots=1024,
        )

        process1 = VQEProcess(
            iteration=0,
            parameters=np.array([0.1, 0.2, 0.3]),
            result=np.float64(-74.0),
            std=np.float64(0.02),
        )

        process2 = VQEProcess(
            iteration=1,
            parameters=np.array([0.15, 0.25, 0.35]),
            result=np.float64(-74.5),
            std=np.float64(0.01),
        )

        vqe_result = VQEResult(
            initial_data=initial_data,
            iteration_list=[process1, process2],
            minimum=np.float64(-74.5),
            optimal_parameters=np.array([0.15, 0.25, 0.35]),
            maxcv=np.float64(0.001),
            minimization_time=np.float64(10.5),
        )

        molecule = MoleculeInfo(
            symbols=['H', 'H'],
            coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
            multiplicity=1,
            charge=0,
            units=DistanceUnit.ANGSTROM,
            masses=np.array([1.0, 1.0]),
        )

        self.vqe_decorated_result = VQEDecoratedResult(
            vqe_result=vqe_result,
            molecule=molecule,
            basis_set='sto-3g',
            hamiltonian_time=np.float64(1.5),
            mapping_time=np.float64(0.5),
            vqe_time=np.float64(10.5),
            total_time=np.float64(12.5),
            molecule_id=1,
        )

        self.process_interface = VQEProcessInterface(self.registry)
        self.initial_data_interface = VQEInitialDataInterface(self.registry)
        self.result_interface = VQEResultInterface(self.registry)
        self.molecule_interface = MoleculeInfoInterface(self.registry)
        self.decorated_result_interface = VQEDecoratedResultInterface(self.registry)

    @patch('qiskit.qasm3.dumps')
    @patch('qiskit.qasm3.loads')
    def test_end_to_end_vqe_process(self, mock_loads, mock_dumps):
        process = self.vqe_decorated_result.vqe_result.iteration_list[0]

        serialized_dict = self.process_interface.serialize(process)

        deserialized_obj = self.process_interface.deserialize(serialized_dict)

        self.assertEqual(deserialized_obj.iteration, process.iteration)
        self.assertTrue(np.array_equal(deserialized_obj.parameters, process.parameters))
        self.assertEqual(deserialized_obj.result, process.result)
        self.assertEqual(deserialized_obj.std, process.std)

    @patch('qiskit.qasm3.dumps')
    @patch('qiskit.qasm3.loads')
    def test_end_to_end_molecule_info(self, mock_loads, mock_dumps):
        molecule = self.vqe_decorated_result.molecule

        serialized_dict = self.molecule_interface.serialize(molecule)
        deserialized_obj = self.molecule_interface.deserialize(serialized_dict)

        self.assertEqual(deserialized_obj.symbols, molecule.symbols)
        self.assertEqual(deserialized_obj.coords, molecule.coords)
        self.assertEqual(deserialized_obj.multiplicity, molecule.multiplicity)
        self.assertEqual(deserialized_obj.charge, molecule.charge)
        self.assertEqual(deserialized_obj.units, molecule.units)
        self.assertTrue(np.array_equal(deserialized_obj.masses, molecule.masses))

    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.dumps')
    @patch('quantum_pipeline.stream.serialization.interfaces.vqe.loads')
    @patch('avro.io.BinaryEncoder')
    @patch('avro.io.BinaryDecoder')
    @patch('avro.io.DatumWriter.write')
    @patch('avro.io.DatumReader.read')
    def test_end_to_end_decorated_result_avro_bytes(
        self, mock_read, mock_write, mock_decoder, mock_encoder, mock_loads, mock_dumps
    ):

        mock_dumps.return_value = 'OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];'
        mock_loads.return_value = self.vqe_decorated_result.vqe_result.initial_data.ansatz

        def side_effect_write(obj, encoder):
            return obj

        def side_effect_read(decoder):
            return self.decorated_result_interface.serialize(self.vqe_decorated_result)

        mock_write.side_effect = side_effect_write
        mock_read.side_effect = side_effect_read

        avro_bytes = self.decorated_result_interface.to_avro_bytes(self.vqe_decorated_result)
        self.assertIsInstance(avro_bytes, bytes)

        with patch('avro.schema.parse'):
            # avro.schema.parse is patched out: the mocked payload would fail real validation.
            deserialized_obj = self.decorated_result_interface.from_avro_bytes(avro_bytes)
            self.assertIsInstance(deserialized_obj, VQEDecoratedResult)

            mock_dumps.assert_called()
            mock_write.assert_called()
            mock_read.assert_called()
