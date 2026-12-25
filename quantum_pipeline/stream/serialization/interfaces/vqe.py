import io
import json
import re
from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any, Generic, TypeVar, cast

import avro.schema
import numpy as np
from avro.io import BinaryDecoder, BinaryEncoder, DatumReader, DatumWriter
from numpy import float32, float64, int32, int64, ndarray
from qiskit.circuit import QuantumCircuit
from qiskit.qasm3 import dumps, loads
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from qiskit_nature.units import DistanceUnit

from quantum_pipeline.structures.vqe_observation import (
    VQEDecoratedResult,
    VQEInitialData,
    VQEProcess,
    VQEResult,
)
from quantum_pipeline.utils.logger import get_logger

T = TypeVar('T')


class AvroInterfaceBase(ABC, Generic[T]):
    SCHEMA_NAME: str = ''

    def __init__(self, registry):
        self.registry = registry
        self.logger = get_logger(self.__class__.__name__)

    @property
    @abstractmethod
    def schema(self) -> dict[str, Any]:
        pass

    @abstractmethod
    def serialize(self, obj: T) -> dict[str, Any]:
        pass

    @abstractmethod
    def deserialize(self, data: dict[str, Any]) -> T:
        pass

    def _is_numpy_int(self, obj: Any) -> bool:
        return isinstance(obj, int32 | int64)

    def _is_numpy_float(self, obj: Any) -> bool:
        return isinstance(obj, float32 | float64)

    def _convert_to_primitives(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if self._is_numpy_int(obj):
            return int(obj)
        if self._is_numpy_float(obj):
            return float(obj)
        if isinstance(obj, dict):
            return {k: self._convert_to_primitives(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._convert_to_primitives(item) for item in obj]
        return obj

    def _convert_to_numpy(self, obj: Any) -> Any:
        if isinstance(obj, list):
            return np.array([self._convert_to_primitives(item) for item in obj])
        return obj

    def to_avro_bytes(self, obj: T) -> bytes:
        """Convert schema to avro bytes."""
        schema_name = self.SCHEMA_NAME

        self.logger.debug(f'Serializing object with schema {schema_name}.')
        parsed_schema = self.registry.serialize_schema(self.schema)

        writer = DatumWriter(parsed_schema)
        bytes_writer = io.BytesIO()

        cached = self.registry.cache.get(schema_name)
        if cached is not None and cached.id is not None:
            self.logger.debug(
                f'Writing Confluent Schema Registry header for schema {schema_name}.'
            )
            # writing the magic bytes required for the schema registry
            # it's the id of the schema converted to bytes
            bytes_writer.write(bytes([0]))
            bytes_writer.write(cached.id.to_bytes(4, byteorder='big'))
        else:
            raise KeyError(
                f'No Confluent schema "{schema_name}" cached: the Schema Registry at '
                f'{getattr(self.registry, "url", "<unknown>")} is unreachable '
                'or rejected the schema.'
            )

        # enconding the final bytes
        encoder = BinaryEncoder(bytes_writer)
        writer.write(self.serialize(obj), encoder)
        return bytes_writer.getvalue()

    def from_avro_bytes(self, avro_bytes: bytes) -> T:
        bytes_reader = io.BytesIO(avro_bytes)

        # read the magic byte
        magic_byte = bytes_reader.read(1)
        if magic_byte != bytes([0]):
            raise ValueError(f'Invalid magic byte: {magic_byte!r}. Expected: {bytes([0])!r}')

        writer_id = int.from_bytes(bytes_reader.read(4), byteorder='big')

        schema = self.schema
        reader_schema = avro.schema.parse(
            json.dumps(schema) if isinstance(schema, dict) else schema
        )

        # A message from another version has other fields. It decodes only with the schema it was
        # written with; Avro then fills in the defaults of the fields it lacks.
        writer_schema = reader_schema
        cached = self.registry.cache.get(self.SCHEMA_NAME)
        if cached is None or cached.id != writer_id:
            writer_schema = avro.schema.parse(self.registry.fetch_schema_by_id(writer_id))

        reader = DatumReader(writer_schema, reader_schema)
        decoder = BinaryDecoder(bytes_reader)
        return self.deserialize(cast('dict[str, Any]', reader.read(decoder)))


class VQEProcessInterface(AvroInterfaceBase[VQEProcess]):
    SCHEMA_NAME = 'vqe_process'

    @property
    def schema(self) -> dict[str, Any]:
        schema = {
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
        self.registry.register_schema(self.SCHEMA_NAME, deepcopy(schema))
        return schema

    def serialize(self, obj: VQEProcess) -> dict[str, Any]:
        return {
            'iteration': obj.iteration,
            'parameters': self._convert_to_primitives(obj.parameters),
            'result': float(obj.result),
            'std': float(obj.std),
            'energy_delta': float(obj.energy_delta) if obj.energy_delta is not None else None,
            'parameter_delta_norm': float(obj.parameter_delta_norm)
            if obj.parameter_delta_norm is not None
            else None,
            'cumulative_min_energy': float(obj.cumulative_min_energy)
            if obj.cumulative_min_energy is not None
            else None,
        }

    def deserialize(self, data: dict[str, Any]) -> VQEProcess:
        return VQEProcess(
            iteration=data['iteration'],
            parameters=self._convert_to_numpy(data['parameters']),
            result=float64(data['result']),
            std=float64(data['std']),
            energy_delta=float64(data['energy_delta'])
            if data.get('energy_delta') is not None
            else None,
            parameter_delta_norm=float64(data['parameter_delta_norm'])
            if data.get('parameter_delta_norm') is not None
            else None,
            cumulative_min_energy=float64(data['cumulative_min_energy'])
            if data.get('cumulative_min_energy') is not None
            else None,
        )


class VQEInitialDataInterface(AvroInterfaceBase[VQEInitialData]):
    SCHEMA_NAME = 'vqe_initial'

    @property
    def schema(self) -> dict[str, Any]:
        schema = {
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
                {'name': 'default_shots', 'type': ['int', 'null']},
                {'name': 'ansatz_reps', 'type': 'int'},
                {'name': 'init_strategy', 'type': ['string', 'null'], 'default': 'random'},
                {'name': 'seed', 'type': ['null', 'int'], 'default': None},
                {'name': 'ansatz_name', 'type': ['null', 'string'], 'default': None},
                {'name': 'exact_estimator', 'type': 'boolean', 'default': False},
            ],
        }
        self.registry.register_schema(self.SCHEMA_NAME, deepcopy(schema))
        return schema

    def _serialize_hamiltonian(self, data: ndarray):
        serialized_data = []

        for label, complex_number in data:
            if isinstance(complex_number, (str, np.str_)):
                complex_number = complex(
                    complex_number.replace('(', '').replace(')', ''),
                )

            real_part = np.float64(complex_number.real)
            imaginary_part = np.float64(complex_number.imag)

            serialized_data.append(
                {'label': label, 'coefficients': {'real': real_part, 'imaginary': imaginary_part}}
            )

        return serialized_data

    def _deserialize_hamiltonian(self, data: list):
        return np.array(
            [
                (
                    term['label'],
                    complex(term['coefficients']['real'], term['coefficients']['imaginary']),
                )
                for term in data
            ],
            dtype=object,  # otherwise numpy coerces the (label, complex) tuples to strings
        )

    def _load_ansatz(self, qasm: str) -> QuantumCircuit:
        """Load the circuit so that its parameters keep their order.

        QASM turns θ[10] into _θ_10_, which sorts before _θ_2_. The circuit and the importer
        (qiskit_qasm3_import 0.6, for a gate's arguments) both go by the sorted names, so
        `optimal_parameters` would reach the wrong gates. With leading zeros the order holds.
        """
        return loads(re.sub(r'(?<=_θ_)\d+(?=_)', lambda index: index[0].zfill(6), qasm))

    def serialize(self, obj: VQEInitialData) -> dict[str, Any]:
        return {
            'backend': obj.backend,
            'num_qubits': obj.num_qubits,
            'hamiltonian': self._serialize_hamiltonian(obj.hamiltonian),
            'num_parameters': obj.num_parameters,
            'initial_parameters': self._convert_to_primitives(obj.initial_parameters),
            'optimizer': obj.optimizer,
            'ansatz': dumps(obj.ansatz),
            'ansatz_reps': obj.ansatz_reps,
            'noise_backend': obj.noise_backend,
            'default_shots': obj.default_shots,
            'init_strategy': obj.init_strategy,
            'seed': int(obj.seed) if obj.seed is not None else None,
            'ansatz_name': obj.ansatz_name,
            'exact_estimator': obj.exact_estimator,
        }

    def deserialize(self, data: dict[str, Any]) -> VQEInitialData:
        return VQEInitialData(
            backend=data['backend'],
            num_qubits=data['num_qubits'],
            hamiltonian=self._deserialize_hamiltonian(data['hamiltonian']),
            num_parameters=data['num_parameters'],
            initial_parameters=self._convert_to_numpy(data['initial_parameters']),
            optimizer=data['optimizer'],
            ansatz=self._load_ansatz(data['ansatz']),
            ansatz_reps=data['ansatz_reps'],
            noise_backend=data['noise_backend'],
            default_shots=data['default_shots'],
            init_strategy=data.get('init_strategy') or 'random',
            seed=data.get('seed'),
            ansatz_name=data.get('ansatz_name') or 'EfficientSU2',
            exact_estimator=data.get('exact_estimator', False),
        )


class VQEResultInterface(AvroInterfaceBase[VQEResult]):
    SCHEMA_NAME = 'vqe_result'

    def __init__(self, registry):
        super().__init__(registry)
        self.initial_data_interface = VQEInitialDataInterface(self.registry)
        self.process_interface = VQEProcessInterface(self.registry)

    @property
    def schema(self) -> dict[str, Any]:
        schema = {
            'type': 'record',
            'name': 'VQEResult',
            'fields': [
                {'name': 'initial_data', 'type': self.initial_data_interface.schema},
                {
                    'name': 'iteration_list',
                    'type': {'type': 'array', 'items': self.process_interface.schema},
                },
                {'name': 'minimum', 'type': 'double'},
                {'name': 'optimal_parameters', 'type': {'type': 'array', 'items': 'double'}},
                {'name': 'maxcv', 'type': ['null', 'double'], 'default': None},
                {'name': 'minimization_time', 'type': 'double'},
                {'name': 'nuclear_repulsion_energy', 'type': ['null', 'double'], 'default': None},
                {'name': 'success', 'type': ['null', 'boolean'], 'default': None},
                {'name': 'nfev', 'type': ['null', 'int'], 'default': None},
                {'name': 'nit', 'type': ['null', 'int'], 'default': None},
                {'name': 'core_energy', 'type': ['null', 'double'], 'default': None},
            ],
        }
        self.registry.register_schema(self.SCHEMA_NAME, deepcopy(schema))
        return schema

    def serialize(self, obj: VQEResult) -> dict[str, Any]:
        return {
            'initial_data': self.initial_data_interface.serialize(obj.initial_data),
            'iteration_list': [self.process_interface.serialize(p) for p in obj.iteration_list],
            'minimum': float(obj.minimum),
            'optimal_parameters': self._convert_to_primitives(obj.optimal_parameters),
            'maxcv': float(obj.maxcv) if obj.maxcv is not None else None,
            'minimization_time': float(obj.minimization_time),
            'nuclear_repulsion_energy': float(obj.nuclear_repulsion_energy)
            if obj.nuclear_repulsion_energy is not None
            else None,
            'success': bool(obj.success) if obj.success is not None else None,
            'nfev': int(obj.nfev) if obj.nfev is not None else None,
            'nit': int(obj.nit) if obj.nit is not None else None,
            'core_energy': float(obj.core_energy) if obj.core_energy is not None else None,
        }

    def deserialize(self, data: dict[str, Any]) -> VQEResult:
        return VQEResult(
            initial_data=self.initial_data_interface.deserialize(data['initial_data']),
            iteration_list=[self.process_interface.deserialize(p) for p in data['iteration_list']],
            minimum=float64(data['minimum']),
            optimal_parameters=self._convert_to_numpy(data['optimal_parameters']),
            maxcv=float64(data['maxcv']) if data.get('maxcv') is not None else None,
            minimization_time=float64(data['minimization_time']),
            nuclear_repulsion_energy=float64(data['nuclear_repulsion_energy'])
            if data.get('nuclear_repulsion_energy') is not None
            else None,
            success=bool(data['success']) if data.get('success') is not None else None,
            nfev=int(data['nfev']) if data.get('nfev') is not None else None,
            nit=int(data['nit']) if data.get('nit') is not None else None,
            core_energy=float64(data['core_energy'])
            if data.get('core_energy') is not None
            else None,
        )


class MoleculeInfoInterface(AvroInterfaceBase[MoleculeInfo]):
    SCHEMA_NAME = 'vqe_molecule'

    @property
    def schema(self) -> dict[str, Any]:
        schema = {
            'type': 'record',
            'name': 'MoleculeInfo',
            'namespace': 'quantum_pipeline',
            'fields': [
                {
                    'name': 'molecule_data',
                    'type': {
                        'type': 'record',
                        'name': 'MoleculeData',
                        'fields': [
                            {'name': 'symbols', 'type': {'type': 'array', 'items': 'string'}},
                            {
                                'name': 'coords',
                                'type': {
                                    'type': 'array',
                                    'items': {'type': 'array', 'items': 'double'},
                                },
                            },
                            {'name': 'multiplicity', 'type': 'int'},
                            {'name': 'charge', 'type': 'int'},
                            {'name': 'units', 'type': 'string'},
                            {
                                'name': 'masses',
                                'type': ['null', {'type': 'array', 'items': 'double'}],
                                'default': None,
                            },
                        ],
                    },
                }
            ],
        }
        self.registry.register_schema(self.SCHEMA_NAME, deepcopy(schema))
        return schema

    def serialize(self, obj: MoleculeInfo) -> dict[str, Any]:
        return {
            'molecule_data': {
                'symbols': self._convert_to_primitives(obj.symbols),
                'coords': self._convert_to_primitives(obj.coords),
                'multiplicity': obj.multiplicity,
                'charge': obj.charge,
                'units': obj.units.value.lower(),
                'masses': self._convert_to_primitives(obj.masses),
            }
        }

    def deserialize(self, data: dict[str, Any]) -> MoleculeInfo:
        mol = data['molecule_data']

        # nested; needs to be flattened
        coords = mol['coords']
        if coords and not isinstance(coords[0], list):
            coords = np.array(coords).reshape(-1, 3).tolist()

        masses = mol.get('masses')
        if masses is not None:
            masses = self._convert_to_numpy(masses)

        return MoleculeInfo(
            symbols=list(mol['symbols']),
            coords=coords,
            multiplicity=mol['multiplicity'],
            charge=mol['charge'],
            units=getattr(DistanceUnit, mol['units'].upper()),
            masses=masses,
        )


class VQEDecoratedResultInterface(AvroInterfaceBase[VQEDecoratedResult]):
    SCHEMA_NAME = 'experiment.vqe'

    def __init__(self, registry):
        super().__init__(registry)
        self.result_interface = VQEResultInterface(self.registry)
        self.molecule_interface = MoleculeInfoInterface(self.registry)

    @property
    def schema(self) -> dict[str, Any]:
        schema = {
            'type': 'record',
            'name': 'VQEDecoratedResult',
            'fields': [
                {'name': 'vqe_result', 'type': self.result_interface.schema},
                {'name': 'molecule', 'type': self.molecule_interface.schema},
                {'name': 'basis_set', 'type': 'string'},
                {'name': 'hamiltonian_time', 'type': 'double'},
                {'name': 'mapping_time', 'type': 'double'},
                {'name': 'vqe_time', 'type': 'double'},
                {'name': 'total_time', 'type': 'double'},
                {'name': 'molecule_id', 'type': 'int'},
                {'name': 'performance_start', 'type': ['null', 'string'], 'default': None},
                {'name': 'performance_end', 'type': ['null', 'string'], 'default': None},
                # records from before 3.2.0 have no such field; every one of them ran unscaled
                {'name': 'geometry_scale', 'type': 'double', 'default': 1.0},
            ],
        }
        self.registry.register_schema(self.SCHEMA_NAME, deepcopy(schema))
        return schema

    def serialize(self, obj: VQEDecoratedResult) -> dict[str, Any]:
        return {
            'vqe_result': self.result_interface.serialize(obj.vqe_result),
            'molecule': self.molecule_interface.serialize(obj.molecule),
            'basis_set': obj.basis_set,
            'hamiltonian_time': float(obj.hamiltonian_time),
            'mapping_time': float(obj.mapping_time),
            'vqe_time': float(obj.vqe_time),
            'total_time': float(obj.total_time),
            'molecule_id': obj.molecule_id,
            'performance_start': json.dumps(obj.performance_start)
            if obj.performance_start
            else None,
            'performance_end': json.dumps(obj.performance_end) if obj.performance_end else None,
            'geometry_scale': float(obj.geometry_scale),
        }

    def deserialize(self, data: dict[str, Any]) -> VQEDecoratedResult:
        # Deserialize performance data if present
        performance_start = None
        performance_end = None

        if data.get('performance_start'):
            try:
                performance_start = json.loads(data['performance_start'])
            except (json.JSONDecodeError, TypeError):
                performance_start = None

        if data.get('performance_end'):
            try:
                performance_end = json.loads(data['performance_end'])
            except (json.JSONDecodeError, TypeError):
                performance_end = None

        return VQEDecoratedResult(
            vqe_result=self.result_interface.deserialize(data['vqe_result']),
            molecule=self.molecule_interface.deserialize(data['molecule']),
            basis_set=data['basis_set'],
            hamiltonian_time=float64(data['hamiltonian_time']),
            mapping_time=float64(data['mapping_time']),
            vqe_time=float64(data['vqe_time']),
            total_time=float64(data['total_time']),
            molecule_id=int(data['molecule_id']),
            geometry_scale=float(data.get('geometry_scale', 1.0)),
            performance_start=performance_start,
            performance_end=performance_end,
        )
