---
title: "Avro Serialization and Schema Registry"
description: "How VQE results are encoded with Avro, registered in Schema Registry and sent through Kafka, with the schema layout, field types and how schema changes work."
---

# Serialization

How VQE results are serialized, transmitted through Kafka, and stored.

## Overview

Quantum Pipeline uses Apache Avro for **wire serialization** between the
Python producer and Kafka. This is an important distinction from v1.x, where
Avro was treated as the end-to-end data format. In the current architecture:

- **On the wire** (Python producer -> Kafka): Avro, using the Confluent wire
  format with Schema Registry for serialization and deserialization.
- **At rest** (Garage S3): depends on which connector writes the data.
  Redpanda Connect (default) decodes Avro via `schema_registry_decode` and
  writes JSON. Kafka Connect with `AvroConverter` writes Avro directly.
- **Spark reads**: both formats.
  [`read_experiments_by_topic()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/docker/airflow/scripts/quantum_incremental_processing.py)
  tries Avro first, then falls back to JSON, so it works regardless of
  which connector produced the files.

The default setup uses Redpanda Connect, which decodes to JSON at rest. If you
need Avro end-to-end (for example, to take advantage of schema evolution on the
storage layer), you can [configure redpanda](https://docs.redpanda.com/redpanda-connect/components/processors/avro/)
or swap in the Kafka Connect alternative, which uses the Confluent S3 sink with
`AvroConverter`. That path is an override compose file layered on top of the base
stack; for the exact two-file invocation, see
[Docker Compose - Confluent Kafka Connect](../deployment/docker-compose.md#alternative-confluent-kafka-connect).
Spark reads both formats with one fixed schema, so a run gets the same
`experiment_id` and the same column types from either one. Still, keep one connector
per warehouse: as soon as a topic has an Avro file, Spark no longer reads its JSON
files.

For general Avro concepts, see the [Apache Avro specification](https://avro.apache.org/docs/current/specification/).

## Schema Registry

Schema generation and lookup are two separate concerns. The producer always
generates and registers its schema; the lookup only reads.

```mermaid
graph TD
    PROD[Producer interface] -->|Build + register schema| SR[Schema Registry]
    PROD -->|Serialize| MSG[Avro payload with schema ID]

    LOOKUP[get_schema lookup] -->|Check cache| CACHE[In-Memory Cache]
    CACHE -->|Hit| USE[Return schema]
    CACHE -->|Miss| SR
    SR -->|Found| USE
    SR -->|Not found| ERR[Raise KeyError]

    style CACHE fill:#a5d6a7,color:#1b5e20
    style SR fill:#ffe082,color:#000
    style USE fill:#e8f5e9,color:#1b5e20
    style ERR fill:#ffcdd2,color:#b71c1c
```

On the producer side, each serialization interface builds its Avro schema from
its `schema` property and registers it with the registry on every access.
Registration is idempotent, so generation lives in the interface, not in the
registry. The registry's
[`get_schema()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/utils/schema_registry.py)
lookup only reads an existing schema: it checks the in-memory cache first, then
the Confluent Schema Registry, and raises `KeyError` if neither has it. It never
generates. See the
[Confluent Schema Registry documentation](https://docs.confluent.io/platform/current/schema-registry/)
for details on the registry API.

## Schema Structure

The top-level message is a
[`VQEDecoratedResult`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/structures/vqe_observation.py),
composed from nested types. Each type has its own Avro interface class in
[`stream/serialization/interfaces/vqe.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py).

```mermaid
graph LR
    VQE[VQEDecoratedResult] --> RESULT[VQEResult]
    VQE --> MOL[MoleculeInfo]
    VQE --> TIM[Timing Metrics]

    RESULT --> INIT[VQEInitialData]
    RESULT --> ITER[VQEProcess]
    RESULT --> OPT[Optimal Params]

    INIT --> HAM[HamiltonianTerms]
    HAM --> COEFF[ComplexNumber]

    style VQE fill:#c5cae9,color:#1a237e
    style RESULT fill:#b39ddb,color:#311b92
    style MOL fill:#b39ddb,color:#311b92
```

### VQEDecoratedResult (top-level)

| Field | Type | Description |
|---|---|---|
| `vqe_result` | VQEResult | Nested simulation result |
| `molecule` | MoleculeInfo | Molecule geometry and metadata |
| `basis_set` | string | Basis set used (e.g., `sto3g`) |
| `hamiltonian_time` | double | Time to build Hamiltonian (seconds) |
| `mapping_time` | double | Time for Jordan-Wigner mapping (seconds) |
| `vqe_time` | double | Time for VQE optimization (seconds) |
| `total_time` | double | Total wall time (seconds) |
| `molecule_id` | int | Index of molecule in input file |
| `performance_start` | string (nullable) | System metrics snapshot at start |
| `performance_end` | string (nullable) | System metrics snapshot at end |
| `geometry_scale` | double | The `--geometry-scale` of the run; `molecule` holds the scaled coordinates |

### VQEResult

| Field | Type | Description |
|---|---|---|
| `initial_data` | VQEInitialData | Backend, ansatz, initial parameters |
| `iteration_list` | array of VQEProcess | Per-evaluation energy and parameters |
| `minimum` | double | Lowest electronic energy found |
| `optimal_parameters` | array of double | Best parameter values |
| `maxcv` | double (nullable) | Maximum constraint violation |
| `minimization_time` | double | Optimization wall time (seconds) |
| `nuclear_repulsion_energy` | double (nullable) | Nuclear repulsion energy from PySCF |
| `success` | boolean (nullable) | Whether the run converged; false when the package stopped it |
| `nfev` | int (nullable) | Energy evaluations the run made, the length of `iteration_list` |
| `nit` | int (nullable) | Optimiser steps recorded, for every optimiser |
| `core_energy` | double (nullable) | Energy of the frozen core; null without `--freeze-core` |

The Kafka record leaves out the step rows, the wall time and gradient norm of each
row, the stop details, the exact, MP2 and Hartree-Fock energies, the final state, the outcome and `init_sigma`. See
[What a Run Records](../usage/configuration.md#what-a-run-records).

### VQEInitialData

| Field | Type | Description |
|---|---|---|
| `backend` | string | Simulator backend name |
| `num_qubits` | int | Number of qubits in circuit |
| `hamiltonian` | array of HamiltonianTerm | Pauli terms with complex coefficients |
| `num_parameters` | int | Number of ansatz parameters |
| `initial_parameters` | array of double | Starting parameter values |
| `optimizer` | string | Optimizer name (e.g., `L-BFGS-B`) |
| `ansatz` | string | QASM3 representation of ansatz circuit; see [Loading the ansatz](#loading-the-ansatz) |
| `noise_backend` | string | Noise model backend name; the sentinel string `undef` when no noise model is used |
| `default_shots` | int (nullable) | Number of measurement shots; NULL when the exact estimator is used |
| `ansatz_reps` | int | Ansatz repetition count |
| `init_strategy` | string (nullable) | `random` or `hf` |
| `seed` | int (nullable) | Random seed if set |
| `ansatz_name` | string (nullable) | Ansatz class name |
| `exact_estimator` | boolean | Whether expectation values were exact (no shot noise); default `false` |

### VQEProcess (per evaluation)

| Field | Type | Description |
|---|---|---|
| `iteration` | int | Evaluation number |
| `parameters` | array of double | Parameter values at this evaluation |
| `result` | double | Energy at this evaluation |
| `std` | double | Standard deviation of energy estimate |
| `energy_delta` | double (nullable) | Change from previous evaluation |
| `parameter_delta_norm` | double (nullable) | L2 norm of parameter change |
| `cumulative_min_energy` | double (nullable) | Best energy seen so far |

### MoleculeInfo

| Field | Type | Description |
|---|---|---|
| `molecule_data.symbols` | array of string | Atomic symbols |
| `molecule_data.coords` | array of array of double | 3D coordinates |
| `molecule_data.multiplicity` | int | Spin multiplicity |
| `molecule_data.charge` | int | Molecular charge |
| `molecule_data.units` | string | Coordinate units |
| `molecule_data.masses` | array of double (nullable) | Atomic masses |

For the full Avro JSON schema definitions, see the interface classes in
[`stream/serialization/interfaces/vqe.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py).

## Schema Evolution

The pipeline does not change the registry's default compatibility mode
(`BACKWARD`). On the wire, each message carries its schema ID in the Confluent
header, so consumers always know which version to use for decoding.

When a field is added to a dataclass, the corresponding interface's schema
property gets it with a default value. This keeps older and newer messages
decodable by the same consumer.

!!! info "Kafka Connect"

    If you switch to the Kafka Connect path with Avro at rest, keep the
    compatibility mode at `BACKWARD` or `FULL` so that Spark can read files
    written with different schema versions without issues. The default
    Redpanda Connect path writes JSON at rest. See the
    [Confluent Schema Evolution documentation](https://docs.confluent.io/platform/current/schema-registry/fundamentals/schema-evolution.html)
    for details on compatibility modes.

## Topic and Schema Naming

All VQE results go to a single Kafka topic: `experiment.vqe`. The schema is
registered under the subject `experiment.vqe-value` (the default
TopicNameStrategy).

Versions 1.x generated a separate topic per configuration, encoding molecule
ID, basis set, backend, and iteration count into the topic name. That made
consumer setup and topic management increasingly difficult as configurations
grew. The current single-topic approach keeps all results in one place.
Downstream filtering happens in Spark during feature extraction.

## Wire Format

Messages use the
[Confluent Wire Format](https://docs.confluent.io/platform/current/schema-registry/fundamentals/serdes-develop/index.html#wire-format):
a magic byte (`0x00`), a 4-byte schema ID, then the Avro binary payload.

**Producer side** -
[`to_avro_bytes()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py)
on `AvroInterfaceBase`:

1. Parses the schema dict into an Avro schema object
2. Writes the Confluent header (magic byte + 4-byte schema ID from the
   registry's cached `SchemaRecord.id`)
3. Serializes the object using `DatumWriter` and `BinaryEncoder`

**Consumer side** - depends on the connector:

- **Redpanda Connect** (default): `schema_registry_decode` reads the schema ID,
  fetches the schema from the registry, decodes the payload, and writes JSON.
- **Kafka Connect**: `AvroConverter` handles decoding internally and the S3 sink
  writes Avro files directly.

## Type Conversion

Avro does not natively support NumPy types or complex numbers. The
[`AvroInterfaceBase`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py)
handles conversion in both directions:

- **NumPy to Avro**:
  [`_convert_to_primitives()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py)
  converts `ndarray` to lists, NumPy ints/floats to Python native types.
- **Avro to NumPy**:
  [`_convert_to_numpy()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py)
  converts lists back to `ndarray`.
- **Complex numbers**: Hamiltonian coefficients are complex-valued.
  [`_serialize_hamiltonian()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py)
  splits each coefficient into `real` and `imaginary` fields.
  [`_deserialize_hamiltonian()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py)
  reconstructs `complex` values from these fields.

### Loading the ansatz

QASM has no numbered parameters, so `θ[10]` is stored as `_θ_10_`. Qiskit sorts these names as
text when it loads the circuit, and `_θ_10_` comes before `_θ_2_`. With more than ten parameters,
values given as a list then go to the wrong gates.

The Python consumer corrects this. If you load the `ansatz` text yourself, for example from the
`ansatz_info` table, add leading zeros to the numbers first, as
[`_load_ansatz()`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/stream/serialization/interfaces/vqe.py)
does.

## References

- [Apache Avro Specification](https://avro.apache.org/docs/current/specification/)
- [Confluent Schema Registry](https://docs.confluent.io/platform/current/schema-registry/)
- [Schema Evolution and Compatibility](https://docs.confluent.io/platform/current/schema-registry/fundamentals/schema-evolution.html)
- [Confluent Wire Format](https://docs.confluent.io/platform/current/schema-registry/fundamentals/serdes-develop/index.html#wire-format)
