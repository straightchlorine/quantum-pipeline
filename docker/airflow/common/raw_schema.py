"""Schema of the raw experiment records, the same for the JSON and the Avro files.

Unless given, Spark guesses it from the data. That guess changes with the data.
JSON sink writes 0.0 as 0, so a column of whole numbers became bigint, and a field
that was empty in every record became string.

An Avro read takes the schema of a single file, which can be too old to have every field.

Has to list every field the producer sends (`quantum_pipeline/stream/serialization/interfaces/vqe.py`);
a missing one is dropped without an error.
"""

import json

from pyspark.sql.types import ArrayType, StructType

RAW_SCHEMA = """
    molecule_id bigint,
    basis_set string,
    molecule struct<
        molecule_data: struct<
            symbols: array<string>,
            coords: array<array<double>>,
            multiplicity: bigint,
            charge: bigint,
            units: string,
            masses: array<double>
        >
    >,
    vqe_result struct<
        initial_data: struct<
            backend: string,
            num_qubits: bigint,
            hamiltonian: array<struct<
                label: string,
                coefficients: struct<real: double, imaginary: double>
            >>,
            num_parameters: bigint,
            initial_parameters: array<double>,
            optimizer: string,
            ansatz: string,
            noise_backend: string,
            default_shots: bigint,
            ansatz_reps: bigint,
            init_strategy: string,
            seed: bigint,
            ansatz_name: string,
            exact_estimator: boolean
        >,
        iteration_list: array<struct<
            iteration: bigint,
            parameters: array<double>,
            result: double,
            std: double,
            energy_delta: double,
            parameter_delta_norm: double,
            cumulative_min_energy: double
        >>,
        minimum: double,
        optimal_parameters: array<double>,
        maxcv: double,
        minimization_time: double,
        nuclear_repulsion_energy: double,
        success: boolean,
        nfev: bigint,
        nit: bigint,
        core_energy: double
    >,
    hamiltonian_time double,
    mapping_time double,
    vqe_time double,
    total_time double,
    performance_start string,
    performance_end string,
    geometry_scale double
"""


def _to_avro(spark_type, name):
    """Return the Avro type of `spark_type`, with every field and array item nullable.

    Nullable items are needed for more than missing values: Spark 4.0.2 rounds the doubles of an
    array to single precision without them.
    """
    if isinstance(spark_type, StructType):
        fields = [
            {'name': f.name, 'type': _to_avro(f.dataType, f'{name}_{f.name}'), 'default': None}
            for f in spark_type.fields
        ]
        return ['null', {'type': 'record', 'name': name, 'fields': fields}]

    if isinstance(spark_type, ArrayType):
        return ['null', {'type': 'array', 'items': _to_avro(spark_type.elementType, name)}]

    return ['null', spark_type.typeName()]


def avro_reader_schema():
    """Return RAW_SCHEMA as Avro JSON, for the `avroSchema` option. Needs a running session."""
    _null, record = _to_avro(StructType.fromDDL(RAW_SCHEMA), 'record')
    return json.dumps(record)
