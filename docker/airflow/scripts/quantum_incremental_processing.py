"""Incremental VQE experiment data -> feature tables in Iceberg format.

One run, for every topic directory under `S3_BUCKET_URL`:

1. Re-read every raw Avro/JSON file of the topic.
   TODO: add a watermark so the full re-read can be dropped.

2. Collapse records that share an `experiment_id` to one, then flatten
   into 9 feature tables (molecules, vqe_results, vqe_iterations, ...).
   Each table has derived key columns: `experiment_id` or an id built
   by plain string concatenation with the position of the row.

3. For each table, anti-join against the keys already in the Iceberg table
   and append only the rows whose key is absent.

4. After each write, tag the new snapshot `v_<batch>` / `v_incr_<batch>`.
"""

import logging
import sys
import uuid
from datetime import date, datetime, timezone
from functools import reduce
from operator import and_
from typing import NamedTuple

sys.path.insert(0, '/opt/airflow/dags')

from common.pipeline_config import CATALOG_FQN, S3_BUCKET_URL
from common.raw_schema import RAW_SCHEMA, avro_reader_schema
from common.spark_factory import create_spark_session
from pyspark.errors import AnalysisException
from pyspark.sql import Window
from pyspark.sql.functions import (
    array_join,
    coalesce,
    col,
    concat,
    concat_ws,
    explode,
    get_json_object,
    lit,
    posexplode,
    row_number,
    sha2,
    size,
    transform,
)

logger = logging.getLogger(__name__)

_APP_NAME = 'Quantum Pipeline Feature Processing'

# partition count the raw topic frame is repartitioned to right after the read;
# the raw files are many and small - 4 keeps the number of tasks from inflating
# NOTE: repartition() does a full shuffle
# could consider a coalesce() if the source gives more than 4 partitions.
# TODO: analyze it
_RAW_PARTITION_COUNT = 4


class BatchInfo(NamedTuple):
    """Identity of one job run, computed once in Python and shared by every table."""

    batch_id: str
    name: str
    timestamp: datetime
    date: date


class TransformResult(NamedTuple):
    """Output of `transform_quantum_data`.

    Attributes:
        tables: The 9 feature DataFrames, keyed by target table name.
        batch: Identity of this run.
        base_df: Persisted intermediate frame all tables derive from. The caller
            must `unpersist()` it once the tables are written.
    """

    tables: dict
    batch: BatchInfo
    base_df: object


def list_available_topics(spark, bucket_path):
    """List the topic directories directly under `bucket_path`.

    Exceptions from the storage layer (bad bucket, bad credentials, network)
    are NOT caught, so the Airflow task fails instead of "succeeding" with zero
    topics.

    Args:
        spark: SparkSession.
        bucket_path: S3 path that contains one sub-directory per topic.

    Returns:
        list: Topic (directory) names; empty if `bucket_path` does not exist or
        is not a directory.
    """
    # S3A filesystem settings defined in compose/spark-defaults.conf.
    # Credentials picked up from container env vars.
    fs = spark._jvm.org.apache.hadoop.fs.FileSystem.get(
        spark._jvm.java.net.URI.create(bucket_path), spark._jsc.hadoopConfiguration()
    )

    path = spark._jvm.org.apache.hadoop.fs.Path(bucket_path)

    if fs.exists(path) and fs.isDirectory(path):
        return [f.getPath().getName() for f in fs.listStatus(path) if f.isDirectory()]

    logger.warning('Path %s does not exist or is not a directory, no topics found', bucket_path)
    return []


def read_experiments_by_topic(spark, bucket_path, topic_name, num_partitions=None):
    """Read the raw experiment files of one topic directory, Avro first, JSON as fallback.

    Args:
        spark: SparkSession.
        bucket_path: S3 bucket path.
        topic_name: Name of the topic to read.
        num_partitions: Optional number of partitions for the dataframe.

    Returns:
        DataFrame: the topic data, cached because every table reads it.
    """
    topic_dir = f'{bucket_path}{topic_name}'

    avro = (
        spark.read.format('avro')
        # recursiveFileLookup covers the flat and the time-partitioned layout;
        # needed because S3A does not reliably support ** recursive globs
        .option('recursiveFileLookup', 'true')
        .option('pathGlobFilter', '*.avro')
    )

    # assume avro, fallback to json
    try:
        avro.load(topic_dir)
    except Exception:
        df = (
            spark.read.schema(RAW_SCHEMA)
            # a broken file or a field of another type stops the job; the default stores nulls
            .option('mode', 'FAILFAST')
            .option('recursiveFileLookup', 'true')
            .option('pathGlobFilter', '*.json')
            .json(topic_dir)
        )
    else:
        df = avro.option('avroSchema', avro_reader_schema()).load(topic_dir)

    if num_partitions:
        df = df.repartition(num_partitions)

    return df.cache()


# control-character separator; cannot appear in the records
_IDENTITY_SEPARATOR = '\u001f'


def _positive_zero(column, spark_type):
    """Turn every -0.0 inside a double-typed `column` into 0.0."""
    if spark_type == 'double':
        return column + lit(0.0)
    if spark_type == 'array<double>':
        return transform(column, lambda value: value + lit(0.0))
    if spark_type == 'array<array<double>>':
        return transform(column, lambda row: transform(row, lambda value: value + lit(0.0)))
    return column


def _as_text(column, spark_type):
    """Render one field as text for hashing: cast to `spark_type` first, NULL as ''."""
    typed = _positive_zero(column.cast(spark_type), spark_type)
    return coalesce(typed.cast('string'), lit(''))


def _experiment_identity():
    """Build the `experiment_id` column: sha256 over an ordered field list.

    Hash is built from:

    - `molecule_data`: symbols, coords, multiplicity, charge, units, masses
    - `basis_set`
    - `initial_data`: backend, num_qubits, hamiltonian (each term as
      `label:real:imaginary`), num_parameters, initial_parameters, optimizer,
      ansatz, ansatz_reps, noise_backend, default_shots, init_strategy, seed,
      ansatz_name, exact_estimator
    - `performance_start`, the only run-specific field the record has (a JSON
      snapshot with a timestamp, set only when performance monitoring was on)

    Returns:
        Column: 64-char hex sha256 digest.
    """
    molecule = col('molecule.molecule_data')
    initial = col('vqe_result.initial_data')

    hamiltonian = array_join(
        transform(
            initial['hamiltonian'],
            lambda term: concat_ws(
                ':',
                coalesce(term['label'], lit('')),
                _as_text(term['coefficients']['real'], 'double'),
                _as_text(term['coefficients']['imaginary'], 'double'),
            ),
        ),
        ',',
    )

    fields = [
        _as_text(molecule['symbols'], 'array<string>'),
        _as_text(molecule['coords'], 'array<array<double>>'),
        _as_text(molecule['multiplicity'], 'bigint'),
        _as_text(molecule['charge'], 'bigint'),
        _as_text(molecule['units'], 'string'),
        _as_text(molecule['masses'], 'array<double>'),
        _as_text(col('basis_set'), 'string'),
        _as_text(initial['backend'], 'string'),
        _as_text(initial['num_qubits'], 'bigint'),
        coalesce(hamiltonian, lit('')),
        _as_text(initial['num_parameters'], 'bigint'),
        _as_text(initial['initial_parameters'], 'array<double>'),
        _as_text(initial['optimizer'], 'string'),
        _as_text(initial['ansatz'], 'string'),
        _as_text(initial['ansatz_reps'], 'bigint'),
        _as_text(initial['noise_backend'], 'string'),
        _as_text(initial['default_shots'], 'bigint'),
        _as_text(initial['init_strategy'], 'string'),
        _as_text(initial['seed'], 'bigint'),
        _as_text(initial['ansatz_name'], 'string'),
        _as_text(initial['exact_estimator'], 'boolean'),
        _as_text(col('performance_start'), 'string'),
    ]
    return sha2(concat_ws(_IDENTITY_SEPARATOR, *fields), 256)


def _iteration_id():
    """Key of one optimizer step: `<experiment_id>_iter_<iteration_step>`."""
    return concat(col('experiment_id'), lit('_iter_'), col('iteration_step').cast('string'))


def add_metadata_columns(dataframe, processing_name):
    """Add `experiment_id` (see `_experiment_identity`) and the per-run metadata columns.

    Args:
        dataframe: Raw experiment DataFrame (nested Avro/JSON structure).
        processing_name: Name of the processing job.

    Returns:
        tuple: (DataFrame with `experiment_id`, `processing_timestamp`,
        `processing_date`, `processing_batch_id` and `processing_name` added,
        BatchInfo with the same values for the caller).
    """
    # One timestamp for the whole run, passed as literals below.
    # current_timestamp()/current_date() are re-evaluated once per query (one per
    # table write) - the 9 feature tables and the processing_metadata row could
    # each carry a different value.
    #
    # processing_date is an Iceberg partition column; it decides the storage layout.
    # Disagreement could split a single run across two date partitions. Subsequent
    # filtering by processing_date would silently miss the rows written after midnight.
    # TODO: think on it a bit - is it what is required?
    now = datetime.now(timezone.utc)
    batch = BatchInfo(
        # one id per job run, not a dedup key, so random is fine
        batch_id=str(uuid.uuid4()),
        name=processing_name,
        timestamp=now,
        date=now.date(),
    )

    df = (
        dataframe.withColumn('experiment_id', _experiment_identity())
        .withColumn('processing_timestamp', lit(batch.timestamp))
        .withColumn('processing_date', lit(batch.date))
        .withColumn('processing_batch_id', lit(batch.batch_id))
        .withColumn('processing_name', lit(batch.name))
    )
    return df, batch


def identify_new_records(spark, new_data_df, table_name, key_columns):
    """Return the rows of `new_data_df` whose key is not in the Iceberg table yet.

    The caller must have checked that the table exists and that `new_data_df`
    is not empty (see `process_incremental_data`).

    Args:
        spark: SparkSession.
        new_data_df: DataFrame containing potentially new data.
        table_name: Name of the table to check against.
        key_columns: List of column names that uniquely identify records.

    Returns:
        DataFrame: the rows of `new_data_df` that do not exist in the target table.
    """
    try:
        existing_keys = spark.sql(
            f'SELECT DISTINCT {", ".join(key_columns)} '  # noqa: S608
            f'FROM {CATALOG_FQN}.{table_name}'
        )
        # left_anti keeps the left rows with no match on the right;
        # comparing null-safe; if `=` was used a NULL key never matches
        match = reduce(and_, (new_data_df[k].eqNullSafe(existing_keys[k]) for k in key_columns))
        return new_data_df.join(existing_keys, on=match, how='left_anti')

    except Exception as e:
        raise RuntimeError(f'Error identifying new records: {e!s}') from e


def _tag_latest_snapshot(spark, table_name, version_tag):
    """Point the Iceberg tag `version_tag` at the newest snapshot of `table_name`.

    The write that just finished is the one with the latest `committed_at`.
    """
    snapshot_id = spark.sql(
        f'SELECT snapshot_id FROM {CATALOG_FQN}.{table_name}.snapshots '  # noqa: S608
        'ORDER BY committed_at DESC LIMIT 1'
    ).collect()[0][0]

    spark.sql(f"""
    ALTER TABLE {CATALOG_FQN}.{table_name}
    CREATE TAG {version_tag} AS OF VERSION {snapshot_id}
    """)


def _match_table_types(new_rows, table):
    """Cast the columns of `new_rows` to the types `table` already has, if no value changes.

    Tables from before 3.1.0 can have wrong types, because Spark guessed them from the first runs:
    string for a field that was empty, bigint for one that held only whole numbers. Iceberg refuses
    to change them.

    Raises:
        ValueError: If a value does not fit the type of its column.
    """
    table_types = dict(table.dtypes)
    differ = {
        name: table_types[name]
        for name, kind in new_rows.dtypes
        if table_types.get(name, kind) != kind
    }
    if not differ:
        return new_rows

    kinds = dict(new_rows.dtypes)
    unchanged = [
        col(name).try_cast(kind).try_cast(kinds[name]).eqNullSafe(col(name))
        for name, kind in differ.items()
    ]
    try:
        fits = new_rows.filter(~reduce(and_, unchanged)).isEmpty()
    except AnalysisException:  # no cast between the two types at all
        fits = False

    if not fits:
        raise ValueError(
            f'New rows do not fit the column types of the table ({differ}). The table was created '
            'before 3.1.0 with types guessed from its first runs. Drop the Iceberg tables and run '
            'the DAG again; see "Rebuild the Iceberg Tables" in the troubleshooting docs.'
        )

    return new_rows.withColumns({name: col(name).try_cast(kind) for name, kind in differ.items()})


def process_incremental_data(
    spark, new_data_df, table_name, key_columns, batch_id, partition_columns=None, comment=None
):
    """Write the rows of `new_data_df` that the target table does not have yet.

    Creates the table on the first run, appends afterwards, then tags the new
    snapshot so the run is identifiable (`v_<batch>` for first one, `v_incr_<batch>`
    for incremental ones).

    Args:
        spark: SparkSession.
        new_data_df: DataFrame containing potentially new data.
        table_name: Name of the target table.
        key_columns: List of column names that uniquely identify records.
        batch_id: `processing_batch_id` of this run, used to name the tag.
        partition_columns: Optional list of columns to partition by.
        comment: Optional table comment, only applied when the table is created.

    Returns:
        tuple: (version_tag, new_record_count), or (None, 0) when there was
        nothing to write: the input was empty or every key already exists.
    """
    # empty when run has no hamiltonian terms or iterations;
    # would result in an empty table and snapshot
    if new_data_df.isEmpty():
        logger.info('Input dataset is empty for %s', table_name)
        return None, 0

    batch_suffix = batch_id.replace('-', '')

    # with no table - nothing to anti-join against; first check
    if not spark.catalog.tableExists(f'{CATALOG_FQN}.{table_name}'):
        writer = new_data_df.write.format('iceberg').option('write-format', 'parquet')

        if partition_columns:
            writer = writer.partitionBy(*partition_columns)

        if comment:
            writer = writer.option('comment', comment)

        writer.mode('overwrite').saveAsTable(f'{CATALOG_FQN}.{table_name}')

        # permitting further appending
        # Iceberg rejects a write with a schema differing from the table
        spark.sql(f"""
        ALTER TABLE {CATALOG_FQN}.{table_name}
        SET TBLPROPERTIES ('write.spark.accept-any-schema'='true')
        """)

        logger.info('Created table: %s.%s', CATALOG_FQN, table_name)

        version_tag = f'v_{batch_suffix}'
        _tag_latest_snapshot(spark, table_name, version_tag)

        logger.info('Created version tag: %s for table %s', version_tag, table_name)

        return version_tag, new_data_df.count()

    truly_new_data = identify_new_records(spark, new_data_df, table_name, key_columns)

    new_record_count = truly_new_data.count()
    if new_record_count == 0:
        logger.info('No new records found for table %s', table_name)
        return None, 0

    truly_new_data = _match_table_types(truly_new_data, spark.table(f'{CATALOG_FQN}.{table_name}'))

    # mergeSchema - column that is new in the frame is added to the table
    # (old rows get null)
    # check-ordering - as versions change this script may contain columns in
    # another order
    (
        truly_new_data.writeTo(f'{CATALOG_FQN}.{table_name}')
        .option('mergeSchema', 'true')
        .option('check-ordering', 'false')
        .append()
    )

    logger.info('Appended %d new records to table %s', new_record_count, table_name)

    version_tag = f'v_incr_{batch_suffix}'
    _tag_latest_snapshot(spark, table_name, version_tag)

    logger.info('Created incremental version tag: %s for table %s', version_tag, table_name)

    return version_tag, new_record_count


def transform_quantum_data(df):
    """Flatten the raw experiment records into the feature tables.

    Args:
        df: Original dataframe with quantum simulation data.

    Returns:
        TransformResult: the 9 table frames, the run's BatchInfo and the
        persisted intermediate frame the caller has to `unpersist()`.
    """
    base_df, batch = add_metadata_columns(df, 'quantum_base_processing')

    base_df = base_df.select(
        col('experiment_id'),
        col('molecule_id'),
        col('basis_set'),
        col('vqe_result.initial_data').alias('initial_data'),
        col('vqe_result.iteration_list').alias('iteration_list'),
        col('vqe_result.minimum').alias('minimum_energy'),
        col('vqe_result.optimal_parameters').alias('optimal_parameters'),
        col('vqe_result.maxcv').alias('maxcv'),
        col('vqe_result.minimization_time').alias('minimization_time'),
        col('vqe_result.nuclear_repulsion_energy').alias('nuclear_repulsion_energy'),
        col('vqe_result.core_energy').alias('core_energy'),
        col('vqe_result.success').alias('success'),
        col('vqe_result.nfev').alias('nfev'),
        col('vqe_result.nit').alias('nit'),
        col('hamiltonian_time'),
        col('mapping_time'),
        col('vqe_time'),
        col('total_time'),
        col('performance_start'),
        col('performance_end'),
        col('molecule.molecule_data').alias('molecule_data'),
        # records from before 3.2.0 have no scale; every one of them ran at 1.0
        coalesce(col('geometry_scale'), lit(1.0)).alias('geometry_scale'),
        col('processing_timestamp'),
        col('processing_date'),
        col('processing_batch_id'),
        col('processing_name'),
    )

    # Since Redpanda Connect delivers at least once, raw file can arrive twice
    # and the same experiment_id would then appear in every table twice.
    # No reliable timestamp and copies with the same id might still differ in the
    # results.
    # dropDuplicates is arbitrary, so it's combined with row_number over fixed
    # ordering.
    one_per_experiment = Window.partitionBy('experiment_id').orderBy(
        col('total_time').desc(),
        col('minimum_energy').asc(),
        col('nfev').asc(),
        col('nit').asc(),
    )
    base_df = (
        base_df.withColumn('_copy_rank', row_number().over(one_per_experiment))
        .filter(col('_copy_rank') == 1)
        .drop('_copy_rank')
    )

    # Every table below derives from base_df.
    # base_df holds the experiment_id hash; persist in order to keep it from
    # recomputing.
    base_df = base_df.persist()

    df_molecule = base_df.select(
        col('experiment_id'),
        col('molecule_id'),
        col('molecule_data.symbols').alias('atom_symbols'),
        # TODO: molecule_name = array_join(symbols), shared by geometries and charge states
        array_join(col('molecule_data.symbols'), '').alias('molecule_name'),
        col('molecule_data.coords').alias('coordinates'),
        col('molecule_data.multiplicity').alias('multiplicity'),
        col('molecule_data.charge').alias('charge'),
        col('molecule_data.units').alias('coordinate_units'),
        col('molecule_data.masses').alias('atomic_masses'),
        col('processing_timestamp'),
        col('processing_date'),
        col('processing_batch_id'),
        col('processing_name'),
    )

    df_ansatz = base_df.select(
        col('experiment_id'),
        col('molecule_id'),
        col('basis_set'),
        col('initial_data.ansatz').alias('ansatz'),
        col('initial_data.ansatz_reps').alias('ansatz_reps'),
        # TODO: these defaults fill ansatz_name/init_strategy when the record has NULL there
        coalesce(col('initial_data.ansatz_name'), lit('EfficientSU2')).alias('ansatz_name'),
        coalesce(col('initial_data.init_strategy'), lit('random')).alias('init_strategy'),
        col('processing_timestamp'),
        col('processing_date'),
        col('processing_batch_id'),
        col('processing_name'),
    )

    df_metrics = base_df.select(
        col('experiment_id'),
        col('molecule_id'),
        col('basis_set'),
        col('hamiltonian_time'),
        col('mapping_time'),
        col('vqe_time'),
        col('total_time'),
        col('minimization_time'),
        (col('hamiltonian_time') + col('mapping_time') + col('vqe_time')).alias(
            'computed_total_time'
        ),
        col('performance_start'),
        col('performance_end'),
        get_json_object(col('performance_start'), '$.container_type').alias('container_type'),
        col('processing_timestamp'),
        col('processing_date'),
        col('processing_batch_id'),
        col('processing_name'),
    )

    df_vqe = base_df.select(
        col('experiment_id'),
        col('molecule_id'),
        col('basis_set'),
        col('initial_data.backend').alias('backend'),
        # The Aer backend name is identical for both cards
        # (aer_simulator_statevector_gpu).
        # It's the container type the run reported within the performance snapshot.
        get_json_object(col('performance_start'), '$.container_type').alias('container_type'),
        col('initial_data.num_qubits').alias('num_qubits'),
        col('initial_data.optimizer').alias('optimizer'),
        col('initial_data.noise_backend').alias('noise_backend'),
        col('initial_data.default_shots').alias('default_shots'),
        coalesce(col('initial_data.exact_estimator'), lit(False)).alias('exact_estimator'),
        col('initial_data.ansatz_reps').alias('ansatz_reps'),
        # TODO: these defaults fill ansatz_name/init_strategy when the record has NULL there
        coalesce(col('initial_data.ansatz_name'), lit('EfficientSU2')).alias('ansatz_name'),
        coalesce(col('initial_data.init_strategy'), lit('random')).alias('init_strategy'),
        col('initial_data.seed').alias('seed'),
        col('geometry_scale'),
        col('minimum_energy'),
        # minimum_energy is electronic here, but the Prometheus metric of that name is the total.
        # total_energy is null for the rows written before 3.1.0.
        (
            col('minimum_energy')
            + coalesce(col('nuclear_repulsion_energy'), lit(0.0))
            + coalesce(col('core_energy'), lit(0.0))
        ).alias('total_energy'),
        col('maxcv'),
        col('nuclear_repulsion_energy'),
        col('core_energy'),
        col('success'),
        col('nfev'),
        col('nit'),
        size(col('iteration_list')).alias('total_iterations'),
        col('processing_timestamp'),
        col('processing_date'),
        col('processing_batch_id'),
        col('processing_name'),
    )

    # posexplode keeps the position in the parameter vector, determining
    # which gate the value belongs to; also makes id unique
    df_initial_parameters = base_df.select(
        col('experiment_id'),
        col('molecule_id'),
        col('basis_set'),
        col('initial_data.backend').alias('backend'),
        col('initial_data.num_qubits').alias('num_qubits'),
        posexplode(col('initial_data.initial_parameters')).alias(
            'parameter_index', 'initial_parameter_value'
        ),
        col('processing_timestamp'),
        col('processing_date'),
        col('processing_batch_id'),
        col('processing_name'),
    ).withColumn(
        'parameter_id',
        concat(col('experiment_id'), lit('_init_'), col('parameter_index').cast('string')),
    )

    df_optimal_parameters = base_df.select(
        col('experiment_id'),
        col('molecule_id'),
        col('basis_set'),
        col('initial_data.backend').alias('backend'),
        col('initial_data.num_qubits').alias('num_qubits'),
        posexplode(col('optimal_parameters')).alias('parameter_index', 'optimal_parameter_value'),
        col('processing_timestamp'),
        col('processing_date'),
        col('processing_batch_id'),
        col('processing_name'),
    ).withColumn(
        'parameter_id',
        concat(col('experiment_id'), lit('_opt_'), col('parameter_index').cast('string')),
    )

    # One row per (experiment, step) is kept.
    # Since base_df already has one record per experiment, this guards a run
    # that reports the same step twice: the steps would repeat the same
    # iteration_id inside one batch.
    df_iterations = (
        base_df.select(
            col('experiment_id'),
            col('molecule_id'),
            col('basis_set'),
            col('initial_data.backend').alias('backend'),
            col('initial_data.num_qubits').alias('num_qubits'),
            explode(col('iteration_list')).alias('iteration'),
            col('processing_timestamp'),
            col('processing_date'),
            col('processing_batch_id'),
            col('processing_name'),
        )
        .select(
            col('experiment_id'),
            col('molecule_id'),
            col('basis_set'),
            col('backend'),
            col('num_qubits'),
            col('iteration.iteration').alias('iteration_step'),
            col('iteration.result').alias('iteration_energy'),
            col('iteration.std').alias('energy_std_dev'),
            col('iteration.energy_delta').alias('energy_delta'),
            col('iteration.parameter_delta_norm').alias('parameter_delta_norm'),
            col('iteration.cumulative_min_energy').alias('cumulative_min_energy'),
            col('processing_timestamp'),
            col('processing_date'),
            col('processing_batch_id'),
            col('processing_name'),
        )
        .withColumn('iteration_id', _iteration_id())
        .dropDuplicates(['experiment_id', 'iteration_step'])
    )

    df_iteration_parameters = (
        base_df.select(
            col('experiment_id'),
            col('molecule_id'),
            col('basis_set'),
            col('initial_data.backend').alias('backend'),
            col('initial_data.num_qubits').alias('num_qubits'),
            explode(col('iteration_list')).alias('iteration'),
            col('processing_timestamp'),
            col('processing_date'),
            col('processing_batch_id'),
            col('processing_name'),
        )
        .select(
            col('experiment_id'),
            col('molecule_id'),
            col('basis_set'),
            col('backend'),
            col('num_qubits'),
            col('iteration.iteration').alias('iteration_step'),
            posexplode(col('iteration.parameters')).alias('parameter_index', 'parameter_value'),
            col('processing_timestamp'),
            col('processing_date'),
            col('processing_batch_id'),
            col('processing_name'),
        )
        .withColumn('iteration_id', _iteration_id())
        .withColumn(
            'parameter_id',
            concat(col('iteration_id'), lit('_p'), col('parameter_index').cast('string')),
        )
    )

    df_hamiltonian = (
        base_df.select(
            col('experiment_id'),
            col('molecule_id'),
            col('basis_set'),
            col('initial_data.backend').alias('backend'),
            posexplode(col('initial_data.hamiltonian')).alias('term_index', 'hamiltonian_term'),
            col('processing_timestamp'),
            col('processing_date'),
            col('processing_batch_id'),
            col('processing_name'),
        )
        .select(
            col('experiment_id'),
            col('molecule_id'),
            col('basis_set'),
            col('backend'),
            col('term_index'),
            col('hamiltonian_term.label').alias('term_label'),
            col('hamiltonian_term.coefficients.real').alias('coeff_real'),
            col('hamiltonian_term.coefficients.imaginary').alias('coeff_imag'),
            col('processing_timestamp'),
            col('processing_date'),
            col('processing_batch_id'),
            col('processing_name'),
        )
        .withColumn(
            'term_id',
            concat(col('experiment_id'), lit('_term_'), col('term_index').cast('string')),
        )
    )

    tables = {
        'molecules': df_molecule,
        'ansatz_info': df_ansatz,
        'performance_metrics': df_metrics,
        'vqe_results': df_vqe,
        'initial_parameters': df_initial_parameters,
        'optimal_parameters': df_optimal_parameters,
        'vqe_iterations': df_iterations,
        'iteration_parameters': df_iteration_parameters,
        'hamiltonian_terms': df_hamiltonian,
    }
    return TransformResult(tables=tables, batch=batch, base_df=base_df)


def create_metadata_table_if_not_exists(spark):
    spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {CATALOG_FQN}.processing_metadata (
        processing_batch_id STRING,
        processing_name STRING,
        processing_timestamp TIMESTAMP,
        processing_date DATE,
        table_names ARRAY<STRING>,
        table_versions ARRAY<STRING>,
        record_counts ARRAY<BIGINT>,
        source_data_info STRING
    ) USING iceberg
    """)


def update_metadata_table(spark, batch, results, source_info):
    """Append one row to `processing_metadata` describing this run.

    Args:
        spark: SparkSession.
        batch: BatchInfo of this run (same values as in the written tables).
        results: dict of table name -> (version_tag or None, record_count).
        source_info: Free-text description of the data source.
    """
    processing_info = spark.createDataFrame(
        [
            {
                'processing_batch_id': batch.batch_id,
                'processing_name': batch.name,
                'processing_timestamp': batch.timestamp,
                'processing_date': batch.date,
                'table_names': list(results),
                'table_versions': [tag or 'no_changes' for tag, _ in results.values()],
                'record_counts': [count for _, count in results.values()],
                'source_data_info': source_info,
            }
        ]
    )

    processing_info.write.format('iceberg').mode('append').saveAsTable(
        f'{CATALOG_FQN}.processing_metadata'
    )

    logger.info('Updated metadata table with processing batch %s', batch.batch_id)


def get_table_configs():
    """Returns the configuration for each table."""
    # molecule_id is no part of a key: it is the position in the molecule file, so the same
    # experiment run from another file would count as new
    return {
        'molecules': {
            'key_columns': ['experiment_id'],
            'partition_columns': ['processing_date'],
            'comment': 'Molecule information for quantum simulations',
        },
        'ansatz_info': {
            'key_columns': ['experiment_id'],
            'partition_columns': ['processing_date', 'basis_set'],
            'comment': 'Ansatz configurations for quantum simulations',
        },
        'performance_metrics': {
            'key_columns': ['experiment_id'],
            'partition_columns': ['processing_date', 'basis_set'],
            'comment': 'Performance metrics for quantum simulations',
        },
        'vqe_results': {
            'key_columns': ['experiment_id'],
            'partition_columns': ['processing_date', 'basis_set', 'backend'],
            'comment': 'VQE optimization results for quantum simulations',
        },
        'initial_parameters': {
            'key_columns': ['parameter_id'],
            'partition_columns': ['processing_date', 'basis_set'],
            'comment': 'Initial parameters for VQE optimization',
        },
        'optimal_parameters': {
            'key_columns': ['parameter_id'],
            'partition_columns': ['processing_date', 'basis_set'],
            'comment': 'Optimal parameters found by VQE optimization',
        },
        'vqe_iterations': {
            'key_columns': ['iteration_id'],
            'partition_columns': ['processing_date', 'basis_set', 'backend'],
            'comment': 'VQE optimization iterations and energy values',
        },
        'iteration_parameters': {
            'key_columns': ['parameter_id'],
            'partition_columns': ['processing_date', 'basis_set'],
            'comment': 'Parameters at each iteration of VQE optimization',
        },
        'hamiltonian_terms': {
            'key_columns': ['term_id'],
            'partition_columns': ['processing_date', 'basis_set', 'backend'],
            'comment': 'Hamiltonian terms for quantum simulations',
        },
    }


def process_experiments_incrementally(spark, df, topic_name=None):
    """Write all feature tables of one topic and record the run in the metadata table.

    Args:
        spark: SparkSession.
        df: Original dataframe with quantum simulation data.
        topic_name: Optional name of the topic being processed.

    Returns:
        dict: Table name -> number of new records written (0 if nothing changed).
    """
    create_metadata_table_if_not_exists(spark)

    transformed = transform_quantum_data(df)
    try:
        results = {}
        for table_name, config in get_table_configs().items():
            logger.info('Processing table: %s', table_name)
            results[table_name] = process_incremental_data(
                spark,
                transformed.tables[table_name],
                table_name,
                config['key_columns'],
                transformed.batch.batch_id,
                config['partition_columns'],
                config['comment'],
            )

        source_info = 'Incremental VQE simulation data processing' + (
            f' from topic {topic_name}' if topic_name else ''
        )
        update_metadata_table(spark, transformed.batch, results, source_info)
    finally:
        transformed.base_df.unpersist()

    logger.info('Incremental processing completed!')

    counts = {table: count for table, (_, count) in results.items()}

    processed_count = sum(1 for c in counts.values() if c > 0)
    logger.info(
        'Volume check: %d/%d tables received new records this batch',
        processed_count,
        len(counts),
    )

    logger.info(
        'Table row counts this batch: %s', ', '.join(f'{t}={c}' for t, c in counts.items())
    )

    iter_count = counts['vqe_iterations']
    results_count = counts['vqe_results']
    if results_count > 0 and iter_count < results_count:
        logger.warning(
            'Volume mismatch: vqe_iterations (%d) < vqe_results (%d) - '
            'possible truncated Kafka events for this batch',
            iter_count,
            results_count,
        )

    return counts


def check_for_new_data(spark, topic, bucket_path):
    """Read a topic and return its DataFrame unless it holds no records.

    Args:
        spark: SparkSession.
        topic: Topic name to read.
        bucket_path: S3 path that contains the topic directories.

    Returns:
        DataFrame: the (cached) topic data, or None if the topic is empty.
    """
    logger.info('Processing topic: %s', topic)

    df = read_experiments_by_topic(spark, bucket_path, topic, num_partitions=_RAW_PARTITION_COUNT)

    if df.isEmpty():
        logger.info('No data available in topic %s', topic)
        return None

    return df


def main():
    """Main entry point for the quantum feature processing script."""
    # spark-submit doesn't configure logging; root logger defaults to WARNING,
    # so without this logger.info is dropped.
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s'
    )

    spark = create_spark_session(_APP_NAME)

    try:
        bucket_path = S3_BUCKET_URL

        for topic in list_available_topics(spark, bucket_path):
            logger.info('Found topic: %s', topic)

            df = check_for_new_data(spark, topic, bucket_path)

            if df is None:
                logger.info('No new data in topic %s, skipping.', topic)
                continue

            results = process_experiments_incrementally(spark, df, topic)

            logger.info('Processing Summary for topic %s:', topic)
            for table, count in results.items():
                logger.info('%s: %d new records processed', table, count)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
