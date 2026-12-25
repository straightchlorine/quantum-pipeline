"""The Spark job that turns raw experiment records into the feature tables."""

import json
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import avro.schema
import pytest

from quantum_pipeline.stream.serialization.interfaces.vqe import VQEDecoratedResultInterface

# docker/airflow is on the path so `common.*` resolves like it does in the Airflow container
_AIRFLOW_DIR = Path(__file__).parents[2] / 'docker' / 'airflow'
sys.path.insert(0, str(_AIRFLOW_DIR))
sys.path.insert(0, str(_AIRFLOW_DIR / 'scripts'))

from common.raw_schema import RAW_SCHEMA, avro_reader_schema  # noqa: E402
from quantum_incremental_processing import (  # noqa: E402
    _match_table_types,
    add_metadata_columns,
    get_table_configs,
    identify_new_records,
    list_available_topics,
    read_experiments_by_topic,
    transform_quantum_data,
)

# the Avro files have int where the raw schema has bigint
AVRO_SCHEMA = RAW_SCHEMA.replace('bigint', 'int')


def _record(initial=None, result=None, molecule=None, **top_level):
    """One raw record; `initial`, `result` and `molecule` change fields of the nested parts."""
    return {
        'molecule_id': 3,
        'basis_set': 'sto3g',
        'hamiltonian_time': 1.0,
        'mapping_time': 0.5,
        'vqe_time': 10.0,
        'total_time': 11.75,
        'performance_start': '{"container_type": "gpu1", "timestamp": "10:00"}',
        'performance_end': '{"timestamp": "10:05"}',
        'geometry_scale': 1.25,
        'molecule': {
            'molecule_data': {
                'symbols': ['Li', 'H'],
                'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
                'multiplicity': 1,
                'charge': 0,
                'units': 'angstrom',
                'masses': [6.94, 1.008],
                **(molecule or {}),
            }
        },
        'vqe_result': {
            'initial_data': {
                'backend': 'aer_simulator',
                'num_qubits': 4,
                'hamiltonian': [
                    {'label': 'II', 'coefficients': {'real': -1.0, 'imaginary': 0.25}},
                    {'label': 'ZI', 'coefficients': {'real': 0.5, 'imaginary': 0.0}},
                ],
                'num_parameters': 2,
                'initial_parameters': [0.1, 0.2],
                'optimizer': 'L-BFGS-B',
                'ansatz': 'OPENQASM 3.0;',
                'noise_backend': 'undef',
                'default_shots': 1024,
                'ansatz_reps': 2,
                'init_strategy': 'hf',
                'seed': 42,
                'ansatz_name': 'RealAmplitudes',
                'exact_estimator': True,
                **(initial or {}),
            },
            'iteration_list': [
                {
                    'iteration': 1,
                    'parameters': [0.1, 0.2],
                    'result': -1.1,
                    'std': 0.02,
                    'energy_delta': None,
                    'parameter_delta_norm': None,
                    'cumulative_min_energy': -1.1,
                },
                {
                    'iteration': 2,
                    'parameters': [0.15, 0.25],
                    'result': -1.15,
                    'std': 0.01,
                    'energy_delta': -0.05,
                    'parameter_delta_norm': 0.07,
                    'cumulative_min_energy': -1.15,
                },
            ],
            'minimum': -1.15,
            'optimal_parameters': [0.16, 0.26],
            'maxcv': 0.001,
            'minimization_time': 9.5,
            'nuclear_repulsion_energy': 0.75,
            'success': True,
            'nfev': 20,
            'nit': 3,
            'core_energy': -7.75,
            **(result or {}),
        },
        **top_level,
    }


def _frame(spark, *records, schema=AVRO_SCHEMA):
    return spark.createDataFrame(list(records), schema=schema)


def _tables(df):
    return transform_quantum_data(df).tables


def _ids(df):
    """The experiment ids of the raw records, one per record."""
    return [row[0] for row in add_metadata_columns(df, '')[0].select('experiment_id').collect()]


@pytest.fixture(scope='session')
def transformed(spark):
    return _tables(_frame(spark, _record()))


RUN = {'molecule_id': 3, 'basis_set': 'sto3g'}
SETUP = {**RUN, 'backend': 'aer_simulator', 'num_qubits': 4}
STEPS = [
    {**SETUP, 'iteration_id': 'ID_iter_1', 'iteration_step': 1},
    {**SETUP, 'iteration_id': 'ID_iter_2', 'iteration_step': 2},
]
EXPECTED = {
    'molecules': [
        {
            'molecule_id': 3,
            'atom_symbols': ['Li', 'H'],
            'molecule_name': 'LiH',
            'coordinates': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
            'multiplicity': 1,
            'charge': 0,
            'coordinate_units': 'angstrom',
            'atomic_masses': [6.94, 1.008],
        }
    ],
    'ansatz_info': [
        {
            **RUN,
            'ansatz': 'OPENQASM 3.0;',
            'ansatz_reps': 2,
            'ansatz_name': 'RealAmplitudes',
            'init_strategy': 'hf',
        }
    ],
    'performance_metrics': [
        {
            **RUN,
            'hamiltonian_time': 1.0,
            'mapping_time': 0.5,
            'vqe_time': 10.0,
            'total_time': 11.75,
            'minimization_time': 9.5,
            'computed_total_time': 11.5,
            'performance_start': '{"container_type": "gpu1", "timestamp": "10:00"}',
            'performance_end': '{"timestamp": "10:05"}',
            'container_type': 'gpu1',
        }
    ],
    'vqe_results': [
        {
            **SETUP,
            'container_type': 'gpu1',
            'optimizer': 'L-BFGS-B',
            'noise_backend': 'undef',
            'default_shots': 1024,
            'exact_estimator': True,
            'ansatz_reps': 2,
            'ansatz_name': 'RealAmplitudes',
            'init_strategy': 'hf',
            'seed': 42,
            'geometry_scale': 1.25,
            'minimum_energy': -1.15,
            'total_energy': pytest.approx(-1.15 + 0.75 - 7.75),
            'maxcv': 0.001,
            'nuclear_repulsion_energy': 0.75,
            'core_energy': -7.75,
            'success': True,
            'nfev': 20,
            'nit': 3,
            'total_iterations': 2,
        }
    ],
    'initial_parameters': [
        {**SETUP, 'parameter_id': 'ID_init_0', 'parameter_index': 0, 'initial_parameter_value': 0.1},
        {**SETUP, 'parameter_id': 'ID_init_1', 'parameter_index': 1, 'initial_parameter_value': 0.2},
    ],
    'optimal_parameters': [
        {**SETUP, 'parameter_id': 'ID_opt_0', 'parameter_index': 0, 'optimal_parameter_value': 0.16},
        {**SETUP, 'parameter_id': 'ID_opt_1', 'parameter_index': 1, 'optimal_parameter_value': 0.26},
    ],
    'vqe_iterations': [
        {
            **STEPS[0],
            'iteration_energy': -1.1,
            'energy_std_dev': 0.02,
            'energy_delta': None,
            'parameter_delta_norm': None,
            'cumulative_min_energy': -1.1,
        },
        {
            **STEPS[1],
            'iteration_energy': -1.15,
            'energy_std_dev': 0.01,
            'energy_delta': -0.05,
            'parameter_delta_norm': 0.07,
            'cumulative_min_energy': -1.15,
        },
    ],
    'iteration_parameters': [
        {**step, 'parameter_id': f'{step["iteration_id"]}_p{i}', 'parameter_index': i, 'parameter_value': value}
        for step, values in zip(STEPS, ([0.1, 0.2], [0.15, 0.25]), strict=True)
        for i, value in enumerate(values)
    ],
    'hamiltonian_terms': [
        {
            **RUN,
            'backend': 'aer_simulator',
            'term_id': f'ID_term_{i}',
            'term_index': i,
            'term_label': label,
            'coeff_real': real,
            'coeff_imag': imaginary,
        }
        for i, (label, real, imaginary) in enumerate([('II', -1.0, 0.25), ('ZI', 0.5, 0.0)])
    ],
}  # fmt: skip


class TestTables:
    @pytest.mark.parametrize('name', EXPECTED)
    def test_every_value_of_every_row(self, transformed, name):
        """The id of the experiment, a hash, reads as ID here."""
        rows = [row.asDict() for row in transformed[name].collect()]

        experiment_id = transformed['vqe_results'].first()['experiment_id']
        assert {row.pop('experiment_id') for row in rows} == {experiment_id}
        for row in rows:
            assert row.pop('processing_name') == 'quantum_base_processing'
            for column in ('processing_timestamp', 'processing_date', 'processing_batch_id'):
                del row[column]  # see test_all_tables_carry_the_same_batch
            for column in ('iteration_id', 'parameter_id', 'term_id'):
                if column in row:
                    row[column] = row[column].replace(experiment_id, 'ID')

        key = next((k for k in ('parameter_id', 'iteration_id', 'term_id') if k in rows[0]), None)
        assert sorted(rows, key=lambda row: row.get(key) or '') == EXPECTED[name]

    def test_there_is_a_config_for_every_table(self, transformed):
        assert get_table_configs().keys() == transformed.keys() == EXPECTED.keys()

    def test_absent_values(self, spark):
        """Those with a default in the message schema get it, the others stay empty."""
        optional = ('nuclear_repulsion_energy', 'core_energy', 'success', 'nfev', 'nit', 'maxcv')
        record = _record(
            initial=dict.fromkeys(('init_strategy', 'ansatz_name', 'exact_estimator', 'seed')),
            result=dict.fromkeys(optional),
            geometry_scale=None,
            performance_start=None,
            performance_end=None,
        )

        tables = _tables(_frame(spark, record))

        results = tables['vqe_results'].first().asDict()
        assert (results['init_strategy'], results['ansatz_name']) == ('random', 'EfficientSU2')
        assert (results['exact_estimator'], results['geometry_scale']) == (False, 1.0)
        assert results['total_energy'] == -1.15
        assert {name: results[name] for name in (*optional, 'seed', 'container_type')} == (
            dict.fromkeys((*optional, 'seed', 'container_type'))
        )
        ansatz = tables['ansatz_info'].first()
        assert (ansatz['init_strategy'], ansatz['ansatz_name']) == ('random', 'EfficientSU2')
        metrics = tables['performance_metrics'].first()
        assert (metrics['performance_start'], metrics['performance_end']) == (None, None)

    def test_all_tables_carry_the_same_batch(self, spark):
        """Otherwise a run that crosses midnight would be split over two partitions."""
        result = transform_quantum_data(_frame(spark, _record()))

        columns = ('processing_timestamp', 'processing_date', 'processing_batch_id')
        batches = {
            tuple(row)
            for table in result.tables.values()
            for row in table.select(*columns).collect()
        }

        assert len(batches) == 1
        assert batches.pop()[1:] == (result.batch.date, result.batch.batch_id)


class TestExperimentId:
    def test_every_input_of_the_run_is_part_of_it(self, spark):
        other_term = [{'label': 'II', 'coefficients': {'real': -1.0, 'imaginary': 0.0}}]
        changes = [
            {},
            {'basis_set': 'cc-pvdz'},
            {'performance_start': '{"container_type": "gpu1", "timestamp": "11:00"}'},
            {'performance_start': None},
            {'molecule': {'symbols': ['H', 'Li']}},
            {'molecule': {'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]]}},
            {'molecule': {'multiplicity': 3}},
            {'molecule': {'charge': 1}},
            {'molecule': {'units': 'bohr'}},
            {'molecule': {'masses': [7.0, 1.008]}},
            {'initial': {'backend': 'other'}},
            {'initial': {'num_qubits': 5}},
            {'initial': {'hamiltonian': other_term}},
            {'initial': {'num_parameters': 3}},
            {'initial': {'initial_parameters': [0.1, 0.3]}},
            {'initial': {'optimizer': 'COBYLA'}},
            {'initial': {'ansatz': 'OPENQASM 3.1;'}},
            {'initial': {'ansatz_reps': 3}},
            {'initial': {'noise_backend': 'ibm'}},
            {'initial': {'default_shots': None}},
            {'initial': {'init_strategy': 'random'}},
            {'initial': {'seed': 43}},
            {'initial': {'ansatz_name': 'EfficientSU2'}},
            {'initial': {'exact_estimator': False}},
        ]

        ids = _ids(_frame(spark, *(_record(**change) for change in changes)))

        assert len(set(ids)) == len(changes)
        assert all(re.fullmatch('[0-9a-f]{64}', experiment_id) for experiment_id in ids)

    def test_it_stays_the_same_from_release_to_release(self, spark):
        """With another id every old run would count as new and be stored a second time."""
        assert _ids(_frame(spark, _record())) == [
            'd27a5052d0c3ba52ba832c7b31b13be041ef1053c97fb2287cbf12ddc657e852'
        ]

    def test_results_and_the_place_in_the_file_are_not(self, spark):
        rerun = _record(
            result={'minimum': -0.5, 'nfev': 99},
            total_time=99.0,
            performance_end='{}',
            molecule_id=7,
        )

        assert len(set(_ids(_frame(spark, _record(), rerun)))) == 1

    def test_json_and_avro_give_the_same_one(self, spark):
        """JSON has long for int, and Spark reads its `-0` as 0.0, where Avro keeps -0.0."""
        record = _record(
            initial={
                'hamiltonian': [
                    {'label': 'II', 'coefficients': {'real': -1.0, 'imaginary': -0.0}}
                ],
                'initial_parameters': [-0.0, 0.2],
            },
            molecule={'coords': [[-0.0, 0.0, 0.0], [0.0, 0.0, 1.5]], 'masses': [-0.0, 1.0]},
        )
        text = re.sub(r'-0\.0(?![0-9])', '-0', json.dumps(record))

        from_json = spark.read.schema(RAW_SCHEMA).json(spark.sparkContext.parallelize([text]))

        assert _ids(from_json) == _ids(_frame(spark, record))


class TestKeys:
    def test_keys_are_unique_in_a_long_run(self, spark):
        """1200 steps with equal values, and a Hamiltonian that repeats its labels."""
        step = _record()['vqe_result']['iteration_list'][0]
        term = _record()['vqe_result']['initial_data']['hamiltonian'][0]
        record = _record(
            initial={'hamiltonian': [term] * 6, 'initial_parameters': [0.0] * 3},
            result={
                'iteration_list': [
                    {**step, 'iteration': i, 'parameters': [0.0] * 3} for i in range(1200)
                ],
                'optimal_parameters': [0.0] * 3,
            },
        )

        rows = {}
        for name, table in _tables(_frame(spark, record)).items():
            keys = get_table_configs()[name]['key_columns']
            rows[name] = table.count()
            assert table.select(*keys).distinct().count() == rows[name], name

        assert rows == {
            'molecules': 1,
            'ansatz_info': 1,
            'performance_metrics': 1,
            'vqe_results': 1,
            'initial_parameters': 3,
            'optimal_parameters': 3,
            'vqe_iterations': 1200,
            'iteration_parameters': 3600,
            'hamiltonian_terms': 6,
        }

    def test_partition_columns_exist(self, transformed):
        for name, config in get_table_configs().items():
            assert set(config['partition_columns']) <= set(transformed[name].columns), name

    @pytest.mark.parametrize('order', [(0, 1), (1, 0)])
    def test_record_delivered_twice_counts_once(self, spark, order):
        """The copies can differ in their results; which one stays must not depend on the order."""
        copies = (_record(), _record(result={'minimum': -1.0}, total_time=50.0, molecule_id=7))

        tables = _tables(_frame(spark, *(copies[i] for i in order)))

        assert {name: table.count() for name, table in tables.items()} == {
            name: len(rows) for name, rows in EXPECTED.items()
        }
        assert tables['vqe_results'].first()['minimum_energy'] == -1.0

    def test_step_reported_twice_counts_once(self, spark):
        step = _record()['vqe_result']['iteration_list'][0]

        tables = _tables(_frame(spark, _record(result={'iteration_list': [step, step]})))

        assert tables['vqe_iterations'].count() == 1

    @pytest.mark.parametrize('name', EXPECTED)
    def test_same_run_from_another_file_adds_nothing(self, spark, transformed, monkeypatch, name):
        """A second row for one experiment stops the ML job."""
        rerun = _tables(_frame(spark, _record(molecule_id=7)))[name]
        keys = get_table_configs()[name]['key_columns']
        monkeypatch.setattr(spark, 'sql', lambda _query: transformed[name].select(*keys))

        assert identify_new_records(spark, rerun, name, keys).isEmpty()


def test_topics_are_the_folders_in_the_bucket(spark, tmp_path):
    (tmp_path / 'experiment.vqe').mkdir()
    (tmp_path / 'notes.txt').write_text('')

    assert list_available_topics(spark, f'file://{tmp_path}/') == ['experiment.vqe']


class TestIdentifyNewRecords:
    """identify_new_records is an anti-join of the batch against the table's keys."""

    @staticmethod
    def _batch(spark):
        return spark.createDataFrame([('a', 1), ('b', 2), ('c', 3)], ['key', 'value'])

    @staticmethod
    def _patch_existing(monkeypatch, spark, existing):
        # no Iceberg runtime locally: serve the "existing table keys" from memory
        monkeypatch.setattr(spark, 'sql', lambda _query: existing)

    def test_returns_only_rows_with_absent_keys(self, spark, monkeypatch):
        existing = spark.createDataFrame([('a',), ('c',)], ['key'])
        self._patch_existing(monkeypatch, spark, existing)

        result = identify_new_records(spark, self._batch(spark), 'any_table', ['key'])

        assert [(r['key'], r['value']) for r in result.collect()] == [('b', 2)]

    def test_returns_all_rows_when_table_is_empty(self, spark, monkeypatch):
        existing = spark.createDataFrame([], 'key string')
        self._patch_existing(monkeypatch, spark, existing)

        result = identify_new_records(spark, self._batch(spark), 'any_table', ['key'])

        assert sorted(r['key'] for r in result.collect()) == ['a', 'b', 'c']

    def test_null_key_already_in_table_is_not_appended_again(self, spark, monkeypatch):
        existing = spark.createDataFrame([('x', None)], 'key string, sub int')
        self._patch_existing(monkeypatch, spark, existing)
        batch = spark.createDataFrame(
            [('x', None, 1), ('x', 2, 2)], 'key string, sub int, value int'
        )

        result = identify_new_records(spark, batch, 'any_table', ['key', 'sub'])

        assert [(r['key'], r['sub'], r['value']) for r in result.collect()] == [('x', 2, 2)]


def _producer_type(avro_type):
    """Translate a type of the producer's Avro schema to Spark's notation."""
    if isinstance(avro_type, list):
        avro_type = next(t for t in avro_type if t != 'null')
    if isinstance(avro_type, str):
        return {'int': 'bigint', 'long': 'bigint'}.get(avro_type, avro_type)
    if avro_type['type'] == 'array':
        return f'array<{_producer_type(avro_type["items"])}>'
    if avro_type['type'] == 'record':
        fields = (f'{f["name"]}:{_producer_type(f["type"])}' for f in avro_type['fields'])
        return f'struct<{",".join(sorted(fields))}>'
    return _producer_type(avro_type['type'])


def _sorted_type(spark_type):
    """Spark's notation of `spark_type`, with the fields of every struct in name order."""
    kind = spark_type.typeName()
    if kind == 'struct':
        fields = (f'{f.name}:{_sorted_type(f.dataType)}' for f in spark_type.fields)
        return f'struct<{",".join(sorted(fields))}>'
    if kind == 'array':
        return f'array<{_sorted_type(spark_type.elementType)}>'
    return spark_type.simpleString()


class TestRawSchema:
    def test_it_has_every_field_the_producer_sends(self, spark):
        """A field missing here would be dropped from every record without an error."""
        from pyspark.sql.types import StructType

        producer = VQEDecoratedResultInterface(MagicMock()).schema

        assert _sorted_type(StructType.fromDDL(RAW_SCHEMA)) == _producer_type(producer)

    def test_the_avro_reader_schema_is_valid_and_its_array_items_are_nullable(self, spark):
        """Spark 4.0.2 rounds the doubles of an array to single precision if they are not."""
        schema = avro_reader_schema()
        avro.schema.parse(schema)

        fields = {f['name']: f['type'][1] for f in json.loads(schema)['fields']}
        result = {f['name']: f['type'][1] for f in fields['vqe_result']['fields']}

        assert result['optimal_parameters'] == {'type': 'array', 'items': ['null', 'double']}


class TestReadJson:
    def test_types_do_not_depend_on_the_data(self, spark, tmp_path):
        """The JSON sink writes 0.0 as 0, and some fields are empty in every record."""
        record = _record(result={'nuclear_repulsion_energy': 0, 'maxcv': None})
        record['molecule']['molecule_data'].update(coords=[[0, 0, 0], [0, 0, 1]], masses=None)
        for row in record['vqe_result']['iteration_list']:
            row['std'] = 0
        topic = tmp_path / 'experiment.vqe'
        topic.mkdir()
        (topic / 'run.json').write_text(json.dumps(record))

        tables = _tables(read_experiments_by_topic(spark, f'file://{tmp_path}/', topic.name))

        results = dict(tables['vqe_results'].dtypes)
        assert results['nuclear_repulsion_energy'] == 'double'
        assert results['maxcv'] == 'double'
        assert results['default_shots'] == 'bigint'
        assert dict(tables['vqe_iterations'].dtypes)['energy_std_dev'] == 'double'
        molecules = dict(tables['molecules'].dtypes)
        assert molecules['coordinates'] == 'array<array<double>>'
        assert molecules['atomic_masses'] == 'array<double>'

    def test_a_broken_file_stops_the_job(self, spark, tmp_path):
        topic = tmp_path / 'experiment.vqe'
        topic.mkdir()
        (topic / 'run.json').write_text(json.dumps(_record())[:-40])

        with pytest.raises(Exception, match=r'run\.json'):  # the message names the file
            read_experiments_by_topic(spark, f'file://{tmp_path}/', topic.name).collect()


class TestMatchTableTypes:
    def test_values_that_fit_take_the_types_of_the_table(self, spark):
        table = spark.createDataFrame([(None, 0)], 'default_shots string, energy_std_dev bigint')
        rows = spark.createDataFrame(
            [(1024, 0.0, -7.8), (None, None, None)],
            'default_shots bigint, energy_std_dev double, extra double',
        )

        matched = _match_table_types(rows, table)

        assert matched.dtypes == [
            ('default_shots', 'string'),
            ('energy_std_dev', 'bigint'),
            ('extra', 'double'),
        ]
        assert [tuple(r) for r in matched.collect()] == [('1024', 0, -7.8), (None, None, None)]

    @pytest.mark.parametrize(
        'table_type, row_type, value',
        [('bigint', 'double', 0.11), ('string', 'array<double>', [6.94, 1.008])],
    )
    def test_a_value_that_does_not_fit_is_refused(self, spark, table_type, row_type, value):
        table = spark.createDataFrame([(None,)], f'x {table_type}')
        rows = spark.createDataFrame([(value,)], f'x {row_type}')

        with pytest.raises(ValueError, match='Drop the Iceberg tables'):
            _match_table_types(rows, table)
