"""Messages of older releases, read with the schema of today.

tests/data/message_schema_*.json is what those releases registered, taken from their own code.
"""

import io
import json
from dataclasses import replace
from pathlib import Path

import avro.schema
import numpy as np
import pytest
from avro.io import BinaryEncoder, DatumWriter

from quantum_pipeline.stream.serialization.interfaces.vqe import VQEDecoratedResultInterface
from quantum_pipeline.structures.vqe_observation import (
    ITERATION_KIND_EVALUATION,
    ITERATION_KIND_STEP,
    STOP_REASON_MAX_STEPS,
)

DATA = Path(__file__).parents[3] / 'data'


def _only(data, schema):
    """The part of `data` that `schema` has a field for."""
    if isinstance(schema, dict) and schema['type'] == 'record':
        return {f['name']: _only(data[f['name']], f['type']) for f in schema['fields']}
    if isinstance(schema, dict) and schema['type'] == 'array':
        return [_only(item, schema['items']) for item in data]
    return data


def _read_as_message_of(version, registry, result):
    interface = VQEDecoratedResultInterface(registry)
    text = (DATA / f'message_schema_{version}.json').read_text()
    registry._by_id[99] = text

    message = io.BytesIO()
    message.write(b'\x00' + (99).to_bytes(4, 'big'))
    record = _only(interface.serialize(result), json.loads(text))
    DatumWriter(avro.schema.parse(text)).write(record, BinaryEncoder(message))

    return interface.from_avro_bytes(message.getvalue())


@pytest.mark.parametrize('version', ['1.1.0', '1.4.4'])
def test_old_message_keeps_its_values(registry, decorated_result, version):
    restored = _read_as_message_of(version, registry, decorated_result)

    before, after = decorated_result.vqe_result, restored.vqe_result
    assert (restored.basis_set, restored.molecule_id) == ('sto3g', 3)
    assert restored.total_time == 1.2
    assert restored.molecule.symbols == ['Li', 'H']
    assert (after.minimum, after.maxcv) == (-0.71, 0.001)
    np.testing.assert_array_equal(after.optimal_parameters, before.optimal_parameters)
    assert [row.result for row in after.iteration_list] == [-0.5, -0.7]


def test_fields_added_later_get_their_defaults(registry, decorated_result):
    restored = _read_as_message_of('1.1.0', registry, decorated_result)

    run, initial, row = (
        restored.vqe_result,
        restored.vqe_result.initial_data,
        restored.vqe_result.iteration_list[1],
    )
    assert restored.geometry_scale == 1.0
    assert (restored.performance_start, restored.performance_end) == (None, None)
    assert (initial.init_strategy, initial.ansatz_name) == ('random', 'EfficientSU2')
    assert (initial.seed, initial.exact_estimator) == (None, False)
    assert (row.energy_delta, row.parameter_delta_norm, row.cumulative_min_energy) == (None,) * 3
    assert (run.success, run.nfev, run.nit) == (None,) * 3
    assert (run.nuclear_repulsion_energy, run.core_energy) == (None, None)


def test_trajectory_fields_are_not_sent_yet(registry, decorated_result):
    """Stage 08 adds them to the message; until then a consumer sees them as absent."""
    run = decorated_result.vqe_result
    step = replace(
        run.iteration_list[1],
        iteration_kind=ITERATION_KIND_STEP,
        wall_time=0.5,
        grad_norm=np.float64(0.3),
    )
    full = replace(
        run,
        iteration_list=[step],
        step_list=[step],
        stop_reason=STOP_REASON_MAX_STEPS,
        budget_hit=True,
        optimizer_message='words of scipy',
        minimum_evaluation=2,
    )
    interface = VQEDecoratedResultInterface(registry)

    message = interface.to_avro_bytes(replace(decorated_result, vqe_result=full))
    restored = interface.from_avro_bytes(message).vqe_result

    row = restored.iteration_list[0]
    assert (restored.step_list, restored.stop_reason, restored.budget_hit) == ([], None, None)
    assert (restored.optimizer_message, restored.minimum_evaluation) == (None, None)
    assert (row.iteration_kind, row.wall_time, row.grad_norm) == (
        ITERATION_KIND_EVALUATION,
        None,
        None,
    )
    assert row.result == -0.7
