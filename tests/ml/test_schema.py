"""The checks on the frames given to the models."""

import pytest

from quantum_pipeline.ml.schema import default_molecules, require_columns


def test_missing_columns_are_all_named():
    with pytest.raises(ValueError, match=r"df_iter.*\['experiment_id', 'iteration_step'\]"):
        require_columns(['energy'], {'experiment_id', 'energy', 'iteration_step'}, 'df_iter')

    require_columns(['energy', 'extra'], {'energy'}, 'df_iter')


def test_changing_the_default_molecules_does_not_last():
    default_molecules()[0]['num_qubits'] = 999

    assert default_molecules()[0]['num_qubits'] != 999
