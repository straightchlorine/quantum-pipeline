"""The generated trajectories have the shape and the derived columns of the real table."""

import numpy as np
import pandas as pd
import pytest

from quantum_pipeline.ml.convergence import synthetic as convergence
from quantum_pipeline.ml.energy import synthetic as energy
from quantum_pipeline.ml.schema import default_molecules

GENERATORS = pytest.mark.parametrize('generate', [
    pytest.param(module.generate_synthetic_trajectories, id=module.__name__.split('.')[-2])
    for module in (convergence, energy)
])  # fmt: skip
WIDE = {'name': 'Wide', 'num_qubits': 40, 'e_fci': -1.0, 'e_local': -0.7}


def _runs(frame):
    return [run for _, run in frame.groupby('experiment_id')]


@GENERATORS
def test_every_run_is_a_numbered_trajectory_of_a_known_molecule(generate):
    frame = generate(n_runs=20, seed=0)

    assert set(frame['molecule_name']) == {m['name'] for m in default_molecules()}
    assert len(_runs(frame)) == 20
    for run in _runs(frame):
        assert run['iteration_step'].tolist() == list(range(1, len(run) + 1))
        assert run['converged'].nunique() == 1


@GENERATORS
def test_step_columns_follow_from_the_energies(generate):
    """As the solver records them: nothing to compare with on step 1, so both deltas are empty."""
    for run in _runs(generate(n_runs=5, seed=0)):
        values = run['energy'].to_numpy()

        np.testing.assert_allclose(run['energy_delta'], [np.nan, *np.diff(values)], atol=1e-12)
        np.testing.assert_array_equal(run['cumulative_min_energy'], np.minimum.accumulate(values))
        assert run['parameter_delta_norm'].isna().tolist() == [True] + [False] * (len(run) - 1)


def test_window_columns_follow_from_the_energies():
    """As the Spark job derives them, with the sample deviation (n - 1)."""
    for run in _runs(convergence.generate_synthetic_trajectories(n_runs=5, seed=0)):
        window = run['energy'].rolling(5, min_periods=1)
        np.testing.assert_allclose(run['energy_moving_avg_5'], window.mean(), atol=1e-9)
        np.testing.assert_allclose(run['energy_moving_std_5'], window.std(), atol=1e-6)

        is_new = run['energy'] < run['energy'].cummin().shift(fill_value=np.inf) - 1e-8
        assert run['is_new_minimum'].tolist() == is_new.astype(int).tolist()
        since = run.groupby(is_new.cumsum()).cumcount()
        assert run['steps_since_improvement'].tolist() == since.tolist()


@GENERATORS
def test_seed_decides_the_data(generate):
    pd.testing.assert_frame_equal(generate(n_runs=5, seed=7), generate(n_runs=5, seed=7))
    assert not generate(n_runs=5, seed=7)['energy'].equals(generate(n_runs=5, seed=8)['energy'])


@pytest.mark.parametrize(
    ('generate', 'limits', 'shortest', 'longest'),
    [
        (convergence.generate_synthetic_trajectories, {'min_iter': 12, 'max_iter': 14}, 12, 14),
        (convergence.generate_synthetic_trajectories, {'min_iter': 3, 'max_iter': 5}, 10, 10),
        (energy.generate_synthetic_trajectories, {'max_iter': 32}, 30, 32),
        (energy.generate_synthetic_trajectories, {'max_iter': 10}, 30, 30),
    ],
)
def test_run_length_stays_in_its_limits(generate, limits, shortest, longest):
    lengths = generate(n_runs=60, seed=0, **limits).groupby('experiment_id').size()

    assert (lengths.min(), lengths.max()) == (shortest, longest)


@GENERATORS
def test_molecules_can_be_chosen_and_each_gets_a_run(generate):
    others = [WIDE, {**WIDE, 'name': 'Other'}]

    frame = generate(n_runs=1, molecules=others)

    assert frame.groupby('molecule_name')['experiment_id'].nunique().to_dict() == {
        'Wide': 1,
        'Other': 1,
    }


@GENERATORS
def test_no_molecules_is_an_error(generate):
    with pytest.raises(ValueError, match='molecules must not be empty'):
        generate(molecules=[])


@pytest.mark.parametrize(
    ('generate', 'columns', 'combinations'),
    [
        (
            convergence.generate_synthetic_trajectories,
            ['optimizer', 'basis_set', 'init_strategy'],
            4 * 2 * 2,
        ),
        (energy.generate_synthetic_trajectories, ['optimizer', 'basis_set'], 4 * 2),
    ],
)
def test_settings_vary_independently(generate, columns, combinations):
    """Settings that always change together cannot be told apart by a model."""
    runs = generate(n_runs=400, seed=0).drop_duplicates('experiment_id')

    assert runs.groupby(columns).ngroups == combinations


def test_share_of_converged_runs():
    h2 = [default_molecules()[0]]

    runs = energy.generate_synthetic_trajectories(n_runs=400, max_iter=30, molecules=h2, seed=0)
    assert runs.groupby('experiment_id')['converged'].first().mean() == pytest.approx(
        0.7, abs=0.06
    )
    assert set(runs['ansatz_reps']) == {1, 2, 3}

    frame = convergence.generate_synthetic_trajectories(
        n_runs=600, min_iter=10, max_iter=10, molecules=h2, seed=0
    )
    rate = frame.drop_duplicates('experiment_id').groupby('init_strategy')['converged'].mean()
    # 0.90 - 4 qubits * 0.04, and 0.65 of that for a random start
    assert rate['hf'] == pytest.approx(0.74, abs=0.06)
    assert rate['random'] == pytest.approx(0.48, abs=0.06)


def test_even_the_widest_random_run_sometimes_converges():
    """The 0.15 floor applies after the penalty for a random start, not before it."""
    frame = convergence.generate_synthetic_trajectories(n_runs=1500, molecules=[WIDE], seed=0)
    runs = frame.drop_duplicates('experiment_id')

    rate = runs.loc[runs['init_strategy'] == 'random', 'converged'].mean()

    assert 0.12 < rate < 0.18
