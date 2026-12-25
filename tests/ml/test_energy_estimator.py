"""Predicting the final energy of a run from its first part."""

import logging
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from quantum_pipeline.ml.energy.estimator import EnergyEstimator
from quantum_pipeline.ml.energy.features import (
    ALL_FEATURES,
    COMPLETION_FRACS,
    extract_features_at_fraction,
)
from quantum_pipeline.ml.energy.results import EnergyEstimatorResults, EvaluationResult
from quantum_pipeline.ml.energy.synthetic import generate_synthetic_trajectories

SMALL = {'xgb_params': {'n_estimators': 30, 'learning_rate': 0.3}}


@pytest.fixture(scope='module')
def trajectories():
    return generate_synthetic_trajectories(n_runs=60, max_iter=40, seed=0)


def _run(energies, **columns):
    steps = range(1, len(energies) + 1)
    return pd.DataFrame(
        {'experiment_id': 'run', 'iteration_step': steps, 'energy': energies, **columns}
    )


class TestFeatures:
    KNOWN = _run(
        [-1.0, -1.5, -1.4, -1.4, -1.8, -1.9, -9.0],
        molecule_name='H2',
        num_qubits=4,
        ansatz_reps=2,
        optimizer='COBYLA',
        basis_set='sto3g',
        final_energy=-9.5,
    )

    def test_values_of_a_known_run(self):
        """Half of 7 steps, rounded up, are the first 4."""
        features = extract_features_at_fraction(self.KNOWN, 0.5).iloc[0].to_dict()

        assert features == {
            'experiment_id': 'run',
            'molecule_name': 'H2',
            'cumulative_min_energy': -1.5,
            'current_energy': -1.4,
            'energy_slope': pytest.approx(-0.11),
            'energy_improvement_rate': pytest.approx(0.125),
            'energy_delta_mean': pytest.approx(-0.4 / 3),
            'energy_delta_std': pytest.approx(np.std([-0.5, 0.1, 0.0])),
            'energy_moving_std': pytest.approx(0.036875**0.5),
            'steps_since_improvement': 2,
            'num_steps_observed': 4,
            'num_qubits': 4,
            'ansatz_reps': 2,
            'optimizer': 'COBYLA',
            'basis_set': 'sto3g',
            'final_energy': -9.5,
        }
        assert set(ALL_FEATURES) < set(features)

    def test_later_steps_change_only_the_target(self):
        """The columns of the table give the same features as the energies alone."""
        energies = self.KNOWN['energy']
        table = self.KNOWN.assign(
            energy_delta=energies.diff(), cumulative_min_energy=energies.cummin()
        )

        early = extract_features_at_fraction(table, 0.5)
        cut = extract_features_at_fraction(self.KNOWN.iloc[:4], 1.0)

        pd.testing.assert_frame_equal(early, cut)

    def test_row_order_changes_nothing(self, trajectories):
        shuffled = trajectories.sample(frac=1, random_state=0)

        pd.testing.assert_frame_equal(
            extract_features_at_fraction(shuffled, 0.5),
            extract_features_at_fraction(trajectories, 0.5),
        )

    def test_run_that_never_improves(self):
        """Its first step is the best one, as in the Spark column of the same name."""
        features = extract_features_at_fraction(_run([-1.0, -1.0, -0.8]), 1.0).iloc[0]

        assert features['steps_since_improvement'] == 2
        assert features['energy_improvement_rate'] == 0

    def test_one_step_without_any_other_column(self):
        features = extract_features_at_fraction(_run([-1.0]), 1.0).iloc[0].to_dict()

        assert features == {
            **dict.fromkeys(ALL_FEATURES, 0.0),
            'experiment_id': 'run',
            'molecule_name': 'UNKNOWN',
            'cumulative_min_energy': -1.0,
            'current_energy': -1.0,
            'num_steps_observed': 1,
            'ansatz_reps': 1,
            'optimizer': 'UNKNOWN',
            'basis_set': 'sto3g',
            'final_energy': None,
        }

    def test_two_steps(self):
        run = _run([-1.0, -1.5], energy_delta=[None, -0.5], cumulative_min_energy=[-1.0, -1.5])

        features = extract_features_at_fraction(run, 1.0).iloc[0]

        assert features['cumulative_min_energy'] == -1.5
        assert features['energy_slope'] == pytest.approx(-0.5)
        assert (features['energy_delta_mean'], features['energy_delta_std']) == (-0.5, 0)
        assert features['energy_moving_std'] == 0.25

    def test_window_of_a_longer_run_is_its_last_five_steps(self):
        features = extract_features_at_fraction(self.KNOWN, 1.0).iloc[0]

        assert features['energy_moving_std'] == pytest.approx(np.std(self.KNOWN['energy'][-5:]))

    def test_smallest_fraction_is_one_step(self):
        assert extract_features_at_fraction(self.KNOWN, 0.01)['num_steps_observed'].iloc[0] == 1

    def test_target_falls_back_to_the_lowest_energy_so_far(self):
        run = _run([-1.0, -1.2, -1.5, -9.0], minimum_energy=[-1.0, -1.2, -1.5, -9.0])

        assert extract_features_at_fraction(run, 0.75)['final_energy'].iloc[0] == -1.5

    @pytest.mark.parametrize('fraction', [0.0, -0.5, 1.5])
    def test_fraction_outside_the_run_is_an_error(self, trajectories, fraction):
        with pytest.raises(ValueError, match='completion_frac must be in'):
            extract_features_at_fraction(trajectories, fraction)

    def test_missing_column_is_an_error(self):
        with pytest.raises(ValueError, match='iteration_step'):
            extract_features_at_fraction(self.KNOWN.drop(columns='iteration_step'), 0.5)


@pytest.mark.slow
class TestFitEvaluate:
    def test_every_run_is_scored_once_by_each_model(self, trajectories):
        results = EnergyEstimator(completion_fracs=[0.5, 1], **SMALL).fit_evaluate(trajectories)

        scored = [(r.model_name, r.completion_frac) for r in results.results]
        assert sorted(scored) == [('Ridge', 0.5), ('Ridge', 1), ('XGBoost', 0.5), ('XGBoost', 1)]
        assert set(results.fitted_models) == {
            'ridge_0.5',
            'ridge_1.0',
            'xgboost_0.5',
            'xgboost_1.0',
        }
        assert results.fitted_models['xgboost_0.5'].named_steps['model'].n_estimators == 30
        for result in results.results:
            assert set(result.per_molecule) == set(trajectories['molecule_name'])
            assert (result.n_train, result.n_test) == (48, 60)
            # 12 runs of each molecule, so the whole is the plain mean of its parts
            parts = [scores['mae'] for scores in result.per_molecule.values()]
            assert result.mae == pytest.approx(np.mean(parts))
            assert result.rmse >= result.mae

    def test_energy_that_follows_from_the_start_is_learned(self):
        """The target is twice the current energy. Mixed-up runs would not fit that."""
        rng = np.random.default_rng(0)
        runs = []
        for i, energy in enumerate(rng.uniform(-2, -1, 40)):
            run = _run([energy] * 4, molecule_name=f'M{i % 4}', final_energy=2 * energy)
            runs.append(run.assign(experiment_id=f'{i:02d}'))
        frame = pd.concat(runs)
        estimator = EnergyEstimator(completion_fracs=[0.5], ridge_alpha=1e-6, **SMALL)

        results = estimator.fit_evaluate(frame)

        assert results.best().model_name == 'Ridge'
        assert results.best().mae < 1e-3
        target = frame.groupby('experiment_id')['final_energy'].first()
        predicted = estimator.predict(frame, 0.5, 'ridge')
        assert predicted.to_dict() == pytest.approx(target.to_dict(), abs=1e-3)

    @pytest.mark.parametrize(
        ('change', 'reason'),
        [
            (lambda t: t.drop(columns='final_energy'), 'No target column'),
            (lambda t: t[t['experiment_id'].str.endswith('0000')], 'Too few samples (5)'),
            (lambda t: t[t['molecule_name'] == 'H2'], 'Need >=2 molecules'),
        ],
    )
    def test_data_that_cannot_be_scored_is_skipped_with_a_reason(
        self, trajectories, caplog, change, reason
    ):
        with caplog.at_level(logging.WARNING):
            results = EnergyEstimator(completion_fracs=[0.5], **SMALL).fit_evaluate(
                change(trajectories)
            )

        assert (results.results, results.fitted_models) == ([], {})
        assert len(caplog.messages) == 1
        assert reason in caplog.text

    def test_ten_runs_of_two_molecules_are_enough(self, trajectories):
        number = trajectories['experiment_id'].str[-4:].astype(int)
        runs = trajectories[trajectories['molecule_name'].isin(['H2', 'LiH']) & (number < 5)]

        results = EnergyEstimator(completion_fracs=[0.5], **SMALL).fit_evaluate(runs)

        assert {r.n_test for r in results.results} == {10}

    def test_fractions_are_a_copy_of_the_defaults(self):
        estimator = EnergyEstimator()
        estimator.completion_fracs.append(0.9)

        assert COMPLETION_FRACS == EnergyEstimator().completion_fracs == [0.25, 0.5, 0.75]
        assert EnergyEstimator(completion_fracs=[]).completion_fracs == []


@pytest.mark.slow
class TestPredict:
    @pytest.fixture(scope='class')
    def fitted(self, trajectories):
        estimator = EnergyEstimator(completion_fracs=[1], **SMALL)
        estimator.fit_evaluate(trajectories)
        return estimator

    @pytest.mark.parametrize('model', ['ridge', 'XGBoost'])
    def test_one_energy_per_run(self, fitted, trajectories, model):
        predicted = fitted.predict(trajectories.drop(columns='final_energy'), 1.0, model)

        assert predicted.name == 'predicted_energy'
        assert predicted.index.tolist() == sorted(trajectories['experiment_id'].unique())
        # the molecules lie up to 100 Ha apart, a run and its prediction do not
        target = trajectories.groupby('experiment_id')['final_energy'].first()
        assert (predicted - target).abs().max() < 10

    def test_what_is_missing_is_named(self, fitted, trajectories):
        with pytest.raises(ValueError, match=r'at fraction 0\.9.*xgboost_1\.0'):
            fitted.predict(trajectories, completion_frac=0.9)
        with pytest.raises(ValueError, match='no runs'):
            fitted.predict(trajectories.iloc[:0], completion_frac=1)
        with pytest.raises(ValueError, match='Call fit_evaluate first'):
            EnergyEstimator().predict(trajectories)

    def test_model_saved_with_an_older_feature_list(self, trajectories):
        class Stale:
            feature_names_in_ = np.array(['retired_feature'])

        estimator = EnergyEstimator()
        estimator.results.fitted_models['ridge_0.5'] = Stale()

        with pytest.raises(ValueError, match=r'fraction 0\.5.*retired_feature'):
            estimator.predict(trajectories, 0.5, 'ridge')


class TestTracking:
    SCORES = {'Ridge': {'mae': 1.0, 'r2': 0.5}, 'XGBoost': {'mae': 0.1, 'r2': 0.9}}  # noqa: RUF012

    def test_a_fraction_is_logged_as_one_run(self, monkeypatch):
        """0.29 * 100 is 28.999..., which must not become 28."""
        names, metrics = [], {}

        class Tracker:
            def run(self, experiment, run_name, params):
                names.append((experiment, run_name))
                return nullcontext()

            log_metrics = staticmethod(metrics.update)

        monkeypatch.setattr('quantum_pipeline.ml.tracking.tracker', Tracker())
        EnergyEstimator(use_mlflow=True)._track_fraction(0.29, self.SCORES)

        assert names == [('energy_estimator', 'frac_29pct')]
        assert metrics == {
            'ridge_mae': 1.0,
            'ridge_r2': 0.5,
            'xgboost_mae': 0.1,
            'xgboost_r2': 0.9,
        }

    @pytest.mark.slow
    def test_only_a_tracked_run_is_logged(self, trajectories, monkeypatch):
        tracked = []
        monkeypatch.setattr(
            EnergyEstimator, '_track_fraction', lambda _self, fraction, _: tracked.append(fraction)
        )

        for use_mlflow in (False, True):
            EnergyEstimator(completion_fracs=[0.5], use_mlflow=use_mlflow, **SMALL).fit_evaluate(
                trajectories
            )

        assert tracked == [0.5]

    def test_a_dead_server_does_not_stop_the_training(self, monkeypatch, caplog):
        monkeypatch.setattr('quantum_pipeline.ml.tracking.tracker', None)

        EnergyEstimator(use_mlflow=True)._track_fraction(0.5, self.SCORES)

        assert 'continuing without tracking' in caplog.text


class TestResults:
    RESULTS = EnergyEstimatorResults(
        [
            EvaluationResult('XGBoost', 0.5, mae=0.05, rmse=0.08, r2=0.8, n_train=48, n_test=60),
            EvaluationResult('Ridge', 0.29, mae=0.10, rmse=0.15, r2=0.9, n_train=48, n_test=60),
        ]
    )

    def test_best_knows_which_way_is_better(self):
        assert self.RESULTS.best().model_name == 'XGBoost'
        assert self.RESULTS.best('r2').model_name == 'Ridge'
        assert EnergyEstimatorResults().best() is None

    def test_summary_has_a_line_per_result_in_order(self):
        assert self.RESULTS.summary().splitlines()[2:] == [
            'Ridge @ 29%: MAE=0.1000 Ha  RMSE=0.1500 Ha  R²=0.9000 (n_train~48/fold, n_test=60)',
            'XGBoost @ 50%: MAE=0.0500 Ha  RMSE=0.0800 Ha  R²=0.8000 (n_train~48/fold, n_test=60)',
        ]
