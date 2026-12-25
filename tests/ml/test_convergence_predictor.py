"""Predicting whether a run will converge from its first K iterations."""

import itertools
import logging
import pickle
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from quantum_pipeline.ml.convergence.features import (
    HORIZONS,
    compute_horizon_features,
    get_horizon_feature_names,
)
from quantum_pipeline.ml.convergence.models import build_logistic_regression_classifier
from quantum_pipeline.ml.convergence.predictor import ConvergencePredictor
from quantum_pipeline.ml.convergence.results import ConvergencePredictorResults, FoldResult
from quantum_pipeline.ml.convergence.synthetic import generate_synthetic_trajectories

MODELS = {
    'XGBoost': 'xgboost',
    'RandomForest': 'random_forest',
    'LogisticRegression': 'logistic_regression',
}
SMALL = {'xgb_params': {'n_estimators': 30}, 'rf_params': {'n_estimators': 30, 'n_jobs': 1}}


@pytest.fixture(scope='module')
def trajectories():
    return generate_synthetic_trajectories(n_runs=60, min_iter=55, max_iter=70, seed=0)


def _run(energies, name='run', **columns):
    """A run with only the columns every feature needs, plus the given ones."""
    steps = range(1, len(energies) + 1)
    return pd.DataFrame(
        {'experiment_id': name, 'iteration_step': steps, 'energy': energies, **columns}
    )


def _falling_or_flat(per_molecule=6, steps=8):
    """Runs whose outcome is plain from the start: they converge if their energy falls."""
    runs = []
    for molecule, qubits in (('H2', 4), ('LiH', 12), ('H2O', 14)):
        for i in range(per_molecule):
            slope = (i % 2) * (0.1 + 0.01 * i)
            energies = -1.0 - slope * np.arange(steps)
            runs.append(
                _run(
                    energies,
                    f'{molecule}-{i}',
                    energy_delta=[None, *np.diff(energies)],
                    molecule_name=molecule,
                    num_qubits=qubits,
                    converged=i % 2,
                )
            )
    return pd.concat(runs, ignore_index=True)


class TestFeatures:
    def test_values_of_a_known_run(self):
        run = _run(
            [-1.0, -0.9, -0.8, -0.9, -1.8, -9.0],
            energy_delta=[None, 0.1, 0.2, -0.1, -0.9, -7.2],
            energy_moving_std_5=[None, 0.07, 0.1, 0.08, 0.41, 3.3],
            steps_since_improvement=[0, 1, 2, 3, 0, 0],
            is_new_minimum=[True, False, False, False, True, True],
            parameter_delta_norm=[None, 0.4, 0.2, 0.2, 0.0, 9.0],
            molecule_name='H2',
            num_qubits=4,
            optimizer='COBYLA',
            basis_set='sto3g',
            init_strategy='random',
            converged=True,
        )

        features = compute_horizon_features(run, k=5).iloc[0].to_dict()

        assert np.isnan(features.pop('energy_delta_k1'))
        assert features == {
            'experiment_id': 'run',
            'energy_delta_k2': 0.1,
            'energy_delta_k3': 0.2,
            'energy_delta_k4': -0.1,
            'energy_delta_k5': -0.9,
            'energy_slope_first5': pytest.approx(-0.16),
            'energy_moving_std_5_at_k': 0.41,
            'steps_since_improvement_at_k5': 0.0,
            'longest_plateau_first5': 3.0,
            'param_delta_norm_mean_k5': pytest.approx(0.2),
            'param_delta_norm_std_k5': pytest.approx(0.02**0.5),
            'mean_param_delta_norm': pytest.approx(0.2),
            'molecule_name': 'H2',
            'num_qubits': 4,
            'optimizer': 'COBYLA',
            'basis_set': 'sto3g',
            'init_strategy': 'random',
            'init_strategy_random': 1.0,
            'qubit_x_random': 4.0,
            'converged': 1,
        }

    @pytest.mark.parametrize('k', [10, 20, 50])
    def test_later_iterations_change_nothing(self, trajectories, k):
        """A feature that saw them would know the outcome it is meant to predict."""
        cut = trajectories[trajectories['iteration_step'] <= k]

        pd.testing.assert_frame_equal(
            compute_horizon_features(trajectories, k), compute_horizon_features(cut, k)
        )

    def test_row_order_changes_nothing(self, trajectories):
        shuffled = trajectories.sample(frac=1, random_state=0)

        pd.testing.assert_frame_equal(
            compute_horizon_features(shuffled, 20), compute_horizon_features(trajectories, 20)
        )

    @pytest.mark.parametrize(('late_drop', 'ratio'), [(0.1, 0.9), (0.0, 1.0), (-0.9, 0.5)])
    def test_share_of_the_first_half(self, late_drop, ratio):
        """The last case ends where it started: there is no improvement to share out."""
        deltas = [None] + [-0.1] * 9 + [-late_drop] + [0.0] * 9
        run = _run([-1.0] * 20, energy_delta=deltas)

        features = compute_horizon_features(run, k=20)

        assert features['improvement_ratio_k20'].iloc[0] == pytest.approx(ratio)

    def test_missing_columns_become_neutral_values(self):
        features = compute_horizon_features(_run([-1.0] * 20), k=20).iloc[0]

        assert features[[f'energy_delta_k{i}' for i in range(1, 6)]].isna().all()
        assert features['improvement_ratio_k20'] == 0.5
        assert features['steps_since_improvement_at_k20'] == 20
        assert features['longest_plateau_first20'] == 20
        assert features['param_delta_norm_mean_k20'] == features['param_delta_norm_std_k20'] == 0
        assert features['mean_param_delta_norm'] == 0
        assert 'converged' not in features

    @pytest.mark.parametrize('k', [1, 2, 5, 20])
    def test_missing_deviation_is_computed_as_spark_does(self, trajectories, k):
        without = trajectories.drop(columns='energy_moving_std_5')

        computed = compute_horizon_features(without, k)['energy_moving_std_5_at_k']
        column = compute_horizon_features(trajectories, k)['energy_moving_std_5_at_k']

        np.testing.assert_allclose(computed, column, atol=1e-6)
        assert column.isna().all() == (k == 1)

    @pytest.mark.filterwarnings('error')
    def test_one_iteration(self):
        """It has no trend and no parameter change to measure, and must not warn about it."""
        run = _run([-1.0], parameter_delta_norm=[None], init_strategy='hf', num_qubits=4)

        features = compute_horizon_features(run, k=1).iloc[0]

        assert features['energy_slope_first1'] == 0
        assert np.isnan(features['param_delta_norm_mean_k1'])
        assert np.isnan(features['param_delta_norm_std_k1'])
        assert features['init_strategy_random'] == features['qubit_x_random'] == 0

    def test_two_iterations(self):
        """Enough for a trend, but one parameter change has no spread."""
        run = _run([-1.0, -1.5], parameter_delta_norm=[None, 0.4], is_new_minimum=[True, True])

        features = compute_horizon_features(run, k=2).iloc[0]

        assert features['energy_slope_first2'] == pytest.approx(-0.5)
        assert features['param_delta_norm_std_k2'] == features['longest_plateau_first2'] == 0
        assert [c for c in features.index if c.startswith('energy_delta_k')] == [
            'energy_delta_k1',
            'energy_delta_k2',
        ]

    def test_run_shorter_than_the_horizon_is_left_out(self):
        """Its missing values would have to be made up, and would say how short it was."""
        runs = pd.concat([_run([-1.0] * 30, 'long'), _run([-1.0] * 5, 'short')])

        assert compute_horizon_features(runs, k=20)['experiment_id'].tolist() == ['long']
        assert compute_horizon_features(runs, k=50).empty

    def test_short_run_can_be_kept(self):
        run = _run(
            [-1.0, -1.5, -1.3],
            energy_moving_std_5=[None, 0.35, 0.25],
            steps_since_improvement=[0, 0, 1],
        )

        features = compute_horizon_features(run, k=5, require_full_horizon=False).iloc[0]

        assert features['energy_moving_std_5_at_k'] == pytest.approx(np.std(run['energy'], ddof=1))
        assert features['steps_since_improvement_at_k5'] == 5

    def test_bad_input_is_an_error(self, trajectories):
        with pytest.raises(ValueError, match='k must be >= 1, got 0'):
            compute_horizon_features(trajectories, k=0)
        with pytest.raises(ValueError, match='iteration_step'):
            compute_horizon_features(trajectories.drop(columns='iteration_step'), k=10)


def test_feature_names_are_the_columns_there_are(trajectories):
    columns = list(compute_horizon_features(trajectories, k=20).columns)

    numeric, categorical = get_horizon_feature_names(20, columns)
    assert set(columns) - set(numeric) - set(categorical) == {
        'experiment_id',
        'molecule_name',
        'init_strategy',
        'converged',
    }
    assert categorical == ['optimizer', 'basis_set']
    assert 'improvement_ratio_k20' in numeric

    assert get_horizon_feature_names(20, ['num_qubits', 'optimizer', 'other']) == (
        ['num_qubits'],
        ['optimizer'],
    )


def test_feature_names_stop_at_the_horizon():
    columns = [f'energy_delta_k{i}' for i in range(1, 8)]

    assert get_horizon_feature_names(2, columns)[0] == columns[:2]
    assert get_horizon_feature_names(10, columns)[0] == columns[:5]


def test_the_linear_model_gets_products_of_the_four_plateau_features():
    """It cannot find such combinations itself, unlike the tree models."""
    names = [
        'energy_slope_first5',
        'energy_moving_std_5_at_k',
        'num_qubits',
        'init_strategy_random',
    ]
    frame = pd.DataFrame(np.eye(6), columns=[*names, 'other', 'optimizer'])
    model = build_logistic_regression_classifier([*names, 'other'], ['optimizer'], k=5, C=0.5)

    given = model.named_steps['prep'].fit(frame).get_feature_names_out()

    products = [f'poly_scaled__{a} {b}' for a, b in itertools.combinations(names, 2)]
    single = [f'poly_scaled__{name}' for name in names]
    assert sorted(given) == sorted(
        [*single, *products, 'num__other', 'cat__optimizer_0.0', 'cat__optimizer_1.0']
    )
    assert model.named_steps['model'].C == 0.5


@pytest.mark.slow
class TestFitEvaluate:
    def test_every_model_is_scored_on_every_molecule(self, trajectories):
        results = ConvergencePredictor(horizons=[10, 20], **SMALL).fit_evaluate(trajectories)

        molecules = set(trajectories['molecule_name'])
        scored = [(r.model_name, r.horizon_k, r.held_out_molecule) for r in results.fold_results]
        assert sorted(scored) == sorted(
            (m, k, x) for m in MODELS for k in (10, 20) for x in molecules
        )
        assert {(r.n_train, r.n_test) for r in results.fold_results} == {(48, 12)}

        # the given settings, and the rarer outcome counts for more
        converged = trajectories.groupby('experiment_id')['converged'].first()
        tree = results.fitted_models['xgboost_10'].named_steps['model']
        assert tree.scale_pos_weight == pytest.approx((converged == 0).sum() / converged.sum())
        assert tree.n_estimators == 30
        assert results.fitted_models['random_forest_10'].named_steps['model'].n_estimators == 30
        assert set(results.fitted_models) == {
            f'{m}_{k}' for m in MODELS.values() for k in (10, 20)
        }

    def test_plain_outcomes_are_learned(self):
        """Falling energy converges here. Mixing up classes or runs would show as a bad score."""
        runs = _falling_or_flat()
        predictor = ConvergencePredictor(horizons=[5], **SMALL)

        results = predictor.fit_evaluate(runs)

        forests = [r for r in results.fold_results if r.model_name != 'XGBoost']
        assert {r.roc_auc for r in forests} == {1.0}
        converged = runs.groupby('experiment_id')['converged'].first()
        for model in ('random_forest', 'logistic_regression'):
            chance = predictor.predict_proba(runs, horizon_k=5, model=model)
            assert chance.name == 'convergence_probability'
            assert (chance > 0.5).to_dict() == converged.astype(bool).to_dict()

    def test_ten_runs_of_two_molecules_are_enough(self):
        runs = _falling_or_flat(per_molecule=5)
        results = ConvergencePredictor(horizons=[5], **SMALL).fit_evaluate(
            runs[runs['molecule_name'] != 'H2O']
        )

        assert {r.held_out_molecule for r in results.fold_results} == {'H2', 'LiH'}

    def test_folds_are_tracked_with_the_weight_of_their_training_runs(self, monkeypatch):
        tracked = []
        monkeypatch.setattr(
            ConvergencePredictor, '_track_fold', lambda _self, *args: tracked.append(args)
        )
        runs = _falling_or_flat()
        runs.loc[runs['experiment_id'] == 'H2-1', 'converged'] = 0

        ConvergencePredictor(horizons=[5], use_mlflow=True, **SMALL).fit_evaluate(runs)

        # H2 has 4 failed runs of 6, the others 3 of 6
        weights = {molecule: weight for _, _, molecule, _, _, _, weight in tracked}
        assert weights == {'H2': 1.0, 'LiH': 7 / 5, 'H2O': 7 / 5}

    @pytest.mark.parametrize(
        ('change', 'reason'),
        [
            (lambda t: t[t['iteration_step'] < 10], 'No run reaches K=10 steps'),
            (lambda t: t.drop(columns='converged'), 'No target column'),
            (lambda t: t.drop(columns='molecule_name'), 'molecule_name column missing'),
            (lambda t: t[t['molecule_name'] == 'H2'], 'Need >=2 molecules'),
            (lambda t: t[t['experiment_id'].str.endswith('0000')], 'Too few samples (5)'),
            (lambda t: t.assign(converged=0), 'Only one converged outcome'),
            (lambda t: t.assign(converged=1), 'Only one converged outcome'),
        ],
    )
    def test_data_that_cannot_be_scored_is_skipped_with_a_reason(
        self, trajectories, caplog, change, reason
    ):
        with caplog.at_level(logging.WARNING):
            results = ConvergencePredictor(horizons=[10], **SMALL).fit_evaluate(
                change(trajectories)
            )

        assert (results.fold_results, results.fitted_models) == ([], {})
        assert len(caplog.messages) == 1
        assert reason in caplog.text

    def test_one_thin_horizon_does_not_stop_the_next(self, trajectories):
        """Every run that reaches K=60 converges, so only K=10 has two outcomes to learn."""
        length = trajectories.groupby('experiment_id')['iteration_step'].transform('max')
        parity = trajectories.groupby('experiment_id').ngroup() % 2
        runs = trajectories.assign(converged=np.where(length >= 60, 1, parity))

        results = ConvergencePredictor(horizons=[60, 10], **SMALL).fit_evaluate(runs)

        assert {r.horizon_k for r in results.fold_results} == {10}
        assert set(results.fitted_models) == {f'{m}_10' for m in MODELS.values()}

    def test_fold_with_one_outcome_to_learn_from_is_skipped(self, caplog):
        """Without H2 every run converged. H2 itself is then the only one with a score."""
        runs = _falling_or_flat()
        runs.loc[runs['molecule_name'] != 'H2', 'converged'] = 1

        with caplog.at_level(logging.WARNING):
            results = ConvergencePredictor(horizons=[5], **SMALL).fit_evaluate(runs)

        assert 'training set has only one class' in caplog.text
        assert {r.held_out_molecule for r in results.fold_results} == {'LiH', 'H2O'}
        assert np.isnan([r.roc_auc for r in results.fold_results]).all()
        assert 'No finite metrics' in results.summary()

    def test_horizons_are_a_copy_of_the_defaults(self):
        predictor = ConvergencePredictor()
        predictor.horizons.append(99)

        assert HORIZONS == ConvergencePredictor().horizons == [10, 20, 50]
        assert ConvergencePredictor(horizons=[]).horizons == []


@pytest.mark.slow
class TestPredictProba:
    @pytest.fixture(scope='class')
    def fitted(self, trajectories):
        predictor = ConvergencePredictor(horizons=[10], **SMALL)
        predictor.fit_evaluate(trajectories)
        return predictor

    @pytest.mark.parametrize('model', MODELS.values())
    def test_saved_models_predict_the_same(self, fitted, trajectories, model):
        restored = ConvergencePredictor()
        restored.results = pickle.loads(pickle.dumps(fitted.results))  # noqa: S301
        unlabelled = trajectories.drop(columns='converged')

        chance = fitted.predict_proba(unlabelled, horizon_k=10, model=model.upper())

        assert chance.index.tolist() == sorted(trajectories['experiment_id'].unique())
        assert chance.between(0, 1).all()
        pd.testing.assert_series_equal(
            chance, restored.predict_proba(unlabelled, horizon_k=10, model=model)
        )

    @pytest.mark.parametrize(
        ('change', 'horizon', 'reason'),
        [
            (lambda t: t, 50, r'at horizon K=50.*xgboost_10'),
            (lambda t: t[t['iteration_step'] < 5], 10, 'No run in df_traj reaches horizon K=10'),
            (lambda t: t.drop(columns='optimizer'), 10, r"Missing: \['optimizer'\]"),
        ],
    )
    def test_what_is_missing_is_named(self, fitted, trajectories, change, horizon, reason):
        with pytest.raises(ValueError, match=reason):
            fitted.predict_proba(change(trajectories), horizon_k=horizon)

    def test_needs_a_fitted_model(self, trajectories):
        with pytest.raises(ValueError, match='Call fit_evaluate first'):
            ConvergencePredictor().predict_proba(trajectories)


class TestTracking:
    @staticmethod
    def _track(outcomes):
        predictor = ConvergencePredictor(use_mlflow=True)
        probabilities = {'xgboost': np.array([0.1, 0.4, 0.35, 0.8])}
        predictor._track_fold(10, 2, 'LiH', probabilities, np.array(outcomes), 48, 1.5)

    @pytest.mark.parametrize(('outcomes', 'n_metrics'), [([0, 0, 1, 1], 4), ([1, 1, 1, 1], 0)])
    def test_a_fold_is_logged_without_undefined_scores(self, monkeypatch, outcomes, n_metrics):
        runs, metrics = [], {}

        class Tracker:
            def run(self, experiment, run_name, params):
                runs.append((experiment, run_name, params['held_out_molecule'], params['n_train']))
                return nullcontext()

            log_metrics = staticmethod(metrics.update)

        monkeypatch.setattr('quantum_pipeline.ml.tracking.tracker', Tracker())
        self._track(outcomes)

        assert runs == [('convergence_predictor', 'xgboost_lomo_k10_fold2_LiH', 'LiH', 48)]
        assert len(metrics) == n_metrics

    def test_a_dead_server_does_not_stop_the_training(self, monkeypatch, caplog):
        monkeypatch.setattr('quantum_pipeline.ml.tracking.tracker', None)

        self._track([0, 0, 1, 1])

        assert 'continuing without tracking' in caplog.text


class TestResults:
    @staticmethod
    def _results(*scores):
        """One fold per (model, ROC AUC, Brier score)."""
        folds = [
            FoldResult(model, 10, f'M{i}', roc_auc, 0.7, brier, 0.6, 48, 12)
            for i, (model, roc_auc, brier) in enumerate(scores)
        ]
        return ConvergencePredictorResults(fold_results=folds)

    def test_best_knows_which_way_is_better(self):
        results = self._results(('A', 0.8, 0.10), ('B', 0.9, 0.20), ('C', float('nan'), 0.3))

        assert results.best().model_name == 'B'
        assert results.best('brier_score').model_name == 'A'
        assert ConvergencePredictorResults().best() is None

    def test_summary_averages_the_folds_that_have_a_score(self):
        nan = float('nan')
        summary = self._results(('A', 0.8, 0.1), ('A', 0.6, 0.2), ('A', nan, nan)).summary()

        assert summary.splitlines()[-3].split() == [
            'A',
            '10',
            '2',
            '0.7',
            '0.7',
            '0.15',
            '0.6',
            '3',
        ]
        assert '1 of 3 fold results dropped' in summary
        assert 'No results' in ConvergencePredictorResults().summary()

    def test_a_fold_reads_as_one_line(self):
        assert str(self._results(('A', 0.8, 0.1)).fold_results[0]) == (
            'A K=10 [M0 held out]: ROC-AUC=0.8000  PR-AUC=0.7000  Brier=0.1000  MCC=0.6000 '
            '(n_train=48, n_test=12)'
        )
