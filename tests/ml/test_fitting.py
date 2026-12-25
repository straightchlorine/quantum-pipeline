"""Splitting by molecule, the shared preprocessing and the scores."""

import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from quantum_pipeline.ml.convergence.models import evaluate_classifier
from quantum_pipeline.ml.energy.models import compute_metrics
from quantum_pipeline.ml.fitting import fit_checked, lomo_folds
from quantum_pipeline.ml.preprocessing import build_preprocessor


class TestLomoFolds:
    def test_each_molecule_is_held_out_once(self):
        frame = pd.DataFrame({'molecule_name': ['H2', 'LiH', 'H2', 'N2', 'LiH', 'N2', 'N2']})

        folds = {
            name: (list(train), list(test)) for name, train, test in lomo_folds(frame, min_train=1)
        }

        assert folds == {
            'H2': ([1, 3, 4, 5, 6], [0, 2]),
            'LiH': ([0, 2, 3, 5, 6], [1, 4]),
            'N2': ([0, 1, 2, 4], [3, 5, 6]),
        }

    def test_fold_with_too_little_to_learn_from_is_skipped(self):
        frame = pd.DataFrame({'molecule_name': ['H2'] * 5 + ['LiH'] * 4})

        # without H2 only 4 rows are left to train on
        assert [name for name, _, _ in lomo_folds(frame, min_train=5)] == ['LiH']


class TestPreprocessor:
    def test_gaps_are_filled_from_the_training_rows_only(self):
        train = pd.DataFrame(
            {'x': [0.0, 2.0, np.nan], 'empty': [np.nan] * 3, 'c': ['a', 'b', 'a']}
        )
        test = pd.DataFrame({'x': [np.nan, 1000.0], 'empty': [np.nan] * 2, 'c': ['a', 'new']})

        prepared = build_preprocessor(['x', 'empty'], ['c']).fit(train).transform(test)

        # the median 1.0 is also the mean, so it scales to 0; an unknown category is all zeros
        assert prepared[0].tolist() == [0.0, 0.0, 1.0, 0.0]
        assert prepared[1][1:].tolist() == [0.0, 0.0, 0.0]


class TestFitChecked:
    @pytest.mark.parametrize('settled', [True, False])
    def test_fit_that_did_not_settle_is_logged(self, caplog, settled):
        class Model:
            def fit(self, *_):
                if not settled:
                    warnings.warn('stopped early', ConvergenceWarning, stacklevel=1)

        with caplog.at_level(logging.WARNING):
            fit_checked(Model(), None, None, 'Ridge fold')

        assert ('Ridge fold did not converge' in caplog.text) is not settled


class TestScores:
    def test_classifier(self):
        scores = evaluate_classifier(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))

        assert scores == pytest.approx(
            {'roc_auc': 0.75, 'pr_auc': 5 / 6, 'brier_score': 0.158125, 'mcc': 1 / 3**0.5}
        )

    def test_classifier_with_one_outcome_has_no_score(self):
        scores = evaluate_classifier(np.array([1, 1]), np.array([0.9, 0.8]))

        assert len(scores) == 4
        assert np.isnan(list(scores.values())).all()

    def test_regressor(self):
        scores = compute_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))

        assert scores == pytest.approx({'mae': 2 / 3, 'rmse': (4 / 3) ** 0.5, 'r2': -1.0})

    def test_regressor_with_one_value_has_no_r2(self):
        assert np.isnan(compute_metrics(np.array([1.0]), np.array([2.0]))['r2'])
        assert compute_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]))['r2'] == 1
