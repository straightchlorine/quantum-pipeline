"""Tests for what each optimiser gets as scipy options, tolerance and step limit."""

import logging
import warnings

import numpy as np
import pytest
from scipy.optimize import OptimizeWarning, minimize

from quantum_pipeline.configs.constants import GRADIENT_OPTIMIZERS
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.solvers.optimizer_config import (
    LBFGSBConfig,
    OptimizerConfig,
    OptimizerConfigFactory,
    get_optimizer_configuration,
    step_limit,
)

SUPPORTED = OptimizerConfigFactory.get_supported_optimizers()

PIN = 1e-15  # STEP_BUDGET_TOLERANCE, written out so that a change to it fails here
CAP = DEFAULTS['max_evaluations']
QUIET = {'disp': False}

# Per optimiser: the options without a budget, and those under max_steps=50. Under a step budget
# the tolerances are pinned, so a run ends on the budget and not on an optimiser's own default;
# BFGS, CG, COBYLA and Newton-CG are left alone on purpose (see _STEP_BUDGET_PINS).
# trust-constr and Nelder-Mead count from 1, so they get one more than the number of steps.
# L-BFGS-B has no `disp`: scipy 1.18 no longer accepts it there. TNC has no step cap in scipy.
EXPECTED = {
    'L-BFGS-B': ({'maxiter': 15000}, {'maxiter': 50, 'ftol': PIN, 'gtol': PIN}),
    'COBYLA': ({**QUIET, 'maxiter': 1000}, {**QUIET, 'maxiter': 50}),
    'SLSQP': ({**QUIET, 'maxiter': 100}, {**QUIET, 'maxiter': 50, 'ftol': PIN}),
    'Nelder-Mead': (
        {**QUIET, 'maxiter': 5001},
        {**QUIET, 'maxiter': 51, 'xatol': PIN, 'fatol': PIN},
    ),
    'Powell': ({**QUIET, 'maxiter': 10000}, {**QUIET, 'maxiter': 50, 'ftol': PIN}),
    'BFGS': ({**QUIET, 'maxiter': 1000}, {**QUIET, 'maxiter': 50}),
    'CG': ({**QUIET, 'maxiter': 2000}, {**QUIET, 'maxiter': 50}),
    'TNC': ({**QUIET, 'maxfun': CAP}, {**QUIET, 'maxfun': CAP, 'xtol': PIN, 'gtol': PIN}),
    'Newton-CG': ({**QUIET, 'maxiter': 1000}, {**QUIET, 'maxiter': 50}),
    'trust-constr': (
        {**QUIET, 'maxiter': 1001},
        {**QUIET, 'maxiter': 51, 'xtol': PIN, 'gtol': PIN},
    ),
}

# Where a convergence threshold goes besides scipy's `tol`; L-BFGS-B takes it only through options.
THRESHOLD_OPTIONS = {'L-BFGS-B': ('ftol', 'gtol'), 'SLSQP': ('ftol',)}


def test_the_table_covers_every_supported_optimizer():
    assert set(EXPECTED) == set(SUPPORTED)


@pytest.mark.parametrize('max_evaluations', [None, 999])
@pytest.mark.parametrize('optimizer', sorted(EXPECTED))
class TestOptions:
    """An evaluation budget only reaches the two optimisers that can count evaluations."""

    @staticmethod
    def _with_maxfun(optimizer, options, max_evaluations):
        if max_evaluations is not None and optimizer in ('L-BFGS-B', 'TNC'):
            return {**options, 'maxfun': max_evaluations}
        return options

    def test_without_a_budget(self, optimizer, max_evaluations):
        options, tol = get_optimizer_configuration(optimizer, max_evaluations=max_evaluations)

        assert options == self._with_maxfun(optimizer, EXPECTED[optimizer][0], max_evaluations)
        assert tol is None

    def test_step_budget(self, optimizer, max_evaluations):
        options, tol = get_optimizer_configuration(
            optimizer, max_steps=50, max_evaluations=max_evaluations
        )

        assert options == self._with_maxfun(optimizer, EXPECTED[optimizer][1], max_evaluations)
        assert tol is None

    def test_convergence_threshold(self, optimizer, max_evaluations):
        options, tol = get_optimizer_configuration(
            optimizer, convergence_threshold=1e-4, max_evaluations=max_evaluations
        )

        expected = self._with_maxfun(optimizer, EXPECTED[optimizer][0], max_evaluations)
        thresholds = dict.fromkeys(THRESHOLD_OPTIONS.get(optimizer, ()), 1e-4)
        assert options == {**expected, **thresholds}
        assert tol == (None if optimizer == 'L-BFGS-B' else 1e-4)


@pytest.mark.parametrize('optimizer', SUPPORTED)
def test_step_budget_and_threshold_are_exclusive(optimizer):
    with pytest.raises(ValueError, match='mutually exclusive'):
        get_optimizer_configuration(optimizer, max_steps=10, convergence_threshold=1e-6)


def test_unknown_optimizer_is_refused_with_the_valid_names():
    with pytest.raises(ValueError, match='Unsupported optimizer: UNSUPPORTED') as excinfo:
        get_optimizer_configuration('UNSUPPORTED')

    assert all(name in str(excinfo.value) for name in SUPPORTED)


def test_budgets_are_keyword_only():
    """A positional third argument used to be convergence_threshold; it must not bind silently.

    ``get_optimizer_configuration('L-BFGS-B', None, 1e-6)`` set convergence_threshold before the
    budgets were split, and set maxfun=1e-06 after: a tolerance became an evaluation ceiling.
    """
    with pytest.raises(TypeError):
        get_optimizer_configuration('L-BFGS-B', None, 1e-6)  # type: ignore[misc]
    with pytest.raises(TypeError):
        LBFGSBConfig(100)  # type: ignore[misc]


class TestBudgetWarnings:
    @pytest.mark.parametrize('optimizer', sorted(set(SUPPORTED) - {'COBYLA'}))
    def test_less_than_one_step(self, optimizer, caplog):
        with caplog.at_level(logging.WARNING):
            get_optimizer_configuration(optimizer, max_steps=1)
            assert caplog.text == ''

            get_optimizer_configuration(optimizer, max_steps=0)

        assert f'{optimizer} max_steps 0 should be >= 1' in caplog.text

    def test_cobyla_needs_two_calls_more_than_parameters(self, caplog):
        with caplog.at_level(logging.WARNING):
            get_optimizer_configuration('COBYLA', num_parameters=10)
            get_optimizer_configuration('COBYLA', max_steps=12, num_parameters=10)
            assert caplog.text == ''

            get_optimizer_configuration('COBYLA', max_steps=11, num_parameters=10)

        assert 'COBYLA max_steps 11 is less than recommended 12' in caplog.text


class TestScipyAcceptsTheOptions:
    @staticmethod
    def _minimize(optimizer, options, tol):
        gradient = optimizer in GRADIENT_OPTIMIZERS
        return minimize(
            (lambda x: (float(x @ x), 2.0 * x)) if gradient else (lambda x: float(x @ x)),
            np.array([1.0, 2.0]),
            jac=True if gradient else None,
            method=optimizer,
            options=options,
            tol=tol,
        )

    @pytest.mark.parametrize('optimizer', SUPPORTED)
    @pytest.mark.parametrize(
        'kwargs',
        [
            {},
            {'max_steps': 100, 'max_evaluations': 5000},
            {'max_evaluations': 5000, 'convergence_threshold': 1e-6},
        ],
    )
    def test_no_warning_and_the_minimum_is_found(self, optimizer, kwargs):
        """An unknown or deprecated key only warns (L-BFGS-B 'disp': deprecated in scipy 1.17,
        'Unknown solver options' in 1.18), so warnings are errors here."""
        options, tol = get_optimizer_configuration(optimizer, num_parameters=2, **kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter('error', OptimizeWarning)
            warnings.simplefilter('error', DeprecationWarning)
            result = self._minimize(optimizer, options, tol)

        np.testing.assert_allclose(result.x, 0, atol=2e-3)

    def test_newton_cg_without_jac_raises(self):
        """Why Newton-CG is analytic-path-only: scipy refuses to run it without a gradient."""
        with pytest.raises(ValueError, match='Jacobian is required'):
            minimize(lambda x: float(x @ x), np.array([1.0, 2.0]), method='Newton-CG')


class TestStepLimit:
    """step_limit gives the limit in recorded steps, whatever the optimiser's own counter."""

    @pytest.mark.parametrize('optimizer', SUPPORTED)
    def test_step_budget_comes_back_unchanged(self, optimizer):
        options, _ = get_optimizer_configuration(optimizer, max_steps=7)

        assert step_limit(optimizer, options, 7) == 7

    def test_default_limit_is_read_from_the_options(self):
        options, _ = get_optimizer_configuration('trust-constr', convergence_threshold=1e-6)

        assert step_limit('trust-constr', options, None) == 1000

    def test_tnc_has_no_limit_without_a_budget(self):
        options, _ = get_optimizer_configuration('TNC')

        assert step_limit('TNC', options, None) is None


def test_registered_optimizer_can_be_created(monkeypatch):
    # register_optimizer changes the class-level registry: work on a copy
    monkeypatch.setattr(OptimizerConfigFactory, '_configs', dict(OptimizerConfigFactory._configs))

    class CustomConfig(OptimizerConfig):
        def get_options(self, num_parameters):
            return {'custom': num_parameters}

        def get_minimize_tol(self):
            return 0.5

        def validate_parameters(self, num_parameters):
            pass

    OptimizerConfigFactory.register_optimizer('CUSTOM', CustomConfig)

    assert get_optimizer_configuration('CUSTOM', num_parameters=3) == ({'custom': 3}, 0.5)
