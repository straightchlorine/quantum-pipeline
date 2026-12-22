"""Factory for optimizer-specific scipy.optimize.minimize configurations used by VQE."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

from quantum_pipeline.configs.constants import (
    COBYLA_DEFAULT_MAXITER,
    LBFGSB_DEFAULT_MAXITER,
    NEWTON_CG_DEFAULT_MAXITER,
    SLSQP_DEFAULT_MAXITER,
    TRUSTCONSTR_DEFAULT_MAXITER,
)
from quantum_pipeline.configs.defaults import DEFAULTS

# Convergence tolerance the pinned optimisers are set to under a step budget.
# Defaults (1e-4 to 1e-8, depends on the optimiser) would end a slowly descending
# run at a threshold-chosen point before its outcome is decided.
# Stopping rule would then depend on the optimiser's private default.
#
# At 1e-15 the only tolerance exits left are numerical floors, and a run ends where the landscape
# or the step budget says.
STEP_BUDGET_TOLERANCE = 1e-15

# Here it should be decided there the tollerance is pinned.
# Defines options for each optimizer to set to STEP_BUDGET_TOLERANCE under the step budget.
# (see OptimizerConfig._pin).
# Optimizer missing -> stops on scipy's defaults.
_STEP_BUDGET_PINS: dict[str, tuple[str, ...]] = {
    'L-BFGS-B': ('ftol', 'gtol'),
    'SLSQP': ('ftol',),
    'trust-constr': ('xtol', 'gtol'),
    'Nelder-Mead': ('xatol', 'fatol'),
    # pinning xtol it moved the answer by 0.6 Ha at a 100-call cap;
    # ftol looks like the real termination tolerance.
    'Powell': ('ftol',),
    # ftol=-1 becomes 0.0 inside TNC, which loosens the stop instead of tightening it
    'TNC': ('xtol', 'gtol'),
    # BFGS, CG and COBYLA stop on scipy's own tolerances.
    # Pinning them costs 1.1-4.3x the evaluations for <=2e-5 Ha. It also flips the success
    # to False. That is the ML label for the future setup.
    # COBYLA is the default, so pin converged CLI runs into budget hits.
    # In case of Newton-CG the only tolerance is xtol; pinning changed nothing in testing
    # leaving the default.
}

# Optimisers starting scipy iteration counter at 1:
# N recorded steps therefore need maxiter = N + 1.
_COUNTER_STARTS_AT_ONE = frozenset({'trust-constr', 'Nelder-Mead'})

# COBYLA's maxiter caps objective calls, not steps.
STEP_LIMIT_COUNTS_CALLS = frozenset({'COBYLA'})


def _scipy_maxiter(optimizer_name: str, steps: int) -> int:
    """The `maxiter` that makes scipy record `steps` steps for this optimiser."""
    return steps + 1 if optimizer_name in _COUNTER_STARTS_AT_ONE else steps


def step_limit(optimizer: str, options: dict[str, Any], max_steps: int | None) -> int | None:
    """The step limit scipy was given, as a count of recorded steps; None when it has none.

    COBYLA's limit is a count of objective calls (STEP_LIMIT_COUNTS_CALLS). scipy's TNC has no
    `maxiter`; VQESolver enforces `max_steps` for it, so that is the limit.
    """
    maxiter = options.get('maxiter')
    if maxiter is None:
        return max_steps
    return maxiter - 1 if optimizer in _COUNTER_STARTS_AT_ONE else int(maxiter)


class OptimizerConfig(ABC):
    """Abstract base class for optimizer configurations."""

    def __init__(
        self,
        *,
        max_steps: int | None = None,
        max_evaluations: int | None = None,
        convergence_threshold: float | None = None,
    ):
        if max_steps is not None and convergence_threshold is not None:
            raise ValueError(
                'max_steps and convergence_threshold are mutually exclusive. '
                'Please specify only one.'
            )

        self.max_steps = max_steps
        self.max_evaluations = max_evaluations
        self.convergence_threshold = convergence_threshold
        self.logger = logging.getLogger(__name__)

    def _pin(self, optimizer_name: str, options: dict[str, Any]) -> None:
        """Set the optimiser's pinned tolerances in `options` when a step budget is given."""
        if self.max_steps is not None:
            for key in _STEP_BUDGET_PINS.get(optimizer_name, ()):
                options[key] = STEP_BUDGET_TOLERANCE

    @abstractmethod
    def get_options(self, num_parameters: int) -> dict[str, Any]:
        """Get optimizer-specific options dict for scipy.optimize.minimize."""

    @abstractmethod
    def get_minimize_tol(self) -> float | None:
        """Get the tolerance parameter for scipy.optimize.minimize."""

    @abstractmethod
    def validate_parameters(self, num_parameters: int) -> None:
        """Validate parameters and log warnings if needed."""


class LBFGSBConfig(OptimizerConfig):
    """Configuration for L-BFGS-B optimizer.

    `max_steps` sets `maxiter` with `ftol`/`gtol` pinned (`_STEP_BUDGET_PINS`), so scipy stops
    later than with its defaults but may still stop before the cap;

    `convergence_threshold` sets `ftol`/`gtol` under a high `maxiter` cap; with
    neither, only `maxiter` is set and scipy tolerances apply.

    `max_evaluations` sets `maxfun` in every branch, independently of the step budget.
    """

    def get_options(self, num_parameters: int) -> dict[str, Any]:
        # NOTE: 'disp' is deprecated for L-BFGS-B
        options: dict[str, Any] = {}

        if self.max_steps is not None:
            # The pinned tolerances make scipy stop later than its defaults would; it still
            # might stop before maxiter.
            options['maxiter'] = self.max_steps

        elif self.convergence_threshold is not None:
            # Cap iterations high so ftol/gtol decide when to stop.
            options['maxiter'] = LBFGSB_DEFAULT_MAXITER
            options['ftol'] = self.convergence_threshold
            options['gtol'] = self.convergence_threshold

        else:
            options['maxiter'] = LBFGSB_DEFAULT_MAXITER
            # Let scipy use its default tolerances

        # Emitted in every branch, so convergence mode also has a bound on objective calls.
        if self.max_evaluations is not None:
            options['maxfun'] = self.max_evaluations

        self._pin('L-BFGS-B', options)
        return options

    def get_minimize_tol(self) -> float | None:
        return None

    def validate_parameters(self, num_parameters: int) -> None:
        if self.max_steps is not None and self.max_steps < 1:
            self.logger.warning(f'L-BFGS-B max_steps {self.max_steps} should be >= 1')


class COBYLAConfig(OptimizerConfig):
    """Configuration for COBYLA optimizer.

    Only `maxiter` (from `max_steps`) goes into the options; `max_evaluations` is not mapped.
    `convergence_threshold` is passed as scipy `tol`; under a step budget nothing is pinned.
    """

    def get_options(self, num_parameters: int) -> dict[str, Any]:
        maxiter = self.max_steps if self.max_steps is not None else COBYLA_DEFAULT_MAXITER

        return {
            'disp': False,
            'maxiter': maxiter,
        }

    def get_minimize_tol(self) -> float | None:
        # COBYLA uses global tolerance parameter
        return self.convergence_threshold

    def validate_parameters(self, num_parameters: int) -> None:
        if self.max_steps is not None:
            min_recommended = num_parameters + 2
            if self.max_steps < min_recommended:
                self.logger.warning(
                    f'COBYLA max_steps {self.max_steps} is less than recommended '
                    f'{min_recommended} for {num_parameters} parameters. This may cause early termination.'
                )


class SLSQPConfig(OptimizerConfig):
    """Configuration for SLSQP optimizer.

    `maxiter` (from `max_steps`) always goes into the options; `max_evaluations` is not mapped.
    `convergence_threshold` is set both as option `ftol` and as scipy `tol`; under a step budget
    `ftol` is pinned (`_STEP_BUDGET_PINS`).
    """

    def get_options(self, num_parameters: int) -> dict[str, Any]:
        maxiter = self.max_steps if self.max_steps is not None else SLSQP_DEFAULT_MAXITER

        options: dict[str, Any] = {'disp': False, 'maxiter': maxiter}

        if self.convergence_threshold is not None:
            options['ftol'] = self.convergence_threshold

        self._pin('SLSQP', options)
        return options

    def get_minimize_tol(self) -> float | None:
        return self.convergence_threshold

    def validate_parameters(self, num_parameters: int) -> None:
        if self.max_steps is not None and self.max_steps < 1:
            self.logger.warning(f'SLSQP max_steps {self.max_steps} should be >= 1')


class TrustConstrConfig(OptimizerConfig):
    """Configuration for trust-constr optimizer.

    `max_steps` sets `maxiter` (one above it, see `_scipy_maxiter`) with `xtol`/`gtol` pinned
    (`_STEP_BUDGET_PINS`), so scipy stops later than with its defaults but may still stop before
    the cap; otherwise only `maxiter` is set and `convergence_threshold` is passed as scipy `tol`.
    scipy has no evaluation cap here, so `max_evaluations` is not mapped.
    """

    def get_options(self, num_parameters: int) -> dict[str, Any]:
        steps = self.max_steps if self.max_steps is not None else TRUSTCONSTR_DEFAULT_MAXITER
        options: dict[str, Any] = {
            'disp': False,
            'maxiter': _scipy_maxiter('trust-constr', steps),
        }
        # The pinned tolerances make scipy stop later than its defaults would; it may still stop
        # before maxiter.
        self._pin('trust-constr', options)
        return options

    def get_minimize_tol(self) -> float | None:
        return self.convergence_threshold

    def validate_parameters(self, num_parameters: int) -> None:
        if self.max_steps is not None and self.max_steps < 1:
            self.logger.warning(f'trust-constr max_steps {self.max_steps} should be >= 1')


class GenericConfig(OptimizerConfig):
    """Generic configuration for scipy optimizers not requiring custom logic.

    Sets `maxiter` from `max_steps` or a per-optimizer default (one above it for Nelder-Mead, see
    `_scipy_maxiter`). TNC counts objective calls, so it sets `maxfun` from `max_evaluations`,
    falling back to DEFAULTS['max_evaluations'], never to the step budget.
    scipy's TNC has no step cap, so VQESolver enforces `max_steps` for it from the step callback.
    `convergence_threshold` is passed as scipy `tol`. Under a step budget the optimiser's
    tolerance options in `_STEP_BUDGET_PINS` are pinned; BFGS and CG are not.
    """

    _DEFAULT_MAXITER: ClassVar[dict[str, int]] = {
        'Nelder-Mead': 5000,  # gradient-free simplex; slow - needs high budget
        'Powell': 10000,  # gradient-free conjugate-directions; one iter /approx n line searches
        'BFGS': 1000,  # quasi-Newton; fast convergence, limit by outer iterations
        'CG': 2000,  # conjugate gradient; moderate convergence
        # Newton-CG requires jac, so only the analytic path runs it.
        'Newton-CG': NEWTON_CG_DEFAULT_MAXITER,
    }

    # Optimizers that use 'maxfun' instead of 'maxiter'
    _USES_MAXFUN: ClassVar[set[str]] = {'TNC'}

    def __init__(
        self,
        optimizer_name: str,
        *,
        max_steps: int | None = None,
        max_evaluations: int | None = None,
        convergence_threshold: float | None = None,
    ):
        super().__init__(
            max_steps=max_steps,
            max_evaluations=max_evaluations,
            convergence_threshold=convergence_threshold,
        )
        self.optimizer_name = optimizer_name

    def _effective_maxiter(self) -> int:
        steps = (
            self.max_steps
            if self.max_steps is not None
            else self._DEFAULT_MAXITER.get(self.optimizer_name, 1000)
        )
        return _scipy_maxiter(self.optimizer_name, steps)

    def get_options(self, num_parameters: int) -> dict[str, Any]:
        if self.optimizer_name in self._USES_MAXFUN:
            budget = (
                self.max_evaluations
                if self.max_evaluations is not None
                else DEFAULTS['max_evaluations']
            )
            options: dict[str, Any] = {'disp': False, 'maxfun': budget}
        else:
            options = {'disp': False, 'maxiter': self._effective_maxiter()}
        self._pin(self.optimizer_name, options)
        return options

    def get_minimize_tol(self) -> float | None:
        return self.convergence_threshold

    def validate_parameters(self, num_parameters: int) -> None:
        if self.max_steps is not None and self.max_steps < 1:
            self.logger.warning(f'{self.optimizer_name} max_steps {self.max_steps} should be >= 1')


class OptimizerConfigFactory:
    """Factory class for creating optimizer-specific configurations."""

    _configs: ClassVar[dict[str, Callable[..., OptimizerConfig]]] = {
        'L-BFGS-B': LBFGSBConfig,
        'COBYLA': COBYLAConfig,
        'SLSQP': SLSQPConfig,
        'Nelder-Mead': lambda **kw: GenericConfig('Nelder-Mead', **kw),
        'Powell': lambda **kw: GenericConfig('Powell', **kw),
        'BFGS': lambda **kw: GenericConfig('BFGS', **kw),
        'CG': lambda **kw: GenericConfig('CG', **kw),
        'TNC': lambda **kw: GenericConfig('TNC', **kw),
        'Newton-CG': lambda **kw: GenericConfig('Newton-CG', **kw),
        'trust-constr': TrustConstrConfig,
    }

    @classmethod
    def create_config(
        cls,
        optimizer: str,
        *,
        max_steps: int | None = None,
        max_evaluations: int | None = None,
        convergence_threshold: float | None = None,
    ) -> OptimizerConfig:
        """
        Create optimizer-specific configuration.

        Args:
            optimizer: Name of the optimizer ('L-BFGS-B', 'COBYLA', 'SLSQP', etc.)
            max_steps: Maximum number of optimiser steps, scipy `maxiter` (mutually exclusive
                with convergence_threshold)
            max_evaluations: Maximum number of objective calls, scipy `maxfun`
            convergence_threshold: Convergence threshold for optimization

        Raises:
            ValueError: If optimizer is not supported
        """
        if optimizer not in cls._configs:
            raise ValueError(
                f'Unsupported optimizer: {optimizer}. '
                f'Supported optimizers: {list(cls._configs.keys())}'
            )

        config_class = cls._configs[optimizer]
        return config_class(
            max_steps=max_steps,
            max_evaluations=max_evaluations,
            convergence_threshold=convergence_threshold,
        )

    @classmethod
    def get_supported_optimizers(cls) -> list[str]:
        return list(cls._configs.keys())

    @classmethod
    def register_optimizer(cls, name: str, config_class: Callable[..., OptimizerConfig]) -> None:
        cls._configs[name] = config_class


def get_optimizer_configuration(
    optimizer: str,
    *,
    max_steps: int | None = None,
    max_evaluations: int | None = None,
    convergence_threshold: float | None = None,
    num_parameters: int = 0,
) -> tuple[dict[str, Any], float | None]:
    """Return (options dict, scipy `tol`) for the given optimizer.

    Every budget is keyword-only: their order has changed more than once, so a positional call
    would bind a tolerance to a call budget without failing.

    Args:
        max_steps: Optimiser step budget, scipy `maxiter`.
        max_evaluations: Objective-call budget, scipy `maxfun`.
        num_parameters: Only used to warn when a COBYLA budget is below `num_parameters + 2`.

    Raises:
        ValueError: If the optimizer is unsupported, or if both `max_steps` and
            `convergence_threshold` are set.
    """
    config = OptimizerConfigFactory.create_config(
        optimizer=optimizer,
        max_steps=max_steps,
        max_evaluations=max_evaluations,
        convergence_threshold=convergence_threshold,
    )

    config.validate_parameters(num_parameters)
    options = config.get_options(num_parameters)
    minimize_tol = config.get_minimize_tol()

    return options, minimize_tol
