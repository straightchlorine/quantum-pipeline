"""One rule that turns the budget flags into the budgets a run uses.

Shared by the CLI and the configuration manager.
Ensures a dumped file holds exactly what the run that dumped it used.
"""

from collections.abc import Mapping
from typing import Any

from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError


def resolve_budget(config: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Collapse --max-steps, --max-evaluations and the deprecated --max-iterations.

    Returns (max_steps, max_evaluations). A step budget of None means the flag was absent
    (effective_budget applies DEFAULTS['max_steps']); None from argparse always means absent.

    Raises:
        InvalidSolverConfigError: If the alias and --max-steps are both given.
    """
    max_steps = config.get('max_steps')
    legacy = config.get('max_iterations')
    if legacy is not None:
        if max_steps is not None:
            raise InvalidSolverConfigError(
                '--max-iterations is a deprecated alias of --max-steps; give only one of them'
            )
        max_steps = legacy

    max_evaluations = config.get('max_evaluations')
    if max_evaluations is None:
        max_evaluations = DEFAULTS['max_evaluations']
    return max_steps, max_evaluations


def effective_budget(config: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """The (max_steps, max_evaluations) a run takes: the step limit is None under --convergence.

    --convergence takes precedence over any step limit; the evaluation ceiling stays, since
    convergence mode has no other bound on objective calls.
    """
    max_steps, max_evaluations = resolve_budget(config)
    if config.get('convergence'):
        return None, max_evaluations
    return DEFAULTS['max_steps'] if max_steps is None else max_steps, max_evaluations
