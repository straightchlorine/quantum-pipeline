"""CLI entry point for the quantum pipeline."""

import os

from quantum_pipeline.configs.budget import effective_budget, resolve_budget
from quantum_pipeline.configs.parsing.argparser import QuantumPipelineArgParser
from quantum_pipeline.drivers.molecule_loader import load_molecule
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError
from quantum_pipeline.utils.logger import get_logger

logger = get_logger('QuantumPipeline')


def _resolve_budget(kwargs) -> tuple[int | None, int | None]:
    """configs.budget.resolve_budget, plus the deprecation warning for --max-iterations."""
    max_steps, max_evaluations = resolve_budget(kwargs)
    legacy = kwargs.get('max_iterations')
    if legacy is not None:
        logger.warning(
            f'--max-iterations is deprecated; use --max-steps {legacy}. It now bounds optimiser '
            'steps only; objective calls are bounded by --max-evaluations.'
        )
    return max_steps, max_evaluations


def execute_simulation(**kwargs):
    threshold = None
    requested_steps, _ = _resolve_budget(kwargs)
    max_steps, max_evaluations = effective_budget(kwargs)
    if kwargs.get('convergence'):
        threshold = kwargs['threshold']
        logger.info(f'Applying convergence threshold {threshold} during minimization')
        if requested_steps is not None:
            logger.warning(
                f'--max-steps {requested_steps} ignored: --convergence takes precedence.'
            )

    # kafka_config is None unless --kafka is set, so the env override needs the guard.
    if kwargs['kafka'] and kwargs['kafka_config'] is not None and os.getenv('KAFKA_SERVERS'):
        kwargs['kafka_config'].servers = os.getenv('KAFKA_SERVERS')

    runner = VQERunner(
        filepath=kwargs['file'],
        basis_set=kwargs['basis'],
        max_steps=max_steps,
        convergence_threshold=threshold,
        max_evaluations=max_evaluations,
        optimizer=kwargs['optimizer'],
        ansatz_reps=kwargs['ansatz_reps'],
        ansatz_type=kwargs.get('ansatz_type', 'EfficientSU2'),
        default_shots=None if kwargs.get('exact') else kwargs.get('shots'),
        no_analytic=kwargs.get('no_analytic', False),
        seed=kwargs.get('seed'),
        init_strategy=kwargs.get('init_strategy'),
        init_sigma=kwargs.get('init_sigma'),
        freeze_core=kwargs.get('freeze_core', False),
        report=kwargs['report'],
        kafka=kwargs['kafka'],
        kafka_config=kwargs['kafka_config'] if kwargs['kafka'] else None,
        backend_config=kwargs['backend_config'],
        molecule_index=kwargs.get('molecule_index'),
        geometry_scale=kwargs.get('geometry_scale', 1.0),
    )
    runner.run()


def main():
    parser = QuantumPipelineArgParser()
    try:
        kwargs = parser.get_config()
    except InvalidSolverConfigError as e:
        # --dump resolves the budget too, so a --max-steps / --max-iterations clash lands here
        parser.parser.error(str(e))

    # checked not as an argparse type: a --load config may supply the path.
    molecule_file = kwargs.get('file')
    if molecule_file is not None and not os.path.isfile(molecule_file):
        parser.parser.error(f'--file {molecule_file}: no such file')
    if molecule_file is not None:
        # runner parses the file again; failing here keeps a wrong file a usage error.
        try:
            load_molecule(molecule_file)
        except (ValueError, TypeError, AttributeError, KeyError) as e:
            parser.parser.error(
                f'--file {molecule_file}: not a molecule file ({type(e).__name__}: {e})'
            )
    try:
        execute_simulation(**kwargs)
    except InvalidSolverConfigError as e:
        # on bad flag combination, not a crash:
        # - print usage and the reason,
        # - exit 2, without traceback
        parser.parser.error(str(e))
