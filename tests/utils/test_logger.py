"""set_log_level reaches every logger of the package."""

import logging

from quantum_pipeline.utils.logger import get_logger, set_log_level


def test_set_log_level_reaches_module_loggers_and_named_ones():
    """optimizer_config and others use logging.getLogger(__name__), not get_logger."""
    named = get_logger('VQESolver')
    module = logging.getLogger('quantum_pipeline.solvers.optimizer_config')

    set_log_level(logging.ERROR)
    assert not named.isEnabledFor(logging.WARNING)
    assert not module.isEnabledFor(logging.WARNING)

    set_log_level(logging.DEBUG)
    assert named.isEnabledFor(logging.DEBUG)
    assert module.isEnabledFor(logging.DEBUG)
