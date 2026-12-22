import logging

from quantum_pipeline.configs import settings

# Every logger name get_logger has returned - then set_log_level can reach the
# ones made at import time, before --log-level was parsed.
_logger_names: set[str] = set()


def get_logger(name: str):
    """Return a logger, attaching the handler only once so records are not emitted twice."""
    logger = logging.getLogger(name)
    _logger_names.add(name)

    if not logger.hasHandlers():
        logger.setLevel(settings.LOG_LEVEL)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def set_log_level(level: int) -> None:
    """Set the level of every package logger, existing and future."""
    settings.LOG_LEVEL = level

    # Modules that call logging.getLogger(__name__) themselves inherit from this one.
    logging.getLogger('quantum_pipeline').setLevel(level)

    for name in _logger_names:
        logging.getLogger(name).setLevel(level)
