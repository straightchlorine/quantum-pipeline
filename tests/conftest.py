"""Shared fixtures for config dataclasses and monitoring state."""

import logging
import tempfile
from pathlib import Path

import pytest

from quantum_pipeline.configs import settings
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.configs.module.security import SecurityConfig
from quantum_pipeline.utils import logger as qp_logger


@pytest.fixture(autouse=True)
def restore_log_levels():
    """--log-level sets every package logger; undo it so one test does not mute the next."""
    level = settings.LOG_LEVEL
    package = logging.getLogger('quantum_pipeline')
    package_level = package.level
    saved = {name: logging.getLogger(name).level for name in qp_logger._logger_names}
    yield
    settings.LOG_LEVEL = level
    package.setLevel(package_level)
    for name in list(qp_logger._logger_names):
        logging.getLogger(name).setLevel(saved.get(name, logging.NOTSET))


@pytest.fixture
def sample_backend_config() -> BackendConfig:
    """Local statevector simulator, no GPU or noise."""
    return BackendConfig(
        local=True,
        gpu=False,
        optimization_level=2,
        min_num_qubits=4,
        filters=None,
        simulation_method='statevector',
        gpu_opts=None,
        noise=None,
    )


@pytest.fixture
def sample_security_config() -> SecurityConfig:
    """The shipped default, not a hand-rolled config, so tests follow DEFAULTS."""
    return SecurityConfig.get_default()


@pytest.fixture
def sample_producer_config(sample_security_config: SecurityConfig) -> ProducerConfig:
    """Minimal ProducerConfig wired to the sample security config."""
    return ProducerConfig(
        servers='localhost:9092',
        topic='test-topic',
        security=sample_security_config,
    )


@pytest.fixture
def clean_global_monitor():
    """Reset the PerformanceMonitor singleton so monitoring state does not leak between tests."""
    from quantum_pipeline.monitoring import performance_monitor

    original_monitor = performance_monitor._global_monitor
    performance_monitor._global_monitor = None
    yield
    performance_monitor._global_monitor = original_monitor


@pytest.fixture
def temp_metrics_dir() -> Path:
    """Temporary directory for metrics file output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)
