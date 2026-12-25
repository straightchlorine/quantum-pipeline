"""Shared fixtures: configs, monitoring state, reports and a finished run."""

import logging
import re
import tempfile
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import pytest
from qiskit.circuit.library import efficient_su2
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from reportlab import rl_config

from quantum_pipeline.configs import settings
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.configs.module.security import SecurityConfig
from quantum_pipeline.structures.vqe_observation import (
    VQEDecoratedResult,
    VQEInitialData,
    VQEProcess,
    VQEResult,
)
from quantum_pipeline.utils import logger as qp_logger
from quantum_pipeline.utils.schema_registry import SchemaRegistry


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


class PdfPage(NamedTuple):
    text: str  # the drawn strings in drawing order, parentheses still escaped
    images: list[tuple[float, ...]]  # x, y, width and height of each, from the lower left


@pytest.fixture
def pdf_pages(monkeypatch):
    """Read a report back page by page. Switches page compression off for reports made in the test."""
    monkeypatch.setattr(rl_config, 'pageCompression', 0)

    def read(path) -> list[PdfPage]:
        streams = re.findall(rb'stream\r?\n(.*?)endstream', path.read_bytes(), re.DOTALL)
        # a page's stream starts by setting its coordinate system; images and fonts do not
        pages = [s for s in streams if s.startswith(b'1 0 0 1 0 0 cm')]
        return [
            PdfPage(
                text=b' '.join(re.findall(rb'\((.*?)(?<!\\)\) Tj', page)).decode('latin-1'),
                images=[
                    tuple(float(n) for n in (x, y, width, height))
                    for width, height, x, y in re.findall(
                        rb'([\d.]+) 0 0 ([\d.]+) (-?[\d.]+) (-?[\d.]+) cm\s+/\S+ Do', page
                    )
                ],
            )
            for page in pages
        ]

    return read


@pytest.fixture
def registry():
    """The real registry client without the network: publishing hands out the ids 1, 2, ..."""
    registry = SchemaRegistry()

    def publish(name):
        record = registry.cache[name]
        record.id = len(registry._by_id) + 1
        registry._by_id[record.id] = record.schema
        return True

    with patch.object(registry, 'publish_schema', side_effect=publish):
        yield registry


@pytest.fixture
def decorated_result() -> VQEDecoratedResult:
    """A finished run with a value of its own in every field that is sent to Kafka."""
    ansatz = efficient_su2(2, reps=2)  # 12 parameters, so that θ[10] sorts before θ[2] by name
    start = np.linspace(0.1, 1.2, ansatz.num_parameters)

    initial_data = VQEInitialData(
        backend='aer_simulator',
        num_qubits=2,
        hamiltonian=[('ZZ', 0.5 + 0j), ('XI', -0.3 + 0.1j)],
        num_parameters=ansatz.num_parameters,
        initial_parameters=start,
        noise_backend='undef',
        optimizer='COBYLA',
        ansatz=ansatz,
        ansatz_reps=2,
        default_shots=1024,
        seed=42,
        init_strategy='hf',
        ansatz_name='RealAmplitudes',
        exact_estimator=True,
    )
    evaluations = [
        VQEProcess(1, start, np.float64(-0.5), np.float64(0.02), None, None, np.float64(-0.5)),
        VQEProcess(
            iteration=2,
            parameters=start + 0.05,
            result=np.float64(-0.7),
            std=np.float64(0.01),
            energy_delta=np.float64(-0.2),
            parameter_delta_norm=np.float64(0.17),
            cumulative_min_energy=np.float64(-0.7),
        ),
    ]

    return VQEDecoratedResult(
        vqe_result=VQEResult(
            initial_data=initial_data,
            iteration_list=evaluations,
            minimum=np.float64(-0.71),
            optimal_parameters=start + 0.06,
            maxcv=np.float64(0.001),
            minimization_time=np.float64(1.23),
            nuclear_repulsion_energy=np.float64(0.715),
            success=True,
            nfev=20,
            nit=3,
            core_energy=np.float64(-7.8),
        ),
        molecule=MoleculeInfo(
            symbols=['Li', 'H'],
            coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.5949]],
            multiplicity=1,
            charge=0,
            masses=np.array([6.94, 1.008]),
        ),
        basis_set='sto3g',
        hamiltonian_time=np.float64(0.1),
        mapping_time=np.float64(0.2),
        vqe_time=np.float64(0.9),
        total_time=np.float64(1.2),
        molecule_id=3,
        geometry_scale=1.25,
        performance_start={'system': {'cpu': {'percent': 25.5}}, 'gpu': [{'power_draw': 50.0}]},
        performance_end={'system': {'cpu': {'percent': 75.0}}, 'gpu': [{'power_draw': 200.0}]},
    )
