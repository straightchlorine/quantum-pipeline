"""Tests for the Solver base class: IBM credentials, noise models and the choice of backend.

Nothing here talks to IBM Quantum; the service is replaced where it would be created."""

import os
from unittest.mock import MagicMock, patch

import pytest
from qiskit_ibm_runtime import QiskitRuntimeService

from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.settings import SUPPORTED_OPTIMIZERS
from quantum_pipeline.solvers.solver import Solver

CREDENTIALS = {
    'IBM_RUNTIME_CHANNEL': 'ibm_quantum',
    'IBM_RUNTIME_INSTANCE': 'ibm-q/open/main',
    'IBM_RUNTIME_TOKEN': 'abc123',
}


class _Solver(Solver):
    def solve(self):
        raise NotImplementedError


@pytest.fixture
def solver():
    return _Solver()


@pytest.fixture
def service(solver):
    """The IBM service as the solver sees it. The spec refuses methods the real one lacks:
    issue #124 was a call to get_backend, which does not exist."""
    service = MagicMock(spec=QiskitRuntimeService)
    with patch.object(solver, '_get_service', return_value=service):
        yield service


def _config(**overrides):
    values = {
        'local': True,
        'gpu': False,
        'optimization_level': 2,
        'min_num_qubits': None,
        'filters': None,
        'simulation_method': 'statevector',
        'gpu_opts': None,
        'noise': None,
    }
    return BackendConfig(**{**values, **overrides})


def test_optimizer_prompt_lists_names_with_descriptions(solver):
    prompt = solver.supported_optimizers_prompt()

    assert all(f'{name}: {text}' in prompt for name, text in SUPPORTED_OPTIMIZERS.items())


class TestGetService:
    @pytest.mark.parametrize('channel', ['ibm_quantum', 'ibm_cloud', 'local'])
    def test_credentials_come_from_the_environment(self, solver, channel):
        env = {**CREDENTIALS, 'IBM_RUNTIME_CHANNEL': channel}
        with (
            patch.dict(os.environ, env, clear=True),
            patch('quantum_pipeline.solvers.solver.QiskitRuntimeService') as service,
        ):
            assert solver._get_service() is service.return_value

        service.assert_called_once_with(
            channel=channel, instance='ibm-q/open/main', token='abc123'
        )

    @pytest.mark.parametrize(
        ('change', 'reason'),
        [
            ({'IBM_RUNTIME_CHANNEL': ''}, 'credentials not found'),
            ({'IBM_RUNTIME_INSTANCE': ''}, 'credentials not found'),
            ({'IBM_RUNTIME_TOKEN': ''}, 'credentials not found'),
            ({'IBM_RUNTIME_CHANNEL': 'LOCAL'}, 'Invalid IBM Quantum channel'),
        ],
    )
    def test_bad_credentials_never_reach_the_service(self, solver, change, reason):
        with (
            patch.dict(os.environ, {**CREDENTIALS, **change}, clear=True),
            patch('quantum_pipeline.solvers.solver.QiskitRuntimeService') as service,
            pytest.raises(RuntimeError, match='connection failed') as excinfo,
        ):
            solver._get_service()

        assert reason in str(excinfo.value.__cause__)
        service.assert_not_called()

    def test_failed_connection_keeps_the_cause(self, solver):
        with (
            patch.dict(os.environ, CREDENTIALS, clear=True),
            patch(
                'quantum_pipeline.solvers.solver.QiskitRuntimeService',
                side_effect=ValueError('boom'),
            ),
            pytest.raises(RuntimeError, match='connection failed') as excinfo,
        ):
            solver._get_service()

        assert str(excinfo.value.__cause__) == 'boom'


class TestNoiseModel:
    def test_model_is_built_from_the_named_backend(self, solver, service):
        with patch('quantum_pipeline.solvers.solver.NoiseModel') as noise_model:
            model = solver._get_noise_model('ibm_brisbane')

        service.backend.assert_called_once_with('ibm_brisbane')
        noise_model.from_backend.assert_called_once_with(service.backend.return_value)
        assert model is noise_model.from_backend.return_value

    def test_unknown_backend_is_an_error(self, solver, service):
        service.backend.side_effect = Exception('not found')

        with pytest.raises(RuntimeError, match='noise model for backend bad_backend'):
            solver._get_noise_model('bad_backend')


class TestLocalBackend:
    @pytest.fixture
    def aer(self):
        with patch('quantum_pipeline.solvers.solver.AerSimulator') as aer:
            yield aer

    def test_cpu(self, solver, aer):
        # GPU options in the config must not reach a CPU run
        solver.backend_config = _config(gpu_opts={'device': 'GPU'})

        assert solver.get_backend() is aer.return_value
        aer.assert_called_once_with(method='statevector', noise_model=None)
        aer.return_value.set_options.assert_not_called()

    @pytest.mark.parametrize(
        ('gpu_opts', 'passed'),
        [
            ({'device': 'GPU', 'cuStateVec_enable': True},) * 2,
            (None, {}),
        ],
    )
    def test_gpu(self, solver, aer, gpu_opts, passed):
        solver.backend_config = _config(gpu=True, gpu_opts=gpu_opts)

        assert solver.get_backend() is aer.return_value
        aer.assert_called_once_with(method='statevector', noise_model=None, **passed)

    @pytest.mark.parametrize('gpu', [False, True])
    def test_noise_model_is_used(self, solver, aer, gpu):
        solver.backend_config = _config(noise='ibm_brisbane', gpu=gpu)

        with patch.object(solver, '_get_noise_model') as get_noise_model:
            solver.get_backend()

        get_noise_model.assert_called_once_with('ibm_brisbane')
        assert aer.call_args.kwargs['noise_model'] is get_noise_model.return_value

    @pytest.mark.parametrize('seed', [0, 42])
    def test_seed_reaches_the_simulator(self, solver, seed):
        solver.backend_config = _config()
        solver.seed = seed

        assert solver.get_backend().options.seed_simulator == seed


class TestRemoteBackend:
    @pytest.mark.parametrize(
        'wanted',
        [{}, {'min_num_qubits': 5}, {'min_num_qubits': 5, 'filters': len}],
        ids=['any', 'min-qubits', 'min-qubits-and-filter'],
    )
    def test_only_the_given_requirements_are_asked_for(self, solver, service, wanted):
        solver.backend_config = _config(local=False, **wanted)

        assert solver.get_backend() is service.least_busy.return_value
        service.least_busy.assert_called_once_with(operational=True, **wanted)

    def test_no_backend_available_is_an_error(self, solver, service):
        solver.backend_config = _config(local=False)
        service.least_busy.side_effect = Exception('unavailable')

        with pytest.raises(RuntimeError, match='Backend retrieval failed'):
            solver.get_backend()


def test_missing_backend_config_is_an_error(solver):
    solver.backend_config = None

    with pytest.raises(RuntimeError, match='Backend configuration not set'):
        solver.get_backend()
