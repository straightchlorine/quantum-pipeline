import os
from abc import ABC, abstractmethod

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime import QiskitRuntimeService

from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.settings import SUPPORTED_OPTIMIZERS
from quantum_pipeline.structures.vqe_observation import VQEResult
from quantum_pipeline.utils.logger import get_logger


class Solver(ABC):
    """Base class for quantum solvers."""

    backend_config: BackendConfig
    seed: int | None = None

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    @abstractmethod
    def solve(self) -> VQEResult:
        """Run the quantum solver and return the result."""
        ...

    def supported_optimizers_prompt(self):
        supported_optimizers = ''
        for opt, description in SUPPORTED_OPTIMIZERS.items():
            supported_optimizers += f'{opt}: {description}'
        return supported_optimizers

    def __validate_env(self):
        """Validates the environment variables required for IBM Quantum authentication.

        Returns:
            tuple: (channel, instance, token) if validation succeeds.

        Raises:
            RuntimeError: If any required environment variable is missing or invalid.
        """
        channel = os.getenv('IBM_RUNTIME_CHANNEL')
        instance = os.getenv('IBM_RUNTIME_INSTANCE')
        token = os.getenv('IBM_RUNTIME_TOKEN')

        if not channel or not instance or not token:
            self.logger.error('IBM Quantum credentials not found.')
            raise RuntimeError('IBM Quantum credentials not found')

        if channel not in {'ibm_quantum', 'ibm_cloud', 'local'}:
            self.logger.error('Invalid IBM Quantum channel.')
            raise RuntimeError('Invalid IBM Quantum channel')

        return channel, instance, token

    def _get_service(self):
        """Authenticate and connect to the IBM Quantum platform.

        Raises:
            RuntimeError: If the environment credentials are invalid or the connection fails.
        """
        self.logger.info('Authenticating with IBM Quantum platform...')
        try:
            channel, instance, token = self.__validate_env()

            self.logger.info('Connecting to IBM Quantum...')
            service = QiskitRuntimeService(
                channel=channel,
                instance=instance,
                token=token,
            )
            self.logger.info('Connected to IBM Quantum.')

            return service

        except Exception as e:
            self.logger.error('IBM Quantum connection failed.')
            raise RuntimeError('IBM Quantum connection failed.') from e

    def _get_noise_model(self, backend):
        provider = self._get_service()

        try:
            self.logger.info(f'Initializing noise model based on {backend}...')
            backend = provider.backend(backend)
            noise_model = NoiseModel.from_backend(backend)
            self.logger.info('Initialized noise model.')
            self.logger.debug(f'Model:\n\n{noise_model}')
        except Exception as e:
            self.logger.error(f'Failed to get the noise model for backend {backend}.')
            raise RuntimeError(f'Failed to get the noise model for backend {backend}.') from e

        return noise_model

    def get_backend(self):
        if not self.backend_config:
            raise RuntimeError('Backend configuration not set.')

        noise_model = None
        if self.backend_config.noise:
            noise_model = self._get_noise_model(self.backend_config.noise)

        if self.backend_config.local:
            if self.backend_config.gpu:
                self.logger.info('Initializing Aer simulator backend with GPU acceleration...')

                backend = AerSimulator(
                    method=self.backend_config.simulation_method,
                    **(self.backend_config.gpu_opts or {}),
                    noise_model=noise_model if noise_model else None,
                )
            else:
                self.logger.info('Initializing Aer simulator backend...')
                backend = AerSimulator(
                    method=self.backend_config.simulation_method,
                    noise_model=noise_model if noise_model else None,
                )

            if self.seed is not None:
                backend.set_options(seed_simulator=self.seed)
                self.logger.info(f'Aer simulator seeded with seed_simulator={self.seed}.')

            self.logger.info('Aer simulator backend initialized.')
        else:
            try:
                service = self._get_service()
                config = self.backend_config

                kwargs = {
                    k: v
                    for k, v in (
                        ('min_num_qubits', config.min_num_qubits),
                        ('filters', config.filters),
                    )
                    if v is not None
                }
                if kwargs:
                    self.logger.info(f'Waiting for backend fitting the requirements: {config}...')
                else:
                    self.logger.info('Waiting for a least busy backend...')
                backend = service.least_busy(operational=True, **kwargs)
            except Exception as e:
                self.logger.error(f'Failed to get backend:\n\n{self.backend_config.to_dict()}\n')
                raise RuntimeError('Backend retrieval failed.') from e

            self.logger.info(f'Backend {backend.name} acquired.')
        return backend
