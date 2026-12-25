import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantum_pipeline.configs import settings
from quantum_pipeline.configs.budget import effective_budget
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.monitoring import init_performance_monitoring
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError
from quantum_pipeline.utils.logger import get_logger

_SENSITIVE_KEYS = {
    'password',
    'token',
    'secret',
    'pass',
    'key',
    'ssl_password',
    'sasl_plain_password',
    'sasl_plain_username',
}


def _redact_sensitive(data: Any, _depth: int = 0) -> Any:
    """Return a deep copy of data with sensitive values replaced by '***'."""
    if _depth > 10:
        return data
    if isinstance(data, dict):
        return {
            k: '***'
            if any(s in k.lower() for s in _SENSITIVE_KEYS)
            else _redact_sensitive(v, _depth + 1)
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [_redact_sensitive(v, _depth + 1) for v in data]
    return data


class ConfigurationManager:
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def create_kafka_config(self, args: argparse.Namespace) -> ProducerConfig:
        security_dict = {
            'ssl': args.ssl,
            'sasl_ssl': args.sasl_ssl,
            'ssl_check_hostname': args.disable_ssl_check_hostname,
            'cert_config': {
                # --ssl-cafile and its siblings are paths of their own, not names inside --ssl-dir
                'ssl_dir': args.ssl_dir if args.ssl_cafile is None else '',
                'ssl_cafile': args.ssl_cafile
                if args.ssl_cafile is not None
                else DEFAULTS['kafka']['security']['certs']['cafile'],
                'ssl_certfile': args.ssl_certfile
                if args.ssl_certfile is not None
                else DEFAULTS['kafka']['security']['certs']['certfile'],
                'ssl_keyfile': args.ssl_keyfile
                if args.ssl_keyfile is not None
                else DEFAULTS['kafka']['security']['certs']['keyfile'],
                'ssl_password': args.ssl_password,
                'ssl_crlfile': args.ssl_crlfile,
                'ssl_ciphers': args.ssl_ciphers,
            },
            'sasl_opts': {
                'sasl_mechanism': args.sasl_mechanism,
                'sasl_plain_username': args.sasl_plain_username,
                'sasl_plain_password': args.sasl_plain_password,
                'sasl_kerberos_service_name': args.sasl_kerberos_service_name,
                'sasl_kerberos_domain_name': args.sasl_kerberos_domain_name,
            },
        }

        return ProducerConfig.from_dict(
            {
                'servers': args.servers,
                'topic': args.topic,
                'security': security_dict,
                'retries': args.retries,
                'retry_delay': args.retry_delay,
                'kafka_retries': args.internal_retries,
                'acks': args.acks,
                'timeout': args.timeout,
            }
        )

    def create_backend_config(self, args: argparse.Namespace) -> BackendConfig:
        return BackendConfig.from_dict(
            {
                'local': not args.ibm,
                'min_num_qubits': args.min_qubits,
                'optimization_level': args.optimization_level,
                'filters': None,
                'gpu': args.gpu,
                'gpu_opts': DEFAULTS['backend']['gpu_opts'].copy(),
                'simulation_method': args.simulation_method,
                'noise': args.noise,
            }
        )

    def dump(self, args: argparse.Namespace, config: dict[str, Any]):
        self.logger.debug('Dumping configuration into the file...')

        # create a copy thats JSON serializable
        config_dict = deepcopy(config)
        # the file records the budgets the run uses, so --load reproduces it: --max-iterations is
        # folded into max_steps and the default step limit is written out, not left null.
        config_dict['max_steps'], config_dict['max_evaluations'] = effective_budget(config_dict)
        config_dict.pop('max_iterations', None)
        config_dict['backend_config'] = self.create_backend_config(args)
        config_dict['kafka_config'] = self.create_kafka_config(args)
        config_dict['backend_config'] = config_dict['backend_config'].to_dict()
        config_dict['kafka_config'] = config_dict['kafka_config'].to_dict()

        for k in list(config_dict.keys()):
            if k in config_dict.get('backend_config', {}):
                config_dict.pop(k)
            if k in config_dict.get('kafka_config', {}):
                config_dict.pop(k)

        file_name = Path(args.file).stem
        basis_set = args.basis
        optimizer = args.optimizer
        backend_local = 'api' if args.ibm else 'local'
        current_date = datetime.now(timezone.utc).strftime('%Y%m%d')

        file_path = f'{file_name}-{basis_set}-{optimizer}-{backend_local}-{current_date}.json'
        self.config_path = Path(settings.RUN_CONFIGS, file_path)

        try:
            with open(self.config_path, 'w') as file:
                json.dump(config_dict, file, indent=4)
        except Exception as e:
            self.logger.error(f'Failed to save configuration: {e}')
            raise

        self.logger.info(f'Configuration saved to:\n\n{file_path}\n')
        self.logger.debug(f'Arguments:\n\n{_redact_sensitive(vars(args))}\n')
        self.logger.debug(f'Configurations:\n\n{_redact_sensitive(config_dict)}\n')

    def load(self, file_path: str) -> dict[str, Any]:
        try:
            self.logger.debug(f'Loading configuration from:\n\n{file_path}\n')
            with open(file_path) as file:
                config_dict: dict[str, Any] = json.load(file)

            # A molecule file is valid JSON too (a list); only --dump writes both sections.
            if not isinstance(config_dict, dict) or not all(
                isinstance(config_dict.get(k), dict) for k in ('backend_config', 'kafka_config')
            ):
                raise InvalidSolverConfigError(
                    f'--load {file_path}: not a configuration written by --dump '
                    '(expected a JSON object with backend_config and kafka_config)'
                )

            # reconstruct config objects
            backend_config = BackendConfig.from_dict(config_dict['backend_config'])
            kafka_config = ProducerConfig.from_dict(config_dict['kafka_config'])

            config_dict['backend_config'] = backend_config
            config_dict['kafka_config'] = kafka_config

            # files dumped before --max-iterations became an alias of --max-steps carry
            # max_iterations: 100, that would otherwise override the CLI and run 100 steps.
            legacy = config_dict.pop('max_iterations', None)
            if legacy is not None:
                self.logger.warning(
                    f'Ignoring max_iterations={legacy} in {file_path}: it is a deprecated alias. '
                    'Set max_steps in the file to choose the step budget.'
                )

            self.logger.info(f'Configuration loaded from:\n\n{file_path}\n')
            loaded = {**config_dict, 'kafka_config': kafka_config.to_dict()}
            self.logger.debug(f'Loaded configurations:\n\n{_redact_sensitive(loaded)}\n')
            return config_dict

        except FileNotFoundError:
            self.logger.error(f'Configuration file not found: {file_path}')
            raise
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self.logger.error(f'Failed to parse JSON configuration: {e}')
            raise InvalidSolverConfigError(
                f'--load {file_path}: not a configuration written by --dump (not valid JSON: {e})'
            ) from e

    def get_config(self, args: argparse.Namespace) -> dict[str, Any]:
        config_dict = dict(vars(args))
        config_dict['kafka_config'] = self.create_kafka_config(args)
        config_dict['backend_config'] = self.create_backend_config(args)

        # a loaded file wins over every CLI value
        if args.load:
            config_dict.update(self.load(args.load))

        # config_dict, not args: a loaded file decides this too
        if config_dict['enable_performance_monitoring']:
            self.logger.info('Initializing performance monitoring')
            export_format = config_dict['performance_export_format']
            init_performance_monitoring(
                enabled=True,
                collection_interval=config_dict['performance_interval'],
                pushgateway_url=config_dict['performance_pushgateway'],
                export_format=['json', 'prometheus']
                if export_format == 'both'
                else [export_format],
            )

        if args.dump:
            self.dump(args, config_dict)

        return config_dict
