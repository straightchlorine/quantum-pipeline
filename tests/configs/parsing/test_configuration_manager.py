import json
import logging
from argparse import Namespace
from unittest.mock import patch

import pytest

from quantum_pipeline.cli import _resolve_budget
from quantum_pipeline.configs.budget import effective_budget
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.configs.parsing.configuration_manager import ConfigurationManager
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError


@pytest.fixture
def config_manager():
    """Fixture to provide a ConfigurationManager."""
    return ConfigurationManager()


@pytest.fixture
def sample_args():
    """Fixture to provide sample command line arguments."""
    args = Namespace()

    # Kafka related args
    args.servers = 'localhost:9092'
    args.topic = 'test-topic'
    args.ssl = False
    args.sasl_ssl = False
    args.disable_ssl_check_hostname = False
    args.ssl_dir = '/path/to/ssl'
    args.ssl_cafile = None
    args.ssl_certfile = None
    args.ssl_keyfile = None
    args.ssl_password = None
    args.ssl_crlfile = None
    args.ssl_ciphers = None
    args.sasl_mechanism = None
    args.sasl_plain_username = None
    args.sasl_plain_password = None
    args.sasl_kerberos_service_name = None
    args.sasl_kerberos_domain_name = None
    args.retries = 3
    args.retry_delay = 2
    args.internal_retries = 5
    args.acks = 'all'
    args.timeout = 10

    # Backend related args
    args.ibm = True
    args.min_qubits = 5
    args.optimization_level = 1
    args.gpu = False
    args.simulation_method = 'statevector'
    args.noise = 'ibm_brisbane'

    # Other args
    args.file = 'test_file.json'
    args.basis = 'STO-3G'
    args.optimizer = 'COBYLA'
    args.dump = False
    args.load = None

    return args


def test_create_kafka_config(config_manager, sample_args):
    """Test creating Kafka configuration from arguments."""
    kafka_config = config_manager.create_kafka_config(sample_args)

    assert isinstance(kafka_config, ProducerConfig)
    assert kafka_config.servers == 'localhost:9092'
    assert kafka_config.topic == 'test-topic'
    assert kafka_config.security.ssl is False
    assert kafka_config.security.sasl_ssl is False
    assert kafka_config.security.ssl_check_hostname is False
    assert kafka_config.retries == 3
    assert kafka_config.retry_delay == 2
    assert kafka_config.kafka_retries == 5
    assert kafka_config.acks == 'all'
    assert kafka_config.timeout == 10


def test_create_backend_config(config_manager, sample_args):
    """Test creating Backend configuration from arguments."""
    backend_config = config_manager.create_backend_config(sample_args)

    assert isinstance(backend_config, BackendConfig)
    assert backend_config.local is False
    assert backend_config.min_num_qubits == 5
    assert backend_config.optimization_level == 1
    assert backend_config.gpu is False
    assert backend_config.simulation_method == 'statevector'
    # --noise must reach BackendConfig, else runs execute noiseless + mislabeled
    assert backend_config.noise == 'ibm_brisbane'


def test_create_backend_config_propagates_noise(config_manager, sample_args):
    """Regression: --noise must flow into BackendConfig (was silently dropped)."""
    sample_args.noise = 'thermal_relaxation'
    assert config_manager.create_backend_config(sample_args).noise == 'thermal_relaxation'

    sample_args.noise = None  # noiseless run stays noiseless
    assert config_manager.create_backend_config(sample_args).noise is None


@patch('quantum_pipeline.configs.settings')
@patch('json.dump')
@patch('builtins.open')
def test_dump_configuration(mock_open, mock_json_dump, mock_settings, config_manager, sample_args):
    """Test dumping configuration to a file."""
    sample_args.dump = True
    mock_settings.RUN_CONFIGS = '/mock/path'

    config = {
        'backend_config': config_manager.create_backend_config(sample_args),
        'kafka_config': config_manager.create_kafka_config(sample_args),
        'some_other_config': 'value',
    }

    config_manager.dump(sample_args, config)

    mock_open.assert_called_once()
    mock_json_dump.assert_called_once()


@patch('builtins.open')
def test_load_configuration(mock_open, config_manager):
    """Test loading configuration from a file."""
    mock_file_content = json.dumps(
        {
            'backend_config': {
                'local': True,
                'gpu': False,
                'optimization_level': 1,
                'min_num_qubits': 5,
                'simulation_method': 'statevector',
            },
            'kafka_config': {
                'servers': 'localhost:9092',
                'topic': 'test-topic',
                'security': {'ssl': False, 'sasl_ssl': False, 'ssl_check_hostname': False},
                'retries': 3,
                'retry_delay': 2,
                'kafka_retries': 5,
                'acks': 'all',
                'timeout': 10,
            },
            'test_cfg': 'works',
        }
    )

    mock_open.return_value.__enter__.return_value.read.return_value = mock_file_content

    config = config_manager.load('dummy_path.json')

    mock_open.assert_called_once_with('dummy_path.json')

    assert isinstance(config['backend_config'], BackendConfig)
    assert isinstance(config['kafka_config'], ProducerConfig)
    assert config['test_cfg'] == 'works'


@patch.object(ConfigurationManager, 'load')
@patch.object(ConfigurationManager, 'dump')
def test_get_config_with_load(mock_dump, mock_load, config_manager, sample_args):
    """Test get_config method with load argument."""
    sample_args.load = 'config.json'
    sample_args.dump = False

    config_manager.get_config(sample_args)

    mock_load.assert_called_once_with('config.json')
    mock_dump.assert_not_called()


@patch.object(ConfigurationManager, 'load')
@patch.object(ConfigurationManager, 'dump')
def test_get_config_with_dump(mock_dump, mock_load, config_manager, sample_args):
    """Test get_config method with dump argument."""
    sample_args.load = None
    sample_args.dump = True

    config = config_manager.get_config(sample_args)

    mock_load.assert_not_called()
    mock_dump.assert_called_once()
    assert isinstance(config['kafka_config'], ProducerConfig)
    assert isinstance(config['backend_config'], BackendConfig)


def test_get_config_regular(config_manager, sample_args):
    """Test get_config method with normal arguments."""
    sample_args.load = None
    sample_args.dump = False

    config = config_manager.get_config(sample_args)

    assert isinstance(config['kafka_config'], ProducerConfig)
    assert isinstance(config['backend_config'], BackendConfig)
    assert config['servers'] == 'localhost:9092'
    assert config['topic'] == 'test-topic'
    assert config['basis'] == 'STO-3G'
    assert config['optimizer'] == 'COBYLA'


def test_dump_file_name_marks_local_backend(config_manager, sample_args, tmp_path, monkeypatch):
    from quantum_pipeline.configs import settings

    monkeypatch.setattr(settings, 'RUN_CONFIGS', tmp_path)
    sample_args.ibm = False
    config_manager.dump(sample_args, {})
    assert '-local-' in config_manager.config_path.name

    sample_args.ibm = True
    config_manager.dump(sample_args, {})
    assert '-api-' in config_manager.config_path.name


def test_max_evaluations_round_trips_through_dump_and_load(
    config_manager, sample_args, tmp_path, monkeypatch
):
    from quantum_pipeline.configs import settings

    monkeypatch.setattr(settings, 'RUN_CONFIGS', tmp_path)
    sample_args.load = None
    sample_args.dump = True
    sample_args.max_evaluations = 1234

    config_manager.get_config(sample_args)
    loaded = config_manager.load(str(config_manager.config_path))

    assert loaded['max_evaluations'] == 1234


def _dump_and_load(config_manager, sample_args, tmp_path, monkeypatch, **flags):
    """Run get_config with --dump for the given flags, then read the written file back."""
    from quantum_pipeline.configs import settings

    monkeypatch.setattr(settings, 'RUN_CONFIGS', tmp_path)
    sample_args.load = None
    sample_args.dump = True
    sample_args.max_steps = None
    sample_args.max_iterations = None
    sample_args.max_evaluations = DEFAULTS['max_evaluations']
    sample_args.convergence = False
    sample_args.threshold = DEFAULTS['convergence_threshold']
    for name, value in flags.items():
        setattr(sample_args, name, value)

    config_manager.get_config(sample_args)
    return config_manager.load(str(config_manager.config_path))


def test_dump_after_max_iterations_replays_the_step_budget(
    config_manager, sample_args, tmp_path, monkeypatch, caplog
):
    """The alias is folded into max_steps before the dump, so --load runs 50 steps, not 300."""
    with caplog.at_level(logging.WARNING):
        loaded = _dump_and_load(
            config_manager, sample_args, tmp_path, monkeypatch, max_iterations=50
        )

    assert 'max_iterations' not in loaded
    assert loaded['max_steps'] == 50
    assert 'max_iterations' not in caplog.text  # no legacy warning on a current dump

    # what a replay sees: only --load given on the command line
    sample_args.dump = False
    sample_args.load = str(config_manager.config_path)
    sample_args.max_iterations = None
    replay = config_manager.get_config(sample_args)
    assert effective_budget(replay) == (50, DEFAULTS['max_evaluations'])


def test_dump_without_step_flag_records_the_defaults(
    config_manager, sample_args, tmp_path, monkeypatch
):
    loaded = _dump_and_load(config_manager, sample_args, tmp_path, monkeypatch)

    assert loaded['max_steps'] == DEFAULTS['max_steps'] == 300
    assert loaded['max_evaluations'] == DEFAULTS['max_evaluations'] == 30000
    assert 'max_iterations' not in loaded


def test_dump_under_convergence_records_what_the_run_uses(
    config_manager, sample_args, tmp_path, monkeypatch
):
    """--convergence ignores --max-steps, so the file holds no step limit and the ceiling."""
    loaded = _dump_and_load(
        config_manager,
        sample_args,
        tmp_path,
        monkeypatch,
        convergence=True,
        threshold=1e-5,
        max_steps=500,
        max_evaluations=None,
    )

    assert loaded['max_steps'] is None
    assert loaded['max_evaluations'] == DEFAULTS['max_evaluations']
    assert loaded['convergence'] is True
    assert loaded['threshold'] == 1e-5
    assert effective_budget(loaded) == (None, DEFAULTS['max_evaluations'])


def test_dump_refuses_the_alias_together_with_max_steps(
    config_manager, sample_args, tmp_path, monkeypatch
):
    with pytest.raises(InvalidSolverConfigError, match='--max-iterations'):
        _dump_and_load(
            config_manager, sample_args, tmp_path, monkeypatch, max_steps=5, max_iterations=7
        )

    assert list(tmp_path.iterdir()) == []


def _write_config(path, **extra):
    """A minimal saved run config; the real file also carries every other argparse key."""
    path.write_text(
        json.dumps(
            {
                'backend_config': {
                    'local': True,
                    'gpu': False,
                    'optimization_level': 1,
                    'min_num_qubits': 5,
                    'simulation_method': 'statevector',
                },
                'kafka_config': {'servers': 'localhost:9092', 'topic': 'test-topic'},
                **extra,
            }
        )
    )
    return str(path)


def test_load_ignores_legacy_max_iterations_with_a_warning(
    config_manager, sample_args, tmp_path, caplog
):
    """Every pre-alias dump carries max_iterations: 100; applying it would run 100 steps."""
    sample_args.load = _write_config(tmp_path / 'old.json', max_iterations=100)
    sample_args.max_steps = None
    sample_args.max_iterations = None
    sample_args.max_evaluations = DEFAULTS['max_evaluations']

    with caplog.at_level(logging.WARNING):
        config = config_manager.get_config(sample_args)

    assert config['max_iterations'] is None
    assert config['max_steps'] is None  # absent: the CLI applies DEFAULTS['max_steps']
    assert _resolve_budget(config)[0] is None
    assert 'Set max_steps in the file' in caplog.text


def test_load_keeps_max_steps_when_the_file_has_both(config_manager, sample_args, tmp_path):
    sample_args.load = _write_config(tmp_path / 'both.json', max_iterations=100, max_steps=42)
    sample_args.max_steps = None
    sample_args.max_iterations = None

    config = config_manager.get_config(sample_args)

    assert config['max_steps'] == 42
    assert config['max_iterations'] is None
    assert _resolve_budget(config)[0] == 42


def test_load_of_a_current_dump_does_not_warn(config_manager, tmp_path, caplog):
    """A new dump has max_iterations: null; that is no legacy value."""
    path = _write_config(tmp_path / 'new.json', max_iterations=None, max_steps=7)
    with caplog.at_level(logging.WARNING):
        loaded = config_manager.load(path)
    assert 'max_iterations' not in loaded
    assert loaded['max_steps'] == 7
    assert 'max_iterations' not in caplog.text


@pytest.mark.parametrize(
    ('content', 'reason'),
    [
        ('[{"symbols": ["H", "H"], "coords": []}]', 'not a configuration written by --dump'),
        ('{"basis": "sto3g", "optimizer": "COBYLA"}', 'not a configuration written by --dump'),
        ('{"backend_config": {}, "kafka_config": 3}', 'not a configuration written by --dump'),
        ('{not json', 'not valid JSON'),
    ],
    ids=['molecule-list', 'no-expected-keys', 'section-not-an-object', 'invalid-json'],
)
def test_load_refuses_a_file_that_is_not_a_dump(config_manager, tmp_path, content, reason):
    """These used to end in TypeError or JSONDecodeError tracebacks."""
    path = tmp_path / 'other.json'
    path.write_text(content)

    with pytest.raises(InvalidSolverConfigError) as excinfo:
        config_manager.load(str(path))

    message = str(excinfo.value)
    assert message.startswith(f'--load {path}: ')
    assert reason in message
