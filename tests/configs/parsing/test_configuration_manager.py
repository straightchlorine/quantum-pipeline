"""From flags to config objects, and from there to a file and back."""

import json
import logging
from unittest.mock import patch

import pytest

from quantum_pipeline.cli import execute_simulation
from quantum_pipeline.configs.budget import effective_budget
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.monitoring import get_performance_monitor, performance_monitor
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError

SECRET = 'hunter2'

# every option that changes a run, none at its default
ALL_FLAGS = (
    *('--molecule-index', '1', '--basis', 'cc-pvdz', '--ansatz-reps', '7'),
    *('--ansatz', 'RealAmplitudes', '--freeze-core', '--geometry-scale', '1.25'),
    *('--max-steps', '9', '--max-evaluations', '99', '--threshold', '1e-4'),
    *('--optimizer', 'COBYLA', '--seed', '5', '--init-strategy', 'hf', '--shots', '64'),
    *('--no-analytic', '--optimization-level', '1', '--gpu', '--noise', 'ibm_brisbane'),
    *('--simulation-method', 'density_matrix', '--report'),
    *('--kafka', '--servers', 'broker:9093', '--topic', 'other', '--retries', '4'),
    *('--retry-delay', '1', '--internal-retries', '2', '--acks', '1', '--timeout', '11'),
    *('--ssl', '--ssl-cafile', 'certs/ca.pem', '--ssl-certfile', 'certs/client.pem'),
    *('--ssl-keyfile', 'certs/client.key', '--ssl-crlfile', 'certs/revoked.pem'),
    *('--ssl-password', SECRET, '--ssl-ciphers', 'HIGH', '--disable-ssl-check-hostname'),
    *('--sasl-ssl', '--sasl-mechanism', 'SCRAM-SHA-256', '--sasl-plain-username', 'user'),
    *('--sasl-plain-password', SECRET),
)


@pytest.fixture(autouse=True)
def no_monitor(monkeypatch):
    """The monitor is a global: start without one and put the old one back."""
    monkeypatch.setattr(performance_monitor, '_global_monitor', None)


@pytest.fixture
def saved(config, tmp_path):
    """Run a command with --dump and return the path of the file it wrote."""

    def run(*flags):
        config('--dump', *flags)
        (path,) = (tmp_path / 'run_configs').iterdir()
        return path

    return run


class TestConfigObjects:
    def test_backend(self, config):
        assert config(*ALL_FLAGS)['backend_config'] == BackendConfig(
            local=True,
            gpu=True,
            optimization_level=1,
            min_num_qubits=None,
            filters=None,
            simulation_method='density_matrix',
            gpu_opts=DEFAULTS['backend']['gpu_opts'],
            noise='ibm_brisbane',
        )

    def test_hardware_backend(self, config):
        backend = config('--ibm', '--min-qubits', '5')['backend_config']

        assert (backend.local, backend.min_num_qubits) == (False, 5)

    def test_producer(self, config):
        assert config(*ALL_FLAGS)['kafka_config'].to_dict() == {
            'servers': 'broker:9093',
            'topic': 'other',
            'retries': 4,
            'retry_delay': 1,
            'kafka_retries': 2,
            'acks': '1',
            'timeout': 11,
            'max_request_size': DEFAULTS['kafka']['max_request_size'],
            'buffer_memory': DEFAULTS['kafka']['buffer_memory'],
            'security': {
                'ssl': True,
                'sasl_ssl': True,
                'ssl_check_hostname': False,
                'cert_config': {
                    # the files are paths of their own, not names inside --ssl-dir
                    'ssl_dir': '',
                    'ssl_cafile': 'certs/ca.pem',
                    'ssl_certfile': 'certs/client.pem',
                    'ssl_keyfile': 'certs/client.key',
                    'ssl_crlfile': 'certs/revoked.pem',
                    'ssl_password': SECRET,
                    'ssl_ciphers': 'HIGH',
                },
                'sasl_opts': {
                    'sasl_mechanism': 'SCRAM-SHA-256',
                    'sasl_plain_username': 'user',
                    'sasl_plain_password': SECRET,
                    'sasl_kerberos_service_name': 'kafka',
                    'sasl_kerberos_domain_name': None,
                },
            },
        }

    def test_folder_with_the_default_file_names(self, config, tmp_path):
        (tmp_path / 'my').mkdir()

        certs = config('--kafka', '--ssl', '--ssl-dir', 'my')['kafka_config'].security.cert_config

        assert (certs.ssl_dir, certs.ssl_cafile) == ('my', 'ca.crt')
        assert (certs.ssl_certfile, certs.ssl_keyfile) == ('client.crt', 'client.key')

    def test_api_and_cli_have_the_same_default_backend(self, config):
        assert config()['backend_config'] == BackendConfig.default_backend_config()


class TestSaveAndLoad:
    def test_replay_builds_the_same_runner(self, config, saved):
        def runner_arguments(*flags):
            with patch('quantum_pipeline.cli.VQERunner') as runner:
                execute_simulation(**config(*flags))
            return runner.call_args.kwargs

        first = runner_arguments(*ALL_FLAGS)

        assert runner_arguments('--load', str(saved(*ALL_FLAGS))) == first
        assert runner_arguments() != first

    def test_file_wins_over_flags(self, config, saved):
        path = saved('--basis', 'cc-pvdz')

        assert config('--load', str(path), '--basis', '6-31g')['basis'] == 'cc-pvdz'

    def test_name_says_what_was_run(self, saved):
        assert saved('--optimizer', 'SLSQP').name.startswith('molecules-sto3g-SLSQP-local-')

    def test_name_marks_a_hardware_run(self, saved):
        assert '-api-' in saved('--ibm').name

    def test_passwords_stay_out_of_the_log(self, config, saved, caplog):
        with caplog.at_level(logging.DEBUG):
            path = saved('--log-level', 'DEBUG', *ALL_FLAGS)
            config('--log-level', 'DEBUG', '--load', str(path))

        assert 'Loaded configurations' in caplog.text
        assert SECRET not in caplog.text
        assert "'basis': 'cc-pvdz'" in caplog.text  # the rest stays readable

    def test_backend_and_kafka_settings_are_saved_in_one_place(self, saved):
        """Written twice, a value changed by hand in one place would be ignored without notice."""
        content = json.loads(saved(*ALL_FLAGS).read_text())

        nested = content['backend_config'].keys() | content['kafka_config'].keys()
        assert nested & content.keys() == set()

    def test_failed_save_is_an_error(self, config, monkeypatch):
        monkeypatch.setattr(json, 'dump', lambda *_a, **_k: (_ for _ in ()).throw(OSError('full')))

        with pytest.raises(OSError, match='full'):
            config('--dump')


class TestSavedBudget:
    """The file records the budgets the run uses, so that loading it repeats the run."""

    @pytest.mark.parametrize(
        ('flags', 'steps'),
        [
            ((), DEFAULTS['max_steps']),
            (('--max-steps', '9'), 9),
            # the deprecated alias is folded in, or the replay would run the default 300 steps
            (('--max-iterations', '50'), 50),
            # --convergence ignores a step limit
            (('--convergence', '--max-steps', '500'), None),
        ],
    )
    def test_step_limit(self, config, saved, caplog, flags, steps):
        path = saved(*flags)
        content = json.loads(path.read_text())

        assert content['max_steps'] == steps
        assert content['max_evaluations'] == DEFAULTS['max_evaluations']
        assert 'max_iterations' not in content

        replay = config('--load', str(path))
        assert effective_budget(replay) == (steps, DEFAULTS['max_evaluations'])
        assert 'max_iterations' not in caplog.text  # no legacy warning about a current file

    def test_alias_next_to_max_steps_is_refused_and_nothing_is_written(self, config, tmp_path):
        with pytest.raises(InvalidSolverConfigError, match='--max-iterations'):
            config('--dump', '--max-steps', '5', '--max-iterations', '7')

        assert list((tmp_path / 'run_configs').iterdir()) == []

    @pytest.mark.parametrize('max_steps', [None, 42])
    def test_old_files_carry_a_limit_that_is_ignored(self, config, saved, caplog, max_steps):
        """Every file from before the alias has max_iterations: 100; applying it would run 100
        steps instead of the default."""
        path = saved()
        content = {**json.loads(path.read_text()), 'max_iterations': 100, 'max_steps': max_steps}
        path.write_text(json.dumps(content))

        loaded = config('--load', str(path))

        assert (loaded['max_iterations'], loaded['max_steps']) == (None, max_steps)
        assert 'Ignoring max_iterations=100' in caplog.text


@pytest.mark.parametrize(
    ('content', 'reason'),
    [
        ('[{"symbols": ["H", "H"], "coords": []}]', 'expected a JSON object'),
        ('{"basis": "sto3g", "optimizer": "COBYLA"}', 'expected a JSON object'),
        ('{"backend_config": {}, "kafka_config": 3}', 'expected a JSON object'),
        ('{not json', 'not valid JSON'),
    ],
    ids=['molecule-list', 'no-sections', 'section-not-an-object', 'invalid-json'],
)
def test_other_files_are_refused(config, tmp_path, content, reason):
    """These used to end in TypeError or JSONDecodeError tracebacks."""
    path = tmp_path / 'other.json'
    path.write_text(content)

    with pytest.raises(InvalidSolverConfigError, match=reason) as excinfo:
        config('--load', str(path))

    assert str(excinfo.value).startswith(f'--load {path}: not a configuration written by --dump')


class TestMonitoring:
    FLAGS = (
        *('--enable-performance-monitoring', '--performance-interval', '7'),
        *('--performance-pushgateway', 'http://monit:9091'),
    )

    def test_off_unless_asked_for(self, config):
        config('--performance-interval', '7')

        assert get_performance_monitor().is_enabled() is False

    @pytest.mark.parametrize(
        ('chosen', 'formats'),
        [('both', ['json', 'prometheus']), ('json', ['json']), ('prometheus', ['prometheus'])],
    )
    def test_flags_reach_the_monitor(self, config, chosen, formats):
        config(*self.FLAGS, '--performance-export-format', chosen)

        monitor = get_performance_monitor()
        assert monitor.is_enabled() is True
        assert (monitor.collection_interval, monitor.pushgateway_url) == (7, 'http://monit:9091')
        assert monitor.export_format == formats

    def test_loaded_file_switches_it_on(self, config, saved, monkeypatch):
        path = saved(*self.FLAGS)
        monkeypatch.setattr(performance_monitor, '_global_monitor', None)

        config('--load', str(path))

        assert get_performance_monitor().is_enabled() is True
        assert get_performance_monitor().collection_interval == 7
