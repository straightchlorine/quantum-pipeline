"""What each flag becomes, which values are refused, and which flags do not go together."""

import logging
from unittest.mock import patch

import pytest

from quantum_pipeline.cli import execute_simulation
from quantum_pipeline.configs import settings
from quantum_pipeline.configs.constants import GRADIENT_OPTIMIZERS
from quantum_pipeline.solvers.optimizer_config import OptimizerConfigFactory


def test_a_bare_command_has_these_defaults(parse):
    """Written out in full, so a changed default has to be changed here too."""
    assert vars(parse()) == {
        'file': 'molecules.json',
        'molecule_index': None,
        # simulation
        'basis': 'sto3g',
        'ansatz_reps': 2,
        'ansatz_type': 'EfficientSU2',
        'ibm': False,
        'min_qubits': None,
        'freeze_core': False,
        'geometry_scale': 1.0,
        # VQE; None for a step limit means "not given", configs.budget applies the default
        'max_steps': None,
        'max_iterations': None,
        'max_evaluations': 30000,
        'convergence': False,
        'threshold': 1e-6,
        'optimizer': 'L-BFGS-B',
        'seed': None,
        'init_strategy': None,
        'init_sigma': None,
        # backend; no shots means an exact run
        'shots': None,
        'exact': False,
        'no_analytic': False,
        'optimization_level': 3,
        'gpu': False,
        'simulation_method': 'statevector',
        'noise': None,
        # output
        'output_dir': 'gen',
        'log_level': 'INFO',
        'report': False,
        'dump': False,
        'load': None,
        # monitoring
        'enable_performance_monitoring': False,
        'performance_interval': 30,
        'performance_pushgateway': None,
        'performance_export_format': 'both',
        # Kafka
        'kafka': False,
        'servers': 'localhost:9092',
        'topic': 'experiment.vqe',
        'retries': 3,
        'retry_delay': 2,
        'internal_retries': 0,
        'acks': 'all',
        'timeout': 10,
        'ssl': False,
        'disable_ssl_check_hostname': True,  # store_false: True means the check is on
        'sasl_ssl': False,
        'ssl_password': None,
        'ssl_dir': './secrets/',
        'ssl_cafile': None,
        'ssl_certfile': None,
        'ssl_keyfile': None,
        'ssl_crlfile': None,
        'ssl_ciphers': None,
        'sasl_mechanism': None,
        'sasl_plain_username': None,
        'sasl_plain_password': None,
        'sasl_kerberos_service_name': 'kafka',
        'sasl_kerberos_domain_name': None,
    }


def test_the_default_optimizer_fits_the_default_exact_run(parse):
    """Exact values and a gradient optimiser are what the analytic path needs."""
    assert parse().optimizer in GRADIENT_OPTIMIZERS


def test_optimizer_choices_match_the_factory():
    assert set(settings.SUPPORTED_OPTIMIZERS) == set(
        OptimizerConfigFactory.get_supported_optimizers()
    )


@pytest.mark.parametrize(
    ('flags', 'name', 'value'),
    [
        (['--molecule-index', '0'], 'molecule_index', 0),
        (['--basis', 'cc-pvdz'], 'basis', 'cc-pvdz'),
        (['--ansatz-reps', '1'], 'ansatz_reps', 1),
        (['--ansatz', 'RealAmplitudes'], 'ansatz_type', 'RealAmplitudes'),
        (['--freeze-core'], 'freeze_core', True),
        (['--freeze-core', '--no-freeze-core'], 'freeze_core', False),
        (['--geometry-scale', '1.25'], 'geometry_scale', 1.25),
        (['--max-steps', '1'], 'max_steps', 1),
        (['--max-iterations', '7'], 'max_iterations', 7),
        (['--max-evaluations', '1'], 'max_evaluations', 1),
        (['--threshold', '1.5e-7'], 'threshold', 1.5e-7),
        (['--seed', '0'], 'seed', 0),
        (['--init-strategy', 'hf'], 'init_strategy', 'hf'),
        (['--init-sigma', '0.25'], 'init_sigma', 0.25),
        (['--shots', '1'], 'shots', 1),
        (['--no-analytic'], 'no_analytic', True),
        (['--optimization-level', '0'], 'optimization_level', 0),
        (['--performance-interval', '1'], 'performance_interval', 1),
        (['--kafka', '--retries', '1'], 'retries', 1),
        (['--kafka', '--retry-delay', '0'], 'retry_delay', 0),
        (['--kafka', '--internal-retries', '0'], 'internal_retries', 0),
        (['--kafka', '--timeout', '1'], 'timeout', 1),
        (['--kafka', '--acks', '0'], 'acks', '0'),
    ],
)
def test_flag_becomes_a_value(parse, flags, name, value):
    parsed = getattr(parse(*flags), name)

    assert parsed == value
    assert type(parsed) is type(value)


@pytest.fixture
def refused(parse, capsys):
    """Run a command that must end as a usage error and return the message."""

    def run(*flags):
        with pytest.raises(SystemExit) as excinfo:
            parse(*flags)
        assert excinfo.value.code == 2
        return capsys.readouterr().err.splitlines()[-1]

    return run


@pytest.mark.parametrize(
    ('flag', 'value'),
    [
        *[
            (flag, value)
            for flag in (
                '--ansatz-reps',
                '--max-steps',
                '--max-iterations',
                '--max-evaluations',
                '--shots',
                '--min-qubits',
                '--performance-interval',
                '--retries',
                '--timeout',
            )
            for value in ('0', '1.5')
        ],
        *[
            (flag, '-1')
            for flag in ('--molecule-index', '--seed', '--retry-delay', '--internal-retries')
        ],
        ('--optimizer', 'cobyla'),
        ('--basis', 'sto-3g'),
        ('--ansatz', 'UCCSD'),
        ('--simulation-method', 'stabilizer'),
        ('--init-strategy', 'zeros'),
        ('--optimization-level', '4'),
        ('--threshold', 'small'),
        ('--geometry-scale', 'big'),
        ('--log-level', 'TRACE'),
        ('--acks', '2'),
        ('--performance-export-format', 'csv'),
        ('--sasl-mechanism', 'OAUTHBEARER'),
    ],
)
def test_bad_value_is_refused_naming_the_flag(refused, flag, value):
    """A value that got through used to crash the run much later, with a traceback."""
    assert f'{flag}: ' in refused(f'{flag}={value}')


def test_the_output_folders_are_created(command_line, tmp_path):
    command_line()

    assert (tmp_path / 'gen' / 'graphs').is_dir()


def test_file_is_required(command_line, monkeypatch, capsys):
    parser = command_line()
    monkeypatch.setattr('sys.argv', ['quantum-pipeline'])

    with pytest.raises(SystemExit):
        parser.parse_args()

    assert 'required: -f/--file' in capsys.readouterr().err


class TestExactAndSampledRuns:
    @pytest.mark.parametrize(
        ('flags', 'shots'),
        [
            # hardware cannot return exact values, so --ibm samples unless told otherwise
            (['--ibm'], 1024),
            (['--ibm', '--shots', '256'], 256),
            (['--ibm', '--exact'], None),
        ],
    )
    def test_shots_of_a_hardware_run(self, parse, flags, shots):
        assert parse(*flags).shots == shots

    @pytest.mark.parametrize('flags', [[], ['--exact'], ['--exact', '--shots', '100']])
    def test_exact_noise_needs_density_matrix(self, refused, parse, flags):
        """Other methods sample the noise, so the run would report zero spread on sampled values."""
        noisy = ['--noise', 'ibm_brisbane', *flags]

        assert 'requires --simulation-method density_matrix' in refused(*noisy)
        assert parse(*noisy, '--simulation-method', 'density_matrix').noise == 'ibm_brisbane'

    def test_sampled_noise_runs_on_any_method(self, parse):
        assert parse('--noise', 'ibm_brisbane', '--shots', '100').shots == 100


@pytest.mark.parametrize(
    ('flags', 'message'),
    [
        (['--min-qubits', '5'], '--min-qubits can only be used if --ibm is selected'),
        (['--simulation-method', 'tensor_network'], 'tensor_network requires --gpu'),
        (['--sasl-mechanism', 'PLAIN'], '--kafka must be enabled when using SASL'),
        (['--ssl'], '--kafka must be enabled when using SSL'),
        *[
            ([flag, value], '--kafka must be set')
            for flag, value in {
                '--servers': 'broker:9092',
                '--topic': 'other',
                '--retries': '4',
                '--retry-delay': '1',
                '--internal-retries': '1',
                '--acks': '1',
                '--timeout': '11',
            }.items()
        ],
    ],
)
def test_flag_that_needs_another_one_is_refused(refused, flags, message):
    assert message in refused(*flags)


@pytest.mark.parametrize(
    'flags',
    [
        ['--ibm', '--min-qubits', '5'],
        ['--gpu', '--simulation-method', 'tensor_network'],
        # equal to the default, so there is nothing that would need Kafka
        ['--retries', '3', '--retry-delay', '2', '--internal-retries', '0', '--timeout', '10'],
    ],
)
def test_these_go_together(parse, flags):
    parse(*flags)


def test_dump_and_load_exclude_each_other(refused, tmp_path):
    path = tmp_path / 'saved.json'
    path.write_text('{}')

    assert '--dump and --load cannot be used together' in refused('--dump', '--load', str(path))


def test_load_needs_an_existing_file(refused):
    assert 'argument --load: missing.json is not a readable file' in refused(
        '--load', 'missing.json'
    )


class TestSSL:
    FILES = ('--ssl-cafile', 'ca.pem', '--ssl-certfile', 'cert.pem', '--ssl-keyfile', 'key.pem')

    @pytest.fixture
    def ssl_dir(self, tmp_path):
        (tmp_path / 'secrets').mkdir()
        return tmp_path / 'secrets'

    def test_folder_or_all_three_files(self, parse, tmp_path):
        assert parse('--kafka', '--ssl', *self.FILES).ssl_cafile == 'ca.pem'

        (tmp_path / 'secrets').mkdir()
        assert parse('--kafka', '--ssl').ssl_cafile is None

    @pytest.mark.parametrize('missing', [0, 2, 4])
    def test_without_a_folder_every_file_is_needed(self, refused, missing):
        flags = [f for i, f in enumerate(self.FILES) if i not in (missing, missing + 1)]

        assert 'are required when --ssl is set' in refused('--kafka', '--ssl', *flags)

    @pytest.mark.parametrize(
        'flag', ['--ssl-cafile', '--ssl-certfile', '--ssl-keyfile', '--ssl-crlfile']
    )
    def test_folder_and_files_exclude_each_other(self, refused, ssl_dir, flag):
        message = refused('--kafka', '--ssl', '--ssl-dir', str(ssl_dir), flag, 'x.pem')

        assert 'Cannot specify both --ssl-dir and individual' in message

    @pytest.mark.parametrize('flag', ['--ssl-cafile', '--ssl-certfile', '--ssl-keyfile'])
    def test_files_without_ssl_are_refused(self, refused, flag):
        assert '--ssl is required' in refused('--kafka', flag, 'x.pem')


class TestSASL:
    BASE = ('--kafka', '--sasl-ssl')
    LOGIN = ('--sasl-plain-username', 'user', '--sasl-plain-password', 'pass')

    @pytest.mark.parametrize('mechanism', ['PLAIN', 'SCRAM-SHA-256', 'SCRAM-SHA-512'])
    def test_password_mechanisms_need_name_and_password(self, parse, refused, mechanism):
        flags = (*self.BASE, '--sasl-mechanism', mechanism)

        assert parse(*flags, *self.LOGIN).sasl_mechanism == mechanism
        for incomplete in ((), self.LOGIN[:2], self.LOGIN[2:]):
            assert f'are required for {mechanism}' in refused(*flags, *incomplete)
        assert f'Cannot use GSSAPI options with {mechanism}' in refused(
            *flags, *self.LOGIN, '--sasl-kerberos-domain-name', 'example.com'
        )

    def test_kerberos_takes_no_password(self, parse, refused):
        flags = (*self.BASE, '--sasl-mechanism', 'GSSAPI')

        assert parse(*flags, '--sasl-kerberos-domain-name', 'example.com').sasl_ssl is True
        for login in (self.LOGIN[:2], self.LOGIN[2:]):
            assert 'Cannot use PLAIN/SCRAM options with GSSAPI' in refused(*flags, *login)

    @pytest.mark.parametrize(
        'option',
        [
            ('--sasl-plain-username', 'user'),
            ('--sasl-plain-password', 'pass'),
            ('--sasl-kerberos-service-name', 'other'),
            ('--sasl-kerberos-domain-name', 'example.com'),
        ],
    )
    def test_options_need_a_mechanism(self, refused, option):
        assert '--sasl-mechanism is required' in refused(*self.BASE, *option)


def test_help_can_be_printed_and_names_every_choice(command_line):
    """argparse formats the texts with %, so a stray percent sign breaks --help only."""
    text = command_line().parser.format_help()

    for name in (*settings.SUPPORTED_OPTIMIZERS, *settings.SIMULATION_METHODS):
        assert name in text


class TestLogLevel:
    def test_flag_reaches_loggers_made_at_import_time(self, command_line):
        """The CLI and parser loggers exist before --log-level is parsed."""
        parser = command_line('--log-level', 'ERROR')
        parser.parse_args()

        assert settings.LOG_LEVEL == logging.ERROR
        assert logging.getLogger('QuantumPipeline').level == logging.ERROR
        assert parser.logger.level == logging.ERROR

    @pytest.mark.parametrize(('level', 'shown'), [('WARNING', True), ('ERROR', False)])
    def test_deprecation_warning_follows_the_level(self, config, caplog, level, shown):
        settings_dict = config('--log-level', level, '--max-iterations', '5')
        caplog.clear()

        with patch('quantum_pipeline.cli.VQERunner'), caplog.at_level(logging.DEBUG):
            execute_simulation(**settings_dict)

        assert ('--max-iterations is deprecated' in caplog.text) is shown
