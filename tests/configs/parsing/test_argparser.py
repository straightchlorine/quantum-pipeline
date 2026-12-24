import logging
import os
from unittest.mock import mock_open, patch

import pytest

from quantum_pipeline.cli import execute_simulation
from quantum_pipeline.configs import settings
from quantum_pipeline.configs.constants import GRADIENT_OPTIMIZERS
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.parsing.argparser import QuantumPipelineArgParser
from quantum_pipeline.configs.parsing.configuration_manager import ConfigurationManager


@pytest.fixture
def argparser():
    return QuantumPipelineArgParser()


def test_required_arguments(argparser):
    """Test that the required argument --file is enforced."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args([])
        argparser._validate_args(args)


def test_ssl_basic_configuration_with_mock_dir(argparser, monkeypatch):
    """
    Test SSL configuration by mocking directory existence.

    Uses monkeypatch to mock os.path.isdir to always return True.
    """
    monkeypatch.setattr(os.path, 'isdir', lambda path: True)

    args = argparser.parser.parse_args(
        ['--file', 'molecule.json', '--kafka', '--ssl', '--simulation-method', 'statevector']
    )
    argparser._validate_args(args)

    assert args.ssl is True
    assert args.ssl_dir == './secrets/'


def test_ssl_individual_files_without_ssl_dir(argparser, monkeypatch):
    """Test --ssl falls back to the individual files when the default dir is missing."""
    monkeypatch.setattr(os.path, 'isdir', lambda path: False)
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--kafka',
            '--ssl',
            '--ssl-cafile',
            'ca.pem',
            '--ssl-certfile',
            'cert.pem',
            '--ssl-keyfile',
            'key.pem',
        ]
    )
    argparser._validate_args(args)
    assert args.ssl_cafile == 'ca.pem'


def test_ssl_missing_dir_and_files_is_clean_error(argparser, monkeypatch):
    """Test --ssl with neither a dir nor files exits via parser.error."""
    monkeypatch.setattr(os.path, 'isdir', lambda path: False)
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--kafka', '--ssl'])
    with pytest.raises(SystemExit):
        argparser._validate_args(args)


def test_unsupported_optimizer_rejected(argparser):
    """Test optimizers without an OptimizerConfigFactory entry are not accepted."""
    with pytest.raises(SystemExit):
        argparser.parser.parse_args(['--file', 'molecule.json', '--optimizer', 'COBYQA'])


def test_optimizer_choices_match_factory(argparser):
    """Test every --optimizer choice has an OptimizerConfigFactory entry."""
    from quantum_pipeline.configs import settings
    from quantum_pipeline.solvers.optimizer_config import OptimizerConfigFactory

    assert set(settings.SUPPORTED_OPTIMIZERS) == set(
        OptimizerConfigFactory.get_supported_optimizers()
    )


def test_unsupported_simulation_method_rejected(argparser):
    """Test Aer methods that cannot run a parameterized circuit are not accepted."""
    with pytest.raises(SystemExit):
        argparser.parser.parse_args(
            ['--file', 'molecule.json', '--simulation-method', 'stabilizer']
        )


def test_ssl_with_password(argparser):
    """Test SSL configuration with password."""
    args = argparser.parser.parse_args(
        ['--file', 'molecule.json', '--ssl', '--ssl-password', 'secret']
    )
    assert args.ssl_password == 'secret'


def test_ssl_dir_conflict(argparser):
    """Test conflict between ssl_dir and individual SSL files."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--ssl', '--ssl-dir', './certs/', '--ssl-cafile', 'ca.pem']
        )
        argparser._validate_args(args)


def test_ssl_missing_cafile(argparser):
    """Test missing CA file when not using ssl_dir."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args(
            [
                '--file',
                'molecule.json',
                '--ssl',
                '--ssl-dir',
                '',
                '--ssl-certfile',
                'cert.pem',
            ]
        )
        argparser._validate_args(args)


def test_sasl_plain_valid(argparser):
    """Test valid SASL PLAIN configuration."""
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--kafka',
            '--sasl-mechanism',
            'PLAIN',
            '--sasl-plain-username',
            'user',
            '--sasl-plain-password',
            'pass',
            '--simulation-method',
            'statevector',
        ]
    )
    argparser._validate_args(args)
    assert args.sasl_mechanism == 'PLAIN'
    assert args.sasl_plain_username == 'user'
    assert args.sasl_plain_password == 'pass'


def test_sasl_missing_credentials(argparser):
    """Test missing SASL PLAIN credentials."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--kafka', '--sasl-ssl', '--sasl-mechanism', 'PLAIN']
        )
        argparser._validate_args(args)


def test_sasl_conflicting_options(argparser):
    """Test conflicting SASL mechanism options."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args(
            [
                '--file',
                'molecule.json',
                '--kafka',
                '--sasl-ssl--sasl-mechanism',
                'PLAIN',
                '--sasl-kerberos-domain-name',
                'domain',
            ]
        )
        argparser._validate_args(args)


def test_ssl_without_flag(argparser):
    """Test SSL options without --ssl flag."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--kafka', '--ssl-cafile', 'ca.pem']
        )
        argparser._validate_args(args)


def test_minimum_arguments(argparser):
    """Test that the minimum required arguments can be parsed."""
    args = argparser.parser.parse_args(['--file', 'molecule.json'])
    assert args.file == 'molecule.json'


def test_basis_argument(argparser):
    """Test the basis set argument."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--basis', 'sto3g'])
    assert args.basis == 'sto3g'


def test_gpu_argument(argparser):
    """Test the gpu enable argument."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--gpu'])
    assert args.gpu


def test_ssl_argument(argparser):
    """Test SSL argument with password."""
    args = argparser.parser.parse_args(
        ['--file', 'molecule.json', '--ssl', '--ssl-password', 'password']
    )
    assert args.ssl
    assert args.ssl_password == 'password'


def test_noise_argument(argparser):
    """Test the noise enable argument."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--noise', 'ibm_brisbane'])
    assert args.noise == 'ibm_brisbane'


def test_noise_disable_argument(argparser):
    """Test that noise is None by default."""
    args = argparser.parser.parse_args(['--file', 'molecule.json'])
    assert args.noise is None


def test_exact_with_noise_requires_density_matrix(argparser):
    """--exact + --noise on a sampling method reports zero variance on sampled values."""
    args = argparser.parser.parse_args(
        ['--file', 'molecule.json', '--exact', '--noise', 'ibm_brisbane']
    )
    with pytest.raises(SystemExit):
        argparser._validate_args(args)


def test_exact_with_noise_allowed_on_density_matrix(argparser):
    """density_matrix evaluates the noisy expectation value exactly, so the combination is fine."""
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--exact',
            '--noise',
            'ibm_brisbane',
            '--simulation-method',
            'density_matrix',
        ]
    )
    argparser._validate_args(args)

    assert args.exact is True


def test_exact_without_noise_keeps_default_method(argparser):
    """--exact alone stays valid on the default simulation method."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--exact'])
    argparser._validate_args(args)

    assert args.exact is True


def test_bare_defaults_are_a_valid_pair(argparser):
    """A bare run is exact with the default gradient optimizer, so it reaches the analytic path."""
    args = argparser.parser.parse_args(['--file', 'molecule.json'])
    argparser._validate_args(args)

    assert args.shots is None
    assert args.exact is False
    assert args.optimizer == 'L-BFGS-B'
    assert args.optimizer in GRADIENT_OPTIMIZERS


def test_shots_opts_into_sampling(argparser):
    """--shots N gives an int that the CLI passes on as the sampled shot count."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--shots', '512'])
    argparser._validate_args(args)

    assert args.shots == 512
    assert isinstance(args.shots, int)


def test_ibm_without_shots_samples_by_default(argparser):
    """Hardware cannot be exact, so --ibm without --shots falls back to the IBM default."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--ibm'])
    argparser._validate_args(args)

    assert args.shots == DEFAULTS['ibm_shots']


def test_ibm_keeps_explicit_shots(argparser):
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--ibm', '--shots', '256'])
    argparser._validate_args(args)

    assert args.shots == 256


def test_noise_without_shots_requires_density_matrix(argparser):
    """No --shots means an exact run, which a sampled noise model cannot honour."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--noise', 'ibm_brisbane'])
    with pytest.raises(SystemExit):
        argparser._validate_args(args)


def test_noise_with_shots_is_allowed(argparser):
    args = argparser.parser.parse_args(
        ['--file', 'molecule.json', '--noise', 'ibm_brisbane', '--shots', '1024']
    )
    argparser._validate_args(args)

    assert args.shots == 1024


def test_ansatz_reps_argument(argparser):
    """Test the ansatz reps argument."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--ansatz-reps', '3'])
    assert args.ansatz_reps == 3


@pytest.mark.parametrize('reps', ['0', '-1'])
def test_ansatz_reps_rejects_non_positive(argparser, reps):
    """--ansatz-reps 0 built a rotation-only ansatz and -1 crashed mid-run with a traceback."""
    with pytest.raises(SystemExit) as excinfo:
        argparser.parser.parse_args(['--file', 'molecule.json', '--ansatz-reps', reps])
    assert excinfo.value.code == 2


def test_ibm_backend_flag(argparser):
    assert not argparser.parser.parse_args(['--file', 'molecule.json']).ibm
    assert argparser.parser.parse_args(['--file', 'molecule.json', '--ibm']).ibm


def test_kafka_arguments(argparser):
    """Test Kafka-related arguments."""
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--kafka',
            '--servers',
            'localhost',
            '--topic',
            'quantum',
            '--retries',
            '5',
            '--internal-retries',
            '3',
            '--acks',
            'all',
            '--timeout',
            '10',
        ]
    )
    assert args.kafka is True
    assert args.servers == 'localhost'
    assert args.topic == 'quantum'
    assert args.retries == 5
    assert args.internal_retries == 3
    assert args.acks == 'all'
    assert args.timeout == 10


def test_vqe_parameters(argparser):
    """Test VQE-specific arguments."""
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--max-steps',
            '100',
            '--threshold',
            '0.01',
            '--optimizer',
            'COBYLA',
        ]
    )
    assert args.max_steps == 100
    assert args.threshold == 0.01
    assert args.optimizer == 'COBYLA'


def test_max_steps_default(argparser):
    """Absent means None: configs.budget applies DEFAULTS['max_steps'], not the parser."""
    args = argparser.parser.parse_args(['--file', 'molecule.json'])
    assert args.max_steps is None


def test_max_iterations_alias_parses_without_default(argparser):
    """The deprecated alias keeps its dest, has no default and does not set --max-steps."""
    absent = argparser.parser.parse_args(['--file', 'molecule.json'])
    assert absent.max_iterations is None

    given = argparser.parser.parse_args(['--file', 'molecule.json', '--max-iterations', '7'])
    assert given.max_iterations == 7
    assert given.max_steps is None


@pytest.mark.parametrize('value', ['3', '42', '999999'])
def test_max_steps_explicit(argparser, value):
    """--max-steps parses to the int it was given."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--max-steps', value])
    assert args.max_steps == int(value)


class TestArgparserEdgeCases:
    """Test edge cases and input validation for argparser."""

    @pytest.mark.parametrize('value', ['0', '-5', 'invalid', '3.14'])
    def test_max_steps_rejects_non_positive_and_non_integer(self, argparser, value):
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(['--file', 'molecule.json', '--max-steps', value])

    def test_max_evaluations_default(self, argparser):
        """--max-evaluations defaults to the value in DEFAULTS.

        It is the ceiling that bounds an --convergence run, which otherwise has no
        evaluation budget at all (max_steps is mutually exclusive with the
        convergence threshold).
        """
        args = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert args.max_evaluations == DEFAULTS['max_evaluations']

    def test_max_evaluations_explicit(self, argparser):
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--max-evaluations', '1234']
        )
        assert args.max_evaluations == 1234
        assert isinstance(args.max_evaluations, int)

    def test_max_evaluations_combines_with_convergence(self, argparser):
        """The point of the flag: it is settable alongside --convergence.

        --max-steps is ignored when --convergence is given (cli.py nulls it), so
        without this flag an --convergence run has no evaluation ceiling.
        """
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--convergence', '--max-evaluations', '5000']
        )
        assert args.convergence is True
        assert args.max_evaluations == 5000

    def test_max_evaluations_rejects_non_positive(self, argparser):
        for bad in ('0', '-1'):
            with pytest.raises(SystemExit):
                argparser.parser.parse_args(['--file', 'molecule.json', '--max-evaluations', bad])

    def test_max_evaluations_rejects_non_integer(self, argparser):
        for bad in ('invalid', '3.14'):
            with pytest.raises(SystemExit):
                argparser.parser.parse_args(['--file', 'molecule.json', '--max-evaluations', bad])

    def test_threshold_zero(self, argparser):
        """Test convergence threshold with zero value."""
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--threshold', '0'])
        assert args.threshold == 0.0

    def test_threshold_negative(self, argparser):
        """Test convergence threshold with negative value."""
        # Note: argparse treats negative numbers as options, so we need to use = syntax
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--threshold=-1e-6'])
        assert args.threshold == -1e-6

    def test_threshold_very_small(self, argparser):
        """Test convergence threshold with very small value."""
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--threshold', '1e-20'])
        assert args.threshold == 1e-20

    def test_threshold_scientific_notation(self, argparser):
        """Test convergence threshold with scientific notation."""
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--threshold', '1.5e-7'])
        assert args.threshold == 1.5e-7

    def test_threshold_invalid_string(self, argparser):
        """Test convergence threshold with invalid string."""
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(['--file', 'molecule.json', '--threshold', 'invalid'])

    def test_convergence_flag_behavior(self, argparser):
        """Test convergence flag behavior with and without threshold."""
        # With convergence flag
        args_with_flag = argparser.parser.parse_args(['--file', 'molecule.json', '--convergence'])
        assert args_with_flag.convergence is True

        # Without convergence flag
        args_without_flag = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert args_without_flag.convergence is False

    def test_multiple_flags_combination(self, argparser):
        """Test various combinations of max_steps and convergence flags."""
        # Both specified
        args = argparser.parser.parse_args(
            [
                '--file',
                'molecule.json',
                '--max-steps',
                '10',
                '--convergence',
                '--threshold',
                '1e-6',
            ]
        )
        assert args.max_steps == 10
        assert args.convergence is True
        assert args.threshold == 1e-6

        # Only max_steps
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--max-steps', '5'])
        assert args.max_steps == 5
        assert args.convergence is False

        # Only convergence
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--convergence', '--threshold', '1e-8']
        )
        assert args.convergence is True
        assert args.threshold == 1e-8

    def test_optimizer_valid_choices(self, argparser):
        """Test optimizer with all valid choices."""
        valid_optimizers = ['COBYLA', 'L-BFGS-B', 'SLSQP']  # Use actual supported optimizers

        for optimizer in valid_optimizers:
            args = argparser.parser.parse_args(
                ['--file', 'molecule.json', '--optimizer', optimizer]
            )
            assert args.optimizer == optimizer

    def test_optimizer_invalid_choice(self, argparser):
        """Test optimizer with invalid choice."""
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(
                ['--file', 'molecule.json', '--optimizer', 'INVALID_OPTIMIZER']
            )

    def test_optimizer_case_sensitivity(self, argparser):
        """Test optimizer case sensitivity."""
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(
                [
                    '--file',
                    'molecule.json',
                    '--optimizer',
                    'cobyla',  # lowercase should fail
                ]
            )

    def test_missing_required_file(self, argparser):
        """Test behavior when required file argument is missing."""
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(['--max-steps', '10'])

    def test_empty_file_string(self, argparser):
        """Test behavior with empty file string."""
        args = argparser.parser.parse_args(['--file', ''])
        assert args.file == ''

    def test_file_with_spaces(self, argparser):
        """Test file path with spaces."""
        args = argparser.parser.parse_args(['--file', 'path with spaces/molecule.json'])
        assert args.file == 'path with spaces/molecule.json'

    def test_special_characters_in_file(self, argparser):
        """Test file path with special characters."""
        special_path = 'mol@cule#data$.json'
        args = argparser.parser.parse_args(['--file', special_path])
        assert args.file == special_path

    def test_max_steps_boundary_values(self, argparser):
        """Test max_steps with boundary values."""
        # Test with 1 (minimum meaningful value)
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--max-steps', '1'])
        assert args.max_steps == 1

        # Test with maximum int value
        import sys

        max_int = str(sys.maxsize)
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--max-steps', max_int])
        assert args.max_steps == sys.maxsize

    def test_threshold_boundary_values(self, argparser):
        """Test convergence threshold with boundary values."""

        # Test with very small positive value
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--threshold', '1e-308'])
        assert args.threshold == 1e-308

        # Test with 1.0 (upper boundary for typical convergence)
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--threshold', '1.0'])
        assert args.threshold == 1.0

    def test_default_values_preservation(self, argparser):
        """Test that default values are properly preserved."""
        args = argparser.parser.parse_args(['--file', 'molecule.json'])

        # Check defaults from DEFAULTS dict
        assert args.max_iterations is None  # deprecated alias, no default
        assert args.max_evaluations == DEFAULTS['max_evaluations']
        assert args.optimizer == 'L-BFGS-B'  # DEFAULTS['optimizer']
        assert args.convergence is False  # DEFAULTS['convergence_threshold_enable']
        assert args.threshold == 1e-6  # DEFAULTS['convergence_threshold']


def test_output_and_logging(argparser):
    """Test output and logging arguments."""
    args = argparser.parser.parse_args(
        ['--file', 'molecule.json', '--output-dir', '/tmp/output', '--log-level', 'DEBUG']
    )
    assert args.output_dir == '/tmp/output'
    assert args.log_level == 'DEBUG'


def test_invalid_optimizer(argparser):
    """Test passing an invalid optimizer."""
    with pytest.raises(SystemExit):
        argparser.parser.parse_args(['--file', 'molecule.json', '--optimizer', 'INVALID'])


@pytest.mark.parametrize(
    'args,expected',
    [
        (['--file', 'molecule.json', '--shots', '1024'], 1024),
        (['--file', 'molecule.json', '--shots', '-1'], SystemExit),  # Invalid case
    ],
)
def test_shots_argument(argparser, args, expected):
    """Test the --shots argument with valid and invalid inputs."""
    if expected is SystemExit:
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(args)
    else:
        parsed_args = argparser.parser.parse_args(args)
        assert parsed_args.shots == expected


def test_geometry_scale_default(argparser):
    args = argparser.parser.parse_args(['--file', 'molecule.json'])
    assert args.geometry_scale == 1.0
    assert type(args.geometry_scale) is float


def test_geometry_scale_explicit(argparser):
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--geometry-scale', '1.25'])
    assert args.geometry_scale == 1.25


def test_geometry_scale_rejects_non_numbers(argparser):
    # the range is checked by the runner
    with pytest.raises(SystemExit):
        argparser.parser.parse_args(['--file', 'molecule.json', '--geometry-scale', 'abs'])


@patch('builtins.open', new_callable=mock_open)
def test_dump_configuration(mock_file, argparser):
    """Test that configuration is correctly dumped to a JSON file."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--dump'])
    cfg_manager = ConfigurationManager()
    cfg_manager.get_config(args)
    path = cfg_manager.config_path
    mock_file.assert_called_once_with(path, 'w')


def test_load_configuration(argparser):
    """A dumped configuration must override the argparse defaults when reloaded."""
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--dump',
            '--basis',
            'cc-pvdz',
            '--optimizer',
            'COBYLA',
            '--ansatz-reps',
            '7',
        ]
    )
    cfg_manager = ConfigurationManager()
    dump_config = cfg_manager.get_config(args)
    assert (dump_config['basis'], dump_config['optimizer'], dump_config['ansatz_reps']) == (
        'cc-pvdz',
        'COBYLA',
        7,
    )

    # second run passes only defaults, so anything non-default can only come from the file
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--load',
            cfg_manager.config_path.as_posix(),
        ]
    )
    load_config = cfg_manager.get_config(args)

    assert load_config['basis'] == 'cc-pvdz'
    assert load_config['optimizer'] == 'COBYLA'
    assert load_config['ansatz_reps'] == 7

    # the file holds the step limit the run uses; the raw dump-time args leave it absent (None)
    assert load_config['max_steps'] == DEFAULTS['max_steps']
    dump_config['max_steps'] = load_config['max_steps']
    dump_config['dump'], load_config['dump'] = None, None
    dump_config['load'], load_config['load'] = None, None

    assert dump_config == load_config


def test_invalid_basis_set(argparser):
    """Test passing an invalid basis set."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--basis', 'INVALID_BASIS'])
        argparser._validate_args(args)


def test_simulation_method(argparser):
    """Test simulation method selection."""
    args = argparser.parser.parse_args(
        ['--file', 'molecule.json', '--simulation-method', 'statevector']
    )
    assert args.simulation_method == 'statevector'


@pytest.mark.parametrize('invalid_method', ['', 'unknown_method'])
def test_invalid_simulation_method(argparser, invalid_method):
    """Test invalid simulation method."""
    with pytest.raises(SystemExit):
        argparser.parser.parse_args(
            ['--file', 'molecule.json', '--simulation-method', invalid_method]
        )


def test_sasl_ssl_without_mechanism(argparser):
    """Test SASL SSL without specifying mechanism."""
    with pytest.raises(SystemExit):
        args = argparser.parser.parse_args(
            [
                '--file',
                'molecule.json',
                '--kafka',
                '--sasl-ssl',
                '--sasl-plain-username',
                'user',
                '--sasl-plain-password',
                'pass',
            ]
        )
        argparser._validate_args(args)


def test_kerberos_options(argparser):
    """Test Kerberos-specific SASL options."""
    args = argparser.parser.parse_args(
        [
            '--file',
            'molecule.json',
            '--kafka',
            '--sasl-ssl',
            '--sasl-mechanism',
            'GSSAPI',
            '--sasl-kerberos-service-name',
            'custom_service',
            '--sasl-kerberos-domain-name',
            'example.com',
        ]
    )
    assert args.sasl_kerberos_service_name == 'custom_service'
    assert args.sasl_kerberos_domain_name == 'example.com'


@pytest.mark.parametrize('log_level', ['DEBUG', 'INFO', 'WARNING', 'ERROR'])
def test_valid_log_levels(argparser, log_level):
    """Test all valid log levels."""
    args = argparser.parser.parse_args(['--file', 'molecule.json', '--log-level', log_level])
    assert args.log_level == log_level


def test_conflicting_config_options(argparser):
    """Test conflicting configuration options."""
    with pytest.raises(SystemExit):
        argparser.parser.parse_args(['--dump', '--load', 'config.json', '--file', 'molecule.json'])


class TestPerformanceMonitoringArguments:
    """Test performance monitoring related arguments."""

    def test_enable_performance_monitoring_flag(self, argparser):
        """Test --enable-performance-monitoring flag."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--enable-performance-monitoring']
        )
        assert args.enable_performance_monitoring is True

    def test_performance_monitoring_disabled_by_default(self, argparser):
        """Test that performance monitoring is disabled by default."""
        args = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert hasattr(args, 'enable_performance_monitoring')
        assert args.enable_performance_monitoring is False

    def test_performance_interval_argument(self, argparser):
        """Test --performance-interval argument."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--performance-interval', '30']
        )
        assert args.performance_interval == 30

    def test_performance_interval_default(self, argparser):
        """Test default value for performance interval."""
        args = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert args.performance_interval == 30

    def test_performance_pushgateway_argument(self, argparser):
        """Test --performance-pushgateway argument."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--performance-pushgateway', 'http://monit:9091']
        )
        assert args.performance_pushgateway == 'http://monit:9091'

    def test_performance_export_format_json(self, argparser):
        """Test --performance-export-format with json."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--performance-export-format', 'json']
        )
        assert args.performance_export_format == 'json'

    def test_performance_export_format_prometheus(self, argparser):
        """Test --performance-export-format with prometheus."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--performance-export-format', 'prometheus']
        )
        assert args.performance_export_format == 'prometheus'

    def test_performance_export_format_both(self, argparser):
        """Test --performance-export-format with both."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--performance-export-format', 'both']
        )
        assert args.performance_export_format == 'both'

    def test_performance_export_format_default(self, argparser):
        """Test default value for performance export format."""
        args = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert args.performance_export_format == 'both'

    def test_invalid_performance_export_format(self, argparser):
        """Test invalid performance export format."""
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(
                ['--file', 'molecule.json', '--performance-export-format', 'invalid']
            )

    def test_complete_performance_monitoring_configuration(self, argparser):
        """Test complete performance monitoring configuration."""
        args = argparser.parser.parse_args(
            [
                '--file',
                'molecule.json',
                '--enable-performance-monitoring',
                '--performance-interval',
                '10',
                '--performance-pushgateway',
                'http://monit:9091',
                '--performance-export-format',
                'both',
            ]
        )
        assert args.enable_performance_monitoring is True
        assert args.performance_interval == 10
        assert args.performance_pushgateway == 'http://monit:9091'
        assert args.performance_export_format == 'both'

    def test_performance_interval_zero(self, argparser, capsys):
        """The interval is a positive integer: zero is refused, naming the flag."""
        with pytest.raises(SystemExit) as excinfo:
            argparser.parser.parse_args(['--file', 'molecule.json', '--performance-interval', '0'])
        assert excinfo.value.code == 2
        assert 'argument --performance-interval:' in capsys.readouterr().err

    def test_performance_interval_large_value(self, argparser):
        """Test performance interval with large value."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--performance-interval', '3600']
        )
        assert args.performance_interval == 3600

    def test_performance_interval_invalid_string(self, argparser):
        """Test performance interval with invalid string."""
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(
                ['--file', 'molecule.json', '--performance-interval', 'invalid']
            )

    def test_performance_pushgateway_url_formats(self, argparser):
        """Test various URL formats for pushgateway."""
        test_urls = [
            'http://localhost:9091',
            'http://monit:9091',
            'http://192.168.1.100:9091',
            'http://monitoring-server.example.com:9091',
        ]

        for url in test_urls:
            args = argparser.parser.parse_args(
                ['--file', 'molecule.json', '--performance-pushgateway', url]
            )
            assert args.performance_pushgateway == url

    @pytest.mark.parametrize('export_format', ['json', 'prometheus', 'both'])
    def test_all_valid_export_formats(self, argparser, export_format):
        """Test all valid export format options."""
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--performance-export-format', export_format]
        )
        assert args.performance_export_format == export_format


class TestSeedArgument:
    """Tests for the --seed CLI argument."""

    def test_seed_default_none(self, argparser):
        """Test that seed defaults to None when not specified."""
        args = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert args.seed is None

    def test_seed_explicit(self, argparser):
        """Test that seed uses explicit value when provided."""
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--seed', '42'])
        assert args.seed == 42

    def test_seed_zero(self, argparser):
        """Test that seed=0 is valid."""
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--seed', '0'])
        assert args.seed == 0

    def test_seed_invalid_string(self, argparser):
        """Test that non-integer seed is rejected."""
        with pytest.raises(SystemExit):
            argparser.parser.parse_args(['--file', 'molecule.json', '--seed', 'abc'])

    def test_seed_negative_is_refused_naming_the_flag(self, argparser, capsys):
        """numpy rejects a negative seed deep inside the run; the flag must refuse it first."""
        with pytest.raises(SystemExit) as excinfo:
            argparser.parser.parse_args(['--file', 'molecule.json', '--seed', '-1'])
        assert excinfo.value.code == 2
        assert 'argument --seed: -1 is not a non-negative integer' in capsys.readouterr().err


class TestNoAnalyticArgument:
    """Tests for the --no-analytic CLI argument (benchmark-only opt-out)."""

    def test_no_analytic_default_off(self, argparser):
        """Test that --no-analytic defaults to False, so the analytic path stays automatic."""
        args = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert args.no_analytic is False

    def test_no_analytic_store_true(self, argparser):
        """Test that --no-analytic is a store_true flag."""
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--no-analytic'])
        assert args.no_analytic is True


class TestFreezeCoreArgument:
    def test_freeze_core_defaults_to_false(self, argparser):
        args = argparser.parser.parse_args(['--file', 'm.json'])

        assert args.freeze_core is False

    def test_freeze_core_flag_enables_it(self, argparser):
        args = argparser.parser.parse_args(['--file', 'm.json', '--freeze-core'])

        assert args.freeze_core is True

    def test_no_freeze_core_disables_it(self, argparser):
        args = argparser.parser.parse_args(
            ['--file', 'm.json', '--freeze-core', '--no-freeze-core']
        )

        assert args.freeze_core is False


def _validated(argparser, monkeypatch, *flags):
    """parse_args() the way the CLI does: argv, then the cross-flag checks."""
    monkeypatch.setattr('sys.argv', ['quantum-pipeline', '--file', 'molecule.json', *flags])
    return argparser.parse_args()


class TestKafkaNumericOptions:
    """The retry and timeout flags reach the producer as numbers, not strings."""

    def test_explicit_values_are_ints(self, argparser):
        args = argparser.parser.parse_args(
            [
                '--file',
                'molecule.json',
                '--retries',
                '5',
                '--retry-delay',
                '4',
                '--internal-retries',
                '2',
                '--timeout',
                '7',
            ]
        )
        assert (args.retries, args.retry_delay) == (5, 4)
        assert (args.internal_retries, args.timeout) == (2, 7)

    def test_defaults_are_ints(self, argparser):
        args = argparser.parser.parse_args(['--file', 'molecule.json'])
        assert (args.retries, args.retry_delay) == (3, 2)
        assert isinstance(args.retries, int)
        assert isinstance(args.retry_delay, int)

    def test_zero_delay_and_zero_internal_retries_are_valid(self, argparser):
        args = argparser.parser.parse_args(
            ['--file', 'molecule.json', '--retry-delay', '0', '--internal-retries', '0']
        )
        assert (args.retry_delay, args.internal_retries) == (0, 0)

    @pytest.mark.parametrize(
        ('flag', 'value'),
        [
            ('--retries', '0'),
            ('--retries', '-1'),
            ('--retries', 'many'),
            ('--retry-delay', '-1'),
            ('--retry-delay', '1.5'),
            ('--internal-retries', '-1'),
            ('--timeout', '0'),
            ('--timeout', '-3'),
            ('--min-qubits', '0'),
            ('--performance-interval', '0'),
        ],
    )
    def test_bad_values_are_refused_naming_the_flag(self, argparser, capsys, flag, value):
        with pytest.raises(SystemExit) as excinfo:
            argparser.parser.parse_args(['--file', 'molecule.json', flag, value])
        assert excinfo.value.code == 2
        assert f'argument {flag}:' in capsys.readouterr().err

    def test_option_without_kafka_is_refused(self, argparser, monkeypatch, capsys):
        with pytest.raises(SystemExit) as excinfo:
            _validated(argparser, monkeypatch, '--retries', '5')
        assert excinfo.value.code == 2
        assert '--kafka must be set' in capsys.readouterr().err

    @pytest.mark.parametrize(
        'flags',
        [
            ['--retries', '3'],
            ['--retry-delay', '2'],
            ['--internal-retries', '0'],
            ['--timeout', '10'],
        ],
    )
    def test_default_valued_option_without_kafka_is_not_refused(
        self, argparser, monkeypatch, flags
    ):
        """An explicit value equal to the default changes nothing, so it is not 'set'."""
        _validated(argparser, monkeypatch, *flags)

    def test_options_with_kafka_are_accepted(self, argparser, monkeypatch):
        args = _validated(
            argparser, monkeypatch, '--kafka', '--retries', '5', '--retry-delay', '1'
        )
        assert (args.retries, args.retry_delay) == (5, 1)


class TestMoleculeIndexArgument:
    def test_explicit_value_is_an_int(self, argparser):
        args = argparser.parser.parse_args(['--file', 'molecule.json', '--molecule-index', '2'])
        assert args.molecule_index == 2

    def test_negative_value_is_refused_naming_the_flag(self, argparser, capsys):
        with pytest.raises(SystemExit) as excinfo:
            argparser.parser.parse_args(['--file', 'molecule.json', '--molecule-index', '-1'])
        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert 'argument --molecule-index: -1 is not a non-negative integer' in err


class TestLogLevelFlag:
    def test_flag_reaches_loggers_made_at_import_time(self, argparser, monkeypatch):
        """The CLI and parser loggers exist before --log-level is parsed."""
        _validated(argparser, monkeypatch, '--log-level', 'ERROR')

        assert settings.LOG_LEVEL == logging.ERROR
        assert logging.getLogger('QuantumPipeline').level == logging.ERROR
        assert argparser.logger.level == logging.ERROR

    def test_deprecation_warning_follows_the_level(self, argparser, monkeypatch, caplog):
        kwargs = {
            'file': 'molecules.json',
            'basis': 'sto3g',
            'max_steps': None,
            'max_iterations': 5,
            'convergence': False,
            'optimizer': 'COBYLA',
            'ansatz_reps': 1,
            'report': False,
            'kafka': False,
            'backend_config': None,
        }

        def run_at(level):
            _validated(argparser, monkeypatch, '--log-level', level)
            caplog.clear()
            with patch('quantum_pipeline.cli.VQERunner'), caplog.at_level(logging.DEBUG):
                execute_simulation(**kwargs)
            return caplog.text

        assert '--max-iterations is deprecated' in run_at('WARNING')
        assert '--max-iterations is deprecated' not in run_at('ERROR')
