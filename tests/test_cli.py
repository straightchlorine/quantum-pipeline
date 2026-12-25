import json
from unittest.mock import Mock, patch

import pytest

from quantum_pipeline.cli import execute_simulation, main
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError


def _kwargs(**overrides):
    kwargs = {
        'file': 'molecules.json',
        'basis': 'sto3g',
        'max_steps': None,
        'max_iterations': None,
        'convergence': False,
        'threshold': 1e-6,
        'optimizer': 'COBYLA',
        'ansatz_reps': 3,
        'shots': 1024,
        'report': False,
        'kafka': False,
        'kafka_config': Mock(),
        'backend_config': Mock(),
    }
    kwargs.update(overrides)
    return kwargs


def _run(**overrides):
    with patch('quantum_pipeline.cli.VQERunner') as mock_runner:
        execute_simulation(**_kwargs(**overrides))
    return mock_runner.call_args.kwargs


def test_geometry_scale_forwarded_to_runner():
    assert _run(geometry_scale=1.25)['geometry_scale'] == 1.25


def test_geometry_scale_absent_from_config_defaults_to_one():
    assert _run()['geometry_scale'] == 1.0


def test_freeze_core_forwarded_to_runner():
    assert _run(freeze_core=True)['freeze_core'] is True


def test_freeze_core_absent_from_config_defaults_false():
    # An old run_configs/ dump has no such key.
    assert _run()['freeze_core'] is False


@pytest.mark.parametrize('max_steps', [None, 500])
def test_convergence_passes_no_step_limit(max_steps, caplog):
    """VQESolver rejects both limits at once, so an explicit cap must be dropped, not passed."""
    call = _run(convergence=True, max_steps=max_steps, threshold=1e-4)
    assert ('--max-steps 500 ignored' in caplog.text) is (max_steps is not None)
    assert call['max_steps'] is None
    assert call['convergence_threshold'] == 1e-4


def test_without_convergence_max_steps_is_kept():
    call = _run(max_steps=500)
    assert call['max_steps'] == 500
    assert call['convergence_threshold'] is None


def test_unflagged_run_gets_both_defaults():
    """A run with no budget flag gets both DEFAULTS values."""
    call = _run()
    assert call['max_steps'] == DEFAULTS['max_steps'] == 300
    assert call['max_evaluations'] == DEFAULTS['max_evaluations']
    assert 'max_iterations' not in call
    assert call['no_analytic'] is False


def test_max_iterations_alias_becomes_max_steps_with_a_warning():
    with patch('quantum_pipeline.cli.logger') as logger:
        call = _run(max_iterations=42)
    assert call['max_steps'] == 42
    assert 'max_iterations' not in call
    # the alias does not bound evaluations, which keep their own default
    assert call['max_evaluations'] == DEFAULTS['max_evaluations']
    logger.warning.assert_called_once()
    assert 'deprecated' in logger.warning.call_args.args[0]


def test_max_steps_and_alias_together_is_a_config_error():
    with pytest.raises(InvalidSolverConfigError, match='--max-iterations'):
        _run(max_steps=5, max_iterations=7)


def test_max_steps_and_alias_together_exit_cleanly(monkeypatch, capsys):
    """Through main() the conflict is a usage error: exit 2 with the reason, no traceback."""
    monkeypatch.setattr('sys.argv', ['quantum-pipeline', '-f', 'molecules.json'])
    with (
        patch(
            'quantum_pipeline.cli.QuantumPipelineArgParser.get_config',
            return_value=_kwargs(max_steps=5, max_iterations=7),
        ),
        patch('quantum_pipeline.cli.os.path.isfile', return_value=True),
        patch('quantum_pipeline.cli.load_molecule'),
        patch('quantum_pipeline.cli.VQERunner'),
        pytest.raises(SystemExit) as excinfo,
    ):
        main()
    assert excinfo.value.code == 2
    assert 'deprecated alias of --max-steps' in capsys.readouterr().err


def test_dump_with_conflicting_budget_flags_exits_cleanly(monkeypatch, capsys):
    """--dump resolves the budget inside get_config, so the clash must be a usage error too."""
    monkeypatch.setattr('sys.argv', ['quantum-pipeline', '-f', 'molecules.json'])
    message = '--max-iterations is a deprecated alias of --max-steps; give only one of them'
    with (
        patch(
            'quantum_pipeline.cli.QuantumPipelineArgParser.get_config',
            side_effect=InvalidSolverConfigError(message),
        ),
        pytest.raises(SystemExit) as excinfo,
    ):
        main()
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_convergence_keeps_default_evaluation_ceiling_when_loaded_null():
    """A --load config may carry null; convergence mode must still get a bound on calls."""
    call = _run(convergence=True, max_evaluations=None)
    assert call['max_evaluations'] == DEFAULTS['max_evaluations']


def test_max_evaluations_is_passed_on_with_and_without_convergence():
    """The ceiling reaches the runner on both paths; --convergence must not drop it."""
    assert _run(max_evaluations=1234)['max_evaluations'] == 1234
    assert _run(convergence=True, max_evaluations=1234)['max_evaluations'] == 1234


def test_default_shots_none_runs_exact():
    """Without --shots the runner gets default_shots=None, the exact path."""
    assert _run(shots=DEFAULTS['shots'])['default_shots'] is None


def test_explicit_shots_are_passed_on():
    assert _run(shots=512)['default_shots'] == 512


def test_exact_overrides_shots():
    assert _run(shots=512, exact=True)['default_shots'] is None


def test_kafka_servers_env_ignored_when_kafka_disabled(monkeypatch):
    """kafka_config is None with --kafka off, so the env override must not be applied."""
    monkeypatch.setenv('KAFKA_SERVERS', 'broker:9092')

    call = _run(kafka=False, kafka_config=None)

    assert call['kafka_config'] is None


def test_kafka_servers_env_overrides_config_when_kafka_enabled(monkeypatch):
    monkeypatch.setenv('KAFKA_SERVERS', 'broker:9092')
    kafka_config = Mock()

    call = _run(kafka=True, kafka_config=kafka_config)

    assert call['kafka_config'] is kafka_config
    assert kafka_config.servers == 'broker:9092'


def test_invalid_solver_config_exits_cleanly(monkeypatch, capsys):
    """A bad flag combination (gradient optimizer with sampled shots) is a usage error: exit 2
    with the message on stderr, not a Python traceback."""
    monkeypatch.setattr('sys.argv', ['quantum-pipeline', '-f', 'molecules.json'])
    message = 'Optimizer L-BFGS-B needs a gradient, but default_shots=1024 samples the objective.'
    with (
        patch('quantum_pipeline.cli.QuantumPipelineArgParser.get_config', return_value={}),
        patch(
            'quantum_pipeline.cli.execute_simulation',
            side_effect=InvalidSolverConfigError(message),
        ),
        pytest.raises(SystemExit) as excinfo,
    ):
        main()
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_missing_molecule_file_exits_cleanly(monkeypatch, capsys, tmp_path):
    """A --file path that does not exist is a usage error (exit 2), not a FileNotFoundError
    traceback from the molecule loader."""
    missing = tmp_path / 'molecules.json'
    monkeypatch.setattr('sys.argv', ['quantum-pipeline', '-f', str(missing)])
    with (
        patch(
            'quantum_pipeline.cli.QuantumPipelineArgParser.get_config',
            return_value={'file': str(missing)},
        ),
        patch('quantum_pipeline.cli.execute_simulation') as execute,
        pytest.raises(SystemExit) as excinfo,
    ):
        main()
    assert excinfo.value.code == 2
    execute.assert_not_called()
    assert 'no such file' in capsys.readouterr().err


_H2 = json.dumps([{'symbols': ['H', 'H'], 'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]}])


def _exit_of_main(monkeypatch, capsys, kwargs):
    """Run main() with the parser's result fixed; return (exit code, stderr)."""
    monkeypatch.setattr('sys.argv', ['quantum-pipeline', '-f', kwargs['file']])
    with (
        patch('quantum_pipeline.cli.QuantumPipelineArgParser.get_config', return_value=kwargs),
        pytest.raises(SystemExit) as excinfo,
    ):
        main()
    return excinfo.value.code, capsys.readouterr().err


@pytest.mark.parametrize('index', [3, 99])
def test_molecule_index_out_of_range_exits_cleanly(monkeypatch, capsys, tmp_path, index):
    """An index past the end of the file is a usage error naming the flag, value and range."""
    path = tmp_path / 'molecules.json'
    path.write_text(_H2)
    kwargs = _kwargs(file=str(path), molecule_index=index, backend_config=None, kafka_config=None)

    code, err = _exit_of_main(monkeypatch, capsys, kwargs)

    assert code == 2
    assert f'--molecule-index {index} is out of range for {path} (valid: 0 to 0)' in err
    assert 'Traceback' not in err


@pytest.mark.parametrize(
    'content',
    [
        '{not json',
        '{"backend_config": {}}',
        '[{"symbols": ["H", "H"]}]',
    ],
    ids=['invalid-json', 'config-not-molecules', 'missing-coords'],
)
def test_file_that_is_not_a_molecule_file_exits_cleanly(monkeypatch, capsys, tmp_path, content):
    path = tmp_path / 'molecules.json'
    path.write_text(content)

    code, err = _exit_of_main(monkeypatch, capsys, _kwargs(file=str(path)))

    assert code == 2
    assert f'--file {path}: not a molecule file' in err
    assert 'Traceback' not in err


def test_load_of_a_molecule_file_exits_cleanly(monkeypatch, capsys, tmp_path):
    """--load FILE where FILE is valid JSON but a molecule list, not a --dump configuration."""
    path = tmp_path / 'molecules.json'
    path.write_text(_H2)
    monkeypatch.setattr('sys.argv', ['quantum-pipeline', '-f', str(path), '--load', str(path)])

    with pytest.raises(SystemExit) as excinfo:
        main()

    err = capsys.readouterr().err
    assert excinfo.value.code == 2
    assert f'--load {path}: not a configuration written by --dump' in err
    assert 'Traceback' not in err
