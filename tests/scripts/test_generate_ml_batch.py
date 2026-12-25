"""The batch script: every run it plans is one the pipeline accepts, and has its own key."""

import json
import sys
from pathlib import Path

import pytest

from quantum_pipeline.configs.parsing.argparser import QuantumPipelineArgParser

REPO = Path(__file__).parents[2]
sys.path.insert(0, str(REPO / 'scripts'))

from generate_ml_batch import (  # noqa: E402
    LANE_GPU,
    LANE_MOLECULE_FILES,
    LANE_SERVICES,
    TIER_CONFIGS,
    _phase_sorted_optimizers,
    build_docker_command,
    generate_run_matrix,
)


@pytest.fixture(scope='module')
def runs():
    return [
        run
        for config in TIER_CONFIGS.values()
        for lane in generate_run_matrix(config, LANE_MOLECULE_FILES).values()
        for run in lane
    ]


def test_no_two_runs_share_a_key(runs):
    """A run whose key is already done is skipped, and the batch still reports 100 %."""
    keys = [run['key'] for run in runs]

    assert len(keys) > 1000
    assert len(set(keys)) == len(keys)


def test_each_tier_runs_its_molecules_with_the_validated_optimizers_first():
    for tier, config in TIER_CONFIGS.items():
        lanes = generate_run_matrix(config, LANE_MOLECULE_FILES)

        molecules = {run['molecule_name'] for lane in lanes.values() for run in lane}
        assert len(molecules) == (8 if config['molecule_filter'] is None else len(molecules))
        assert molecules == set(config['molecule_filter'] or molecules), tier
        for lane in lanes.values():
            order = list(dict.fromkeys(run['optimizer'] for run in lane))
            assert set(order) == set(config['optimizers'])
            assert order[:2] == ['L-BFGS-B', 'COBYLA']

    assert _phase_sorted_optimizers(['Other', 'TNC', 'COBYLA']) == ['COBYLA', 'TNC', 'Other']


def test_lane_without_a_molecule_file_is_left_out():
    lanes = generate_run_matrix(TIER_CONFIGS[1], {**LANE_MOLECULE_FILES, 'gpu1': 'missing.json'})

    assert lanes.keys() == {'gpu2', 'cpu'}


def test_index_points_at_the_molecule(runs):
    files = {name: json.loads((REPO / name).read_text()) for name in LANE_MOLECULE_FILES.values()}

    for run in runs:
        assert files[run['molecule_file']][run['molecule_index']]['name'] == run['molecule_name']


def test_every_kind_of_run_is_a_valid_command(runs, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the parser creates its folders here
    kinds = {
        (
            run['lane'],
            run['config']['basis'],
            run['optimizer'],
            run['init_strategy'],
            run['ansatz'],
        ): run
        for run in runs
    }

    for (lane, basis, optimizer, init_strategy, ansatz), run in kinds.items():
        service = LANE_SERVICES[lane]
        command = build_docker_command(
            service,
            run['molecule_file'],
            optimizer,
            init_strategy,
            run['seed'],
            ansatz,
            run['config'],
            LANE_GPU[lane],
            molecule_index=run['molecule_index'],
        )
        monkeypatch.setattr('sys.argv', command[command.index(service) :])

        config = QuantumPipelineArgParser().get_config()

        assert (config['basis'], config['optimizer']) == (basis, optimizer)
        assert (config['init_strategy'], config['ansatz_type']) == (init_strategy, ansatz)
        assert (config['seed'], config['molecule_index']) == (run['seed'], run['molecule_index'])
        assert (config['kafka'], config['convergence'], config['threshold']) == (True, True, 1e-6)
        assert config['exact'] is True  # sampled energies do not work with gradients
        assert config['backend_config'].gpu is LANE_GPU[lane]
