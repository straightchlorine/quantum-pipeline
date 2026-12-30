"""The grid of the data set, and a small grid run, stopped and continued."""

import fcntl
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import run_grid
from qiskit.circuit.library import EfficientSU2, ExcitationPreserving
from qiskit.quantum_info import Statevector

from quantum_pipeline.circuits import HFData, build_hf_initial_state
from quantum_pipeline.drivers.hartree_fock import ElectronicIntegrals
from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.solvers.vqe_solver import VQESolver
from quantum_pipeline.structures.outcome import judge

SMALL = {
    'molecule_file': 'data/molecules.grid.json',
    'basis': 'sto3g',
    'freeze_core': True,
    'optimizer': 'L-BFGS-B',
    'max_steps': 15,
    'max_evaluations': 1000,
    'base_seed': 1,
    'scales': [1.0],
    'arms': [
        {
            'ansatz': 'EfficientSU2',
            'reps': 2,
            'start': 'random',
            'sigma': None,
            'seeds': 2,
            'molecules': ['H2'],
        },
        {
            'ansatz': 'ExcitationPreserving',
            'reps': 1,
            'start': 'hf',
            'sigma': 0.5,
            'seeds': 1,
            'molecules': ['LiH'],
        },
    ],
}
HYDROGEN = 'H2_1.0_EfficientSU2_2_random_None_0'
LITHIUM_HYDRIDE = 'LiH_1.0_ExcitationPreserving_1_hf_0.5_0'


def start(folder, grid=SMALL, commit='3.5.1-0-gabcdef0'):
    """Run main() and return its exit code or message."""
    folder.mkdir(exist_ok=True)
    (folder / 'grid.json').write_text(json.dumps(grid))
    arguments = f'run_grid --grid {folder}/grid.json --output {folder} --commit {commit} --jobs 2'

    with pytest.MonkeyPatch.context() as patch, pytest.raises(SystemExit) as stop:
        patch.setattr('sys.argv', arguments.split())
        run_grid.main()
    return stop.value.code


def rows(folder, file='runs.jsonl'):
    return {run_grid.name(r): r for r in map(json.loads, (folder / file).read_text().splitlines())}


@pytest.fixture(scope='module')
def finished(tmp_path_factory):
    folder = tmp_path_factory.mktemp('grid')
    assert start(folder) == 0
    return folder


@pytest.fixture
def copied(finished, tmp_path):
    return Path(shutil.copytree(finished, tmp_path / 'grid'))


@pytest.fixture
def one_run(tmp_path):
    """One run in this process, so that a test can patch the solver."""
    for part in ('angles', 'integrals'):
        (tmp_path / part).mkdir()

    def do(**settings):
        return run_grid.attempt(run_grid.plan(SMALL)[0], {**SMALL, **settings}, tmp_path)

    return do


def test_grid_of_the_data_set():
    grid = json.loads(Path('data/grid.json').read_text())
    runs = run_grid.plan(grid)

    configurations = [tuple(r[k] for k in run_grid.SETTINGS[:-1]) for r in runs]
    assert (len(runs), len(set(configurations))) == (1905, 123)
    assert len({r['seed'] for r in runs}) == 1905
    assert len(set(configurations[:123])) == 123

    # the data set is made with these seeds
    assert run_grid.name(runs[0]) == 'H2_1.0_EfficientSU2_3_random_None_0'
    assert runs[0]['seed'] == 3784307291

    molecules = {m['name']: m for m in json.loads(Path(grid['molecule_file']).read_text())}
    for arm in grid['arms']:
        for molecule in arm['molecules']:
            assert set(grid['scales']) <= set(molecules[molecule]['scales'])


def saved_angles(folder, run):
    return np.load(folder / 'angles' / f'{run}.npz')


def energy_of(folder, row):
    """The total energy as a function of the angles, from the saved files alone."""
    saved = np.load(folder / 'integrals' / f'{row["molecule"]}_{row["scale"]}.npz')
    integrals = ElectronicIntegrals(saved['one_body'], saved['two_body'])
    operator = JordanWignerMapper().map(integrals)

    if row['ansatz'] == 'EfficientSU2':
        circuit = EfficientSU2(row['qubits'], reps=row['reps'])
    else:
        hf_state = build_hf_initial_state(
            HFData(tuple(saved['num_particles']), row['qubits'] // 2)
        )
        circuit = ExcitationPreserving(
            row['qubits'], reps=row['reps'], entanglement='full', initial_state=hf_state
        )

    def energy(x):
        state = Statevector(circuit.assign_parameters(x))
        return state.expectation_value(operator).real + saved['nuclear'] + saved['core']

    return energy


def test_line_of_a_run(finished):
    row = rows(finished)[HYDROGEN]

    assert (row['qubits'], row['active_electrons'], row['parameters']) == (4, 2, 24)
    assert row['hf'] == pytest.approx(-1.1166844, abs=1e-6)
    assert row['exact'] == pytest.approx(-1.1372702, abs=1e-6)
    assert row['exact'] < row['mp2'] < row['hf']
    # two protons at 0.7414 angstrom
    assert row['nuclear'] == pytest.approx(0.529177210903 / 0.7414, abs=1e-8)
    assert row['core'] == 0

    assert (row['steps'], row['stop'], row['jobs']) == (15, 'MAX_STEPS_REACHED', 2)
    assert row['final'] == pytest.approx(min(row['energy_per_step']), abs=1e-9)

    assert [len(row[k]) for k in row if k.endswith('_per_step')] == [16] * 4
    done = row['evaluations_per_step']
    assert (done[0], done[-1]) == (1, row['evaluations'])
    assert done == sorted(set(done))
    assert row['evaluations'] > 16


@pytest.mark.parametrize('run', [HYDROGEN, LITHIUM_HYDRIDE])
def test_outcome_belongs_to_the_energies_of_the_line(finished, run):
    row = rows(finished)[run]
    outcome = judge(row['final'], row['hf'], row['exact'])
    assert (row['outcome'], row['below_exact'], row['fcr']) == outcome


def test_line_of_a_run_with_a_frozen_core(finished):
    row = rows(finished)[LITHIUM_HYDRIDE]

    assert (row['qubits'], row['active_electrons']) == (10, 2)
    assert row['core'] == pytest.approx(-7.798332754, abs=1e-6)
    # this circuit keeps the number of electrons
    assert row['electrons'] == pytest.approx(2, abs=1e-9)
    assert row['wrong_number'] is False


@pytest.mark.parametrize('run', [HYDROGEN, LITHIUM_HYDRIDE])
def test_angles_give_the_energies_of_the_steps(finished, run):
    row, saved = rows(finished)[run], saved_angles(finished, run)
    energy = energy_of(finished, row)

    assert saved['angles'].shape == (row['steps'] + 1, row['parameters'])
    for step in (0, 3, row['steps']):
        expected = pytest.approx(row['energy_per_step'][step], abs=1e-9)
        assert energy(saved['angles'][step]) == expected
    assert energy(saved['final']) == pytest.approx(row['final'], abs=1e-9)


def test_start_follows_from_the_seed(finished):
    row = rows(finished)[HYDROGEN]
    uniform = np.random.default_rng(row['seed']).random(24)
    np.testing.assert_array_equal(
        saved_angles(finished, HYDROGEN)['angles'][0], 2 * np.pi * uniform
    )

    row = rows(finished)[LITHIUM_HYDRIDE]
    push = np.random.default_rng(row['seed']).standard_normal(row['parameters'])
    np.testing.assert_array_equal(saved_angles(finished, LITHIUM_HYDRIDE)['angles'][0], 0.5 * push)


def test_gradients_belong_to_the_angles_of_their_step(finished):
    row = rows(finished)[HYDROGEN]
    x = saved_angles(finished, HYDROGEN)['angles'][3]
    energy = energy_of(finished, row)

    gradient = [(energy(x + d) - energy(x - d)) / 2e-5 for d in 1e-5 * np.eye(24)]

    assert np.abs(gradient).max() == pytest.approx(row['largest_gradient_per_step'][3], abs=1e-7)
    assert np.linalg.norm(gradient) == pytest.approx(row['gradient_per_step'][3], abs=1e-7)


def test_stopped_grid_goes_on(finished, copied, monkeypatch):
    first, second, _ = (copied / 'runs.jsonl').read_text().splitlines()
    # killed while it wrote the second line
    (copied / 'runs.jsonl').write_text(first + '\n' + second[: len(second) // 2])

    monkeypatch.setenv('RAYON_NUM_THREADS', '3')
    assert start(copied) == 0

    lines = (copied / 'runs.jsonl').read_text().splitlines()
    assert lines[0] == first
    assert len(lines) == 3

    before, after = rows(finished), rows(copied)
    assert before.keys() == after.keys()
    for run in before:
        assert after[run]['energy_per_step'] == before[run]['energy_per_step']


def test_folder_of_another_version_is_refused(copied):
    data = (copied / 'runs.jsonl').read_bytes()

    assert 'another commit;' in start(copied, commit='3.5.2-0-g1234567')
    assert 'another grid;' in start(copied, {**SMALL, 'base_seed': 2})

    environment = json.loads((copied / 'environment.json').read_text())
    environment['packages']['numpy'] = environment['lock_sha256'] = 'older'
    environment['molecules'][0]['coords'][1][2] += 0.01
    (copied / 'environment.json').write_text(json.dumps(environment))
    assert 'another lock_sha256, packages, molecules;' in start(copied)

    assert (copied / 'runs.jsonl').read_bytes() == data


def test_run_with_other_integrals_fails(copied):
    file = copied / 'integrals' / 'H2_1.0.npz'
    with np.load(file) as saved:
        arrays = dict(saved)
    np.savez(file, **{**arrays, 'one_body': arrays['one_body'] + 1e-14})
    (copied / 'runs.jsonl').write_text('')

    assert start(copied) == 1

    assert list(rows(copied)) == [LITHIUM_HYDRIDE]
    errors = [failed['error'] for failed in rows(copied, 'errors.jsonl').values()]
    assert len(errors) == 2
    assert all('one_body differ' in error for error in errors)


def test_first_integrals_stay(tmp_path, monkeypatch):
    hf_data = HFData((1, 1), 2, nuclear_repulsion_energy=0.7)
    first = ElectronicIntegrals(np.eye(2), np.zeros((2, 2, 2, 2)))
    path = tmp_path / 'H2_1.0.npz'
    run_grid.check_integrals(path, first, hf_data)

    # as if a second run had looked before the first one wrote
    monkeypatch.setattr(Path, 'exists', lambda _: False)
    with pytest.raises(RuntimeError, match='one_body differ'):
        run_grid.check_integrals(path, first._replace(one_body=2 * np.eye(2)), hf_data)

    np.testing.assert_array_equal(np.load(path)['one_body'], np.eye(2))
    assert [file.name for file in tmp_path.iterdir()] == ['H2_1.0.npz']


def test_run_uses_the_integrals_that_were_checked(one_run, monkeypatch):
    calls = []
    build = VQERunner.provide_hamiltonian
    monkeypatch.setattr(
        VQERunner, 'provide_hamiltonian', lambda *args: calls.append(args) or build(*args)
    )

    assert 'error' not in one_run()
    assert len(calls) == 1


def test_folder_in_use_is_refused(copied):
    with (copied / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert 'in use' in start(copied)


def test_failed_run_is_listed_and_tried_again(tmp_path):
    # Hartree-Fock does not converge for HF at three times its bond length
    arm = {**SMALL['arms'][1], 'molecules': ['HF', 'H2']}
    grid = {**SMALL, 'scales': [3.0], 'arms': [arm]}

    for _ in range(2):
        assert start(tmp_path / 'grid', grid) == 1

        assert list(rows(tmp_path / 'grid')) == ['H2_3.0_ExcitationPreserving_1_hf_0.5_0']
        (line,) = (tmp_path / 'grid' / 'errors.jsonl').read_text().splitlines()
        failed = json.loads(line)
        assert failed['molecule'] == 'HF'
        assert 'did not converge' in failed['error']
        assert failed['traceback'].startswith('Traceback')


@pytest.mark.parametrize(
    ('patched', 'message'),
    [
        ('quantum_pipeline.solvers.vqe_solver.VQESolver.final_state', 'no final energy'),
        ('quantum_pipeline.runners.vqe_runner.exact_energy', 'no exact energy'),
    ],
)
def test_run_without_an_outcome_is_a_failed_one(one_run, monkeypatch, patched, message):
    monkeypatch.setattr(patched, lambda *_: None)
    assert message in one_run()['error']


def test_final_angles_are_those_of_the_lowest_evaluation(one_run, tmp_path, monkeypatch):
    # as if the start had been the lowest one
    monkeypatch.setattr(VQESolver, '_best_step', lambda solver: solver.vqe_process[0])

    row = one_run(max_evaluations=5)

    saved = saved_angles(tmp_path, HYDROGEN)
    np.testing.assert_array_equal(saved['final'], saved['angles'][0])
    assert row['final'] == pytest.approx(row['energy_per_step'][0], abs=1e-9)
    assert (row['evaluations'], row['stop']) == (5, 'MAX_EVALUATIONS_REACHED')
