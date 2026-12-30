"""Run every configuration of a grid file, once per seed, and save each run step by step.

    python scripts/run_grid.py --output FOLDER --commit "$(git describe --tags --long --dirty)"

Run it from the repository root. Start it again with the same folder to go on after a stop.
The energies in runs.jsonl are totals in Ha.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import logging
import multiprocessing
import os
import platform
import time
import traceback
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import distributions
from pathlib import Path
from unittest.mock import patch

import numpy as np

from quantum_pipeline import __version__
from quantum_pipeline.circuits import HFData
from quantum_pipeline.drivers.geometry import scale_geometry
from quantum_pipeline.drivers.hartree_fock import ElectronicIntegrals
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.solvers.optimizer_config import get_optimizer_configuration
from quantum_pipeline.solvers.vqe_solver import VQESolver
from quantum_pipeline.structures.outcome import judge

SETTINGS = ('molecule', 'scale', 'ansatz', 'reps', 'start', 'sigma', 'trial')

# The number of threads changes the last digits of a run. Rayon is the thread library of Qiskit.
ONE_THREAD = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'RAYON_NUM_THREADS': '1'}


def name(run: dict) -> str:
    return '_'.join(str(run[key]) for key in SETTINGS)


def derive_seed(base: int, run: dict) -> int:
    """The settings alone decide the seed, so it stays when other runs are added."""
    digest = hashlib.sha256(f'{base}_{name(run)}'.encode()).digest()
    return int.from_bytes(digest[:4], 'big')


def plan(grid: dict) -> list[dict]:
    """All runs, the first seed of every configuration before any second one."""
    runs = [
        {
            'molecule': molecule,
            'scale': scale,
            'ansatz': arm['ansatz'],
            'reps': arm['reps'],
            'start': arm['start'],
            'sigma': arm['sigma'],
            'trial': trial,
        }
        for arm in grid['arms']
        for molecule in arm['molecules']
        for scale in grid['scales']
        for trial in range(arm['seeds'])
    ]
    runs.sort(key=lambda run: run['trial'])
    return [{**run, 'seed': derive_seed(grid['base_seed'], run)} for run in runs]


def check_integrals(path: Path, integrals: ElectronicIntegrals, hf_data: HFData) -> None:
    """Save the integrals, or compare them with the saved ones.

    The angles of a run fit these integrals only: another machine can flip the sign of an orbital.
    """
    built = {
        'one_body': integrals.one_body,
        'two_body': integrals.two_body,
        'nuclear': hf_data.nuclear_repulsion_energy,
        'core': hf_data.core_energy or 0.0,
        'num_particles': hf_data.num_particles,
    }

    if not path.exists():
        # several runs can get here at the same time: the first complete file stays
        unfinished = path.with_suffix(f'.{os.getpid()}')
        with unfinished.open('wb') as f:
            np.savez(f, **built)
            f.flush()
            os.fsync(f.fileno())

        with contextlib.suppress(FileExistsError):
            os.link(unfinished, path)
        unfinished.unlink()

    with np.load(path) as saved:
        different = [key for key in built if not np.array_equal(saved[key], built[key])]
    if different:
        raise RuntimeError(f'{", ".join(different)} differ from the ones saved in {path}')


def simulate(run: dict, grid: dict, folder: Path) -> dict:
    """Do one run and return its line for runs.jsonl."""
    begin = time.monotonic()
    runner = VQERunner(
        grid['molecule_file'],
        grid['basis'],
        freeze_core=grid['freeze_core'],
        geometry_scale=run['scale'],
        optimizer=grid['optimizer'],
        max_steps=grid['max_steps'],
        max_evaluations=grid['max_evaluations'],
        ansatz_type=run['ansatz'],
        ansatz_reps=run['reps'],
        init_strategy=run['start'],
        init_sigma=run['sigma'],
        seed=run['seed'],
        default_shots=None,
    )

    molecules = runner.load_molecules()
    unscaled = molecules[runner.molecule_names.index(run['molecule'])]
    molecule = scale_geometry(unscaled, run['scale'])
    integrals, hf_data = runner.provide_hamiltonian(molecule)
    file = folder / 'integrals' / f'{run["molecule"]}_{run["scale"]}.npz'
    check_integrals(file, integrals, hf_data)

    # scipy stops by the largest entry of the gradient, but the solver keeps only its length
    objective = VQESolver._fast_path_objective
    largest = {}

    def watched(solver, params, *circuit):
        energy, gradient = objective(solver, params, *circuit)
        largest[solver._x_key(params)] = float(np.abs(gradient).max())
        return energy, gradient

    with (
        patch.object(VQESolver, '_fast_path_objective', watched),
        # use the integrals that were checked
        patch.object(runner, 'provide_hamiltonian', return_value=(integrals, hf_data)),
    ):
        output = runner.run_vqe(molecule, runner.backend_config)

    if output.state_energy is None:
        raise RuntimeError('no final energy')
    if output.exact_energy is None:
        raise RuntimeError('no exact energy')

    result = output.result
    steps = result.step_list
    offset = float(result.energy_offset)
    evaluated_at = [row.wall_time for row in result.iteration_list]
    outcome = judge(output.state_energy, output.hf_reference_energy, output.exact_energy)

    with (folder / 'angles' / f'{name(run)}.npz').open('wb') as f:
        angles = np.array([step.parameters for step in steps])
        # the outcome belongs to the lowest evaluation, which need not be the last step
        np.savez_compressed(f, angles=angles, final=result.optimal_parameters)
        f.flush()
        os.fsync(f.fileno())

    return {
        **run,
        'basis': grid['basis'],
        'qubits': result.initial_data.num_qubits,
        'active_electrons': int(sum(hf_data.num_particles)),
        'parameters': result.initial_data.num_parameters,
        'hf': output.hf_reference_energy,
        'mp2': output.mp2_energy,
        'exact': output.exact_energy,
        'nuclear': result.nuclear_repulsion_energy,
        'core': result.core_energy,
        'final': output.state_energy,
        'outcome': outcome.outcome_class,
        'below_exact': outcome.variational_violation,
        'fcr': outcome.fcr,
        'electrons': output.n_particles_expect,
        'wrong_number': output.sector_drift,
        'stop': result.stop_reason,
        'message': result.optimizer_message,
        'steps': result.nit,
        'evaluations': result.nfev,
        'seconds': round(time.monotonic() - begin, 1),
        'energy_per_step': [float(step.result) + offset for step in steps],
        'gradient_per_step': [float(step.grad_norm) for step in steps],
        'largest_gradient_per_step': [largest[VQESolver._x_key(s.parameters)] for s in steps],
        'evaluations_per_step': [bisect_right(evaluated_at, step.wall_time) for step in steps],
    }


def attempt(run: dict, grid: dict, folder: Path) -> dict:
    """One failed run must not stop the others."""
    try:
        return simulate(run, grid, folder)
    except Exception as error:
        message = f'{type(error).__name__}: {error}'
        return {**run, 'error': message, 'traceback': traceback.format_exc()}


def describe(grid: dict, commit: str) -> dict:
    """What has to stay the same for a seed to give the same run again."""
    cpuinfo = Path('/proc/cpuinfo')
    lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
    models = [line.split(': ', 1)[1] for line in lines if line.startswith('model name')]
    options, _ = get_optimizer_configuration(
        grid['optimizer'], max_steps=grid['max_steps'], max_evaluations=grid['max_evaluations']
    )

    return {
        'quantum_pipeline': __version__,
        'commit': commit,
        'lock_sha256': hashlib.sha256(Path('pdm.lock').read_bytes()).hexdigest(),
        'python': platform.python_version(),
        'processor': models[0] if models else platform.machine(),
        'threads_per_run': 1,
        'optimizer_options': options,
        'packages': {d.name: d.version for d in sorted(distributions(), key=lambda d: d.name)},
        'grid': grid,
        'molecules': json.loads(Path(grid['molecule_file']).read_text()),
    }


def check_environment(path: Path, environment: dict) -> None:
    if not path.exists():
        # a kill must not leave half a file
        unfinished = path.with_suffix('.tmp')
        unfinished.write_text(json.dumps(environment, indent=2) + '\n')
        unfinished.replace(path)
        return

    before = json.loads(path.read_text())
    changed = [key for key in environment if before.get(key) != environment[key]]
    if changed:
        raise SystemExit(
            f'{path.parent} was made with another {", ".join(changed)}; use a new folder'
        )


def finished_runs(path: Path) -> set[str]:
    """Names of the finished runs. Removes a last line that a kill cut short."""
    data = path.read_bytes() if path.exists() else b''
    complete = data.rfind(b'\n') + 1
    if complete < len(data):
        os.truncate(path, complete)

    return {name(json.loads(line)) for line in data[:complete].splitlines()}


def run_all(runs: list[dict], total: int, grid: dict, folder: Path, jobs: int) -> None:
    done = total - len(runs)
    begin = time.monotonic()
    # a new interpreter, because the libraries read the number of threads when they load
    pool = ProcessPoolExecutor(
        jobs,
        mp_context=multiprocessing.get_context('spawn'),
        initializer=logging.disable,
        initargs=(logging.INFO,),
    )

    with (
        patch.dict(os.environ, ONE_THREAD),
        (folder / 'runs.jsonl').open('a') as good,
        (folder / 'errors.jsonl').open('w') as bad,
    ):
        try:
            futures = [pool.submit(attempt, run, grid, folder) for run in runs]
            for count, future in enumerate(as_completed(futures), 1):
                row = {**future.result(), 'jobs': jobs}
                file = bad if 'error' in row else good
                file.write(json.dumps(row) + '\n')
                file.flush()
                os.fsync(file.fileno())

                left = (time.monotonic() - begin) / count * (len(runs) - count) / 3600
                ending = row.get('error') or row['outcome'] or 'below exact'
                print(
                    f'{done + count}/{total}  {left:.1f} h left  {name(row)}  {ending}', flush=True
                )
        finally:
            pool.shutdown(cancel_futures=True)


def summarise(folder: Path, total: int) -> int:
    """Print how the finished runs ended and return how many are missing."""
    rows = [json.loads(line) for line in (folder / 'runs.jsonl').read_text().splitlines()]
    arms: dict[tuple, Counter] = {}
    for row in rows:
        arm = (row['ansatz'], row['reps'], row['start'], row['sigma'])
        arms.setdefault(arm, Counter())[row['outcome'] or 'below exact'] += 1

    print()
    for (ansatz, reps, start, sigma), endings in arms.items():
        listed = ', '.join(f'{count} {ending}' for ending, count in endings.most_common())
        print(f'{ansatz}, {reps} repetitions, {start} {"" if sigma is None else sigma}: {listed}')

    missing = total - len(rows)
    print(f'{len(rows)} of {total} runs finished' + (', see errors.jsonl' if missing else ''))
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--grid', type=Path, default=Path('data/grid.json'))
    parser.add_argument('--output', type=Path, required=True, help='folder of the data set')
    parser.add_argument('--commit', required=True, help='git describe --tags --long --dirty')
    parser.add_argument('--jobs', type=int, default=6, help='runs at the same time')
    args = parser.parse_args()

    grid = json.loads(args.grid.read_text())
    runs = plan(grid)
    for part in ('angles', 'integrals'):
        (args.output / part).mkdir(parents=True, exist_ok=True)

    with (args.output / '.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'{args.output} is in use by another start') from None

        check_environment(args.output / 'environment.json', describe(grid, args.commit))
        finished = finished_runs(args.output / 'runs.jsonl')
        run_all(
            [r for r in runs if name(r) not in finished], len(runs), grid, args.output, args.jobs
        )
        missing = summarise(args.output, len(runs))

    raise SystemExit(1 if missing else 0)


if __name__ == '__main__':
    main()
