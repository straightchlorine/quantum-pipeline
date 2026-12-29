"""What a finished run says about the state it ended in, on real molecules."""

import json
from dataclasses import asdict
from unittest.mock import patch

import pytest
from qiskit.quantum_info import SparsePauliOp

from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.solvers.vqe_solver import VQESolver
from tests.molecules import H2, H3_CATION, LIH


@pytest.fixture
def run(tmp_path, caplog):
    """One molecule from its file to its result, with everything that was logged in caplog."""

    def finished(molecule, **settings):
        path = tmp_path / 'molecule.json'
        path.write_text(json.dumps([asdict(molecule)]))

        defaults = {
            'max_steps': 10,
            'optimizer': 'L-BFGS-B',
            'ansatz_type': 'ExcitationPreserving',
            'ansatz_reps': 1,
            'default_shots': None,
            'seed': 1,
        }

        runner = VQERunner(str(path), **{**defaults, **settings})
        with caplog.at_level('INFO'):
            runner.run()

        return runner.run_results[0]

    return finished


@pytest.mark.parametrize('no_analytic', [False, True], ids=['analytic', 'aer'])
def test_exact_run_ends_in_the_state_it_reports(run, caplog, no_analytic):
    result = run(H2, no_analytic=no_analytic)

    assert result.state_energy == pytest.approx(result.vqe_result.total_energy, abs=1e-9)
    assert result.n_particles_expect == pytest.approx(2, abs=1e-9)
    assert result.sector_drift is False
    assert 'without noise' not in caplog.text


def test_frozen_core_counts_the_electrons_that_are_left(run, caplog):
    result = run(LIH, freeze_core=True, init_strategy='hf', init_sigma=0.01, max_steps=1)

    assert result.state_energy == pytest.approx(result.vqe_result.total_energy, abs=1e-9)
    assert result.n_particles_expect == pytest.approx(2, abs=1e-9)
    # one step from Hartree-Fock
    assert (result.outcome_class, result.variational_violation) == ('hf_trap', False)
    assert result.fcr == pytest.approx(0, abs=0.05)
    assert 'Outcome: hf_trap, ' in caplog.text


def test_run_that_gained_an_electron_is_invalid(run, caplog):
    """H3 has less energy than H3+, and EfficientSU2 may change the number of electrons."""
    result = run(H3_CATION, ansatz_type='EfficientSU2', ansatz_reps=3, seed=4, max_steps=300)

    assert result.n_particles_expect == pytest.approx(3, abs=0.01)
    assert result.sector_drift is True
    assert (result.variational_violation, result.outcome_class) == (True, None)
    assert result.fcr > 1
    assert 'has 3.00 electrons instead of 2' in caplog.text
    assert 'Outcome: invalid' in caplog.text


def test_sampled_run_is_judged_by_its_state_and_not_by_a_lucky_sample(run, caplog):
    """This sample lies below the exact energy, but the state itself is at Hartree-Fock."""
    result = run(
        H2,
        default_shots=50,
        seed=5,
        optimizer='COBYLA',
        init_strategy='hf',
        init_sigma=0.01,
        max_steps=20,
        max_evaluations=1,
    )

    assert result.vqe_result.total_energy < result.exact_energy - 1e-3
    assert (result.outcome_class, result.variational_violation) == ('hf_trap', False)
    assert f'without noise: {result.state_energy:.8f} Ha' in caplog.text


def test_lost_electron_is_noticed_too(run, caplog):
    with patch.object(VQESolver, 'final_state', return_value=(-1.2, 1.0)):
        result = run(H2, max_steps=1)

    assert (result.n_particles_expect, result.sector_drift) == (1.0, True)
    assert 'has 1.00 electrons instead of 2' in caplog.text


def test_failure_does_not_lose_the_run(run, caplog):
    with patch.object(VQESolver, 'final_state', side_effect=MemoryError('too big')):
        result = run(H2, max_steps=1)

    assert result.vqe_result.nit == 1
    assert (result.state_energy, result.sector_drift, result.variational_violation) == (
        None,
        None,
        None,
    )
    assert 'Could not compute the final state: too big' in caplog.text


def test_more_than_20_qubits_are_left_out(caplog):
    solver = VQESolver(SparsePauliOp('Z' * 21), VQERunner.default_backend())

    with caplog.at_level('INFO'):
        fields = VQERunner('x.json')._describe_final_state(solver, None, 2)

    assert fields == {}
    assert 'not computed above 20 qubits' in caplog.text
