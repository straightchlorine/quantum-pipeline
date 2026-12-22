"""Step rows, per-row clocks and gradient norms, stop reasons and step callbacks.

Real `VQESolver` on H2/sto-3g (one SCF for the module) for the end-to-end cases. The unit cases
drive `_on_step`, `_record_step` and `_run_optimization` directly with a faked estimator or a
patched `minimize`, so they need no backend.
"""

import logging
import time
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.drivers.pyscfd.pyscfdriver import PySCFDriver
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from scipy.optimize import OptimizeResult, minimize, rosen, rosen_der

from quantum_pipeline.circuits import HFData
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.solvers.vqe_solver import VQESolver
from quantum_pipeline.structures.vqe_observation import (
    ITERATION_KIND_EVALUATION,
    ITERATION_KIND_STEP,
    STOP_REASON_CALLBACK_STOP,
    STOP_REASON_CONVERGED,
    STOP_REASON_MAX_EVALUATIONS,
    STOP_REASON_MAX_STEPS,
    STOP_REASON_OPTIMIZER_STOPPED,
    VQEProcess,
)

H2_STO3G = MoleculeInfo(symbols=['H', 'H'], coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.7414)])
H2_FCI_TOTAL = -1.1372702
# Seed-4 L-BFGS-B cell, printed once on scipy 1.18.1. Electronic energy and total (plus the
# 0.7137539936876182 Ha nuclear repulsion); the step and evaluation counts are host-specific.
H2_SEED4_ELECTRONIC = -1.851024168348522
H2_SEED4_TOTAL = -1.137270174660904


def _backend_config(simulation_method: str = 'statevector', min_num_qubits: int | None = 4):
    return BackendConfig(
        local=True,
        gpu=False,
        optimization_level=1,
        min_num_qubits=min_num_qubits,
        filters=None,
        simulation_method=simulation_method,
        gpu_opts=None,
        noise=None,
    )


@pytest.fixture(scope='module')
def h2_cell():
    problem = PySCFDriver.from_molecule(H2_STO3G, basis='sto3g').run()
    mapper = JordanWignerMapper()
    return {
        'qubit_op': mapper.map(problem.second_q_ops()[0]),
        'hf_data': HFData(
            num_particles=problem.num_particles,
            num_spatial_orbitals=problem.num_spatial_orbitals,
            reference_energy=problem.reference_energy,
            nuclear_repulsion_energy=problem.nuclear_repulsion_energy,
        ),
    }


def _h2_solver(h2_cell, **overrides: Any) -> VQESolver:
    """H2/sto-3g, 4 qubits, 32 parameters, exact expectation values, seed 4 (the cheapest seed
    that escapes the Hartree-Fock trap, see test_fast_path.py)."""
    kwargs: dict[str, Any] = {
        'qubit_op': h2_cell['qubit_op'],
        'backend_config': _backend_config(),
        'max_steps': 300,
        'max_evaluations': 30000,
        'optimizer': 'L-BFGS-B',
        'ansatz_reps': 3,
        'default_shots': None,
        'optimization_level': 1,
        'seed': 4,
        'hf_data': h2_cell['hf_data'],
    }
    kwargs.update(overrides)
    return VQESolver(**kwargs)


@pytest.fixture(scope='module')
def h2_converged(h2_cell):
    """One converged analytic L-BFGS-B run (1-2 s), read by several tests."""
    return _h2_solver(h2_cell).solve()


def _mock_solver(max_steps: int = 300, max_evaluations: int = 20000, **extra: Any) -> VQESolver:
    """No backend: only the estimator is faked at the call sites, so compute_energy,
    _record_step, _append_step_row and _on_step run their real bodies."""
    return VQESolver(
        qubit_op=SparsePauliOp.from_list([('IIII', 0.1), ('IIXI', 0.2), ('XIXI', 0.3)]),
        backend_config=_backend_config('mock_backend'),
        max_steps=max_steps,
        max_evaluations=max_evaluations,
        optimizer='L-BFGS-B',
        ansatz_reps=2,
        **extra,
    )


def _estimator(*energies: float, std: float = 0.01) -> MagicMock:
    """Estimator stub returning the given energies in order, every std pinned at `std`."""
    estimator = MagicMock()
    batches = []
    for energy in energies:
        primitive_result = MagicMock()
        primitive_result.data.evs = [np.float64(energy)]
        primitive_result.data.stds = [np.float64(std)]
        batches.append([primitive_result])
    estimator.run.return_value.result.side_effect = batches
    return estimator


def _stop_after(n_steps: int):
    """A step callback that raises StopIteration once it has seen `n_steps` step rows."""
    seen: list[VQEProcess] = []

    def callback(row: VQEProcess) -> None:
        seen.append(row)
        if len(seen) >= n_steps:
            raise StopIteration

    callback.seen = seen  # type: ignore[attr-defined]
    return callback


class TestStepRows:
    def test_step_zero_is_x0(self) -> None:
        """x0 gets a step row even though scipy's callback never fires for it."""
        solver = _mock_solver()
        x0 = np.array([0.1, 0.2, 0.3])
        solver._x0 = x0
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x0, MagicMock(), MagicMock(), _estimator(-1.25))

        assert [row.iteration for row in solver.step_process] == [0]
        # The x0 row reuses the first evaluation instead of paying for a second one.
        assert solver.step_process[0].result == solver.vqe_process[0].result
        np.testing.assert_array_equal(solver.step_process[0].parameters, x0)

    def test_no_step_zero_when_first_evaluation_is_not_x0(self) -> None:
        solver = _mock_solver()
        solver._x0 = np.zeros(3)

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(np.ones(3), MagicMock(), MagicMock(), _estimator(-1.25))

        assert solver.step_process == []

    def test_wall_time_is_monotone_non_decreasing(self) -> None:
        solver = _mock_solver()
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            for k in range(1, 4):
                solver._on_step(OptimizeResult(x=np.full(2, float(k)), fun=-1.0 - k))

        times = [row.wall_time for row in solver.step_process]
        assert all(t is not None for t in times)
        assert times == sorted(times)
        # Cumulative since minimize() started, so the first row is near zero, not near epoch.
        assert times[0] < 1.0

    def test_step_energy_deltas_reference_the_previous_step(self) -> None:
        solver = _mock_solver()
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            for x, fun in ((0.0, -1.0), (1.0, -1.4), (2.0, -1.3)):
                solver._on_step(OptimizeResult(x=np.full(2, x), fun=fun))

        rows = solver.step_process
        assert rows[0].energy_delta is None
        assert rows[0].parameter_delta_norm is None
        assert rows[1].energy_delta == pytest.approx(-0.4)
        assert rows[2].energy_delta == pytest.approx(0.1)
        assert rows[1].parameter_delta_norm == pytest.approx(np.sqrt(2.0))
        # The cumulative minimum never rises, even across a step that does.
        assert [row.cumulative_min_energy for row in rows] == pytest.approx([-1.0, -1.4, -1.4])

    def test_on_step_receives_an_optimize_result_from_scipy(self) -> None:
        """Goes through scipy's real callback dispatch, which direct _on_step calls skip.

        scipy passes an OptimizeResult only when the parameter is named exactly
        intermediate_result; under any other name it passes a bare array and the energy
        silently falls back.
        """
        solver = _mock_solver()
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            minimize(
                rosen,
                np.zeros(4),
                jac=rosen_der,
                method='L-BFGS-B',
                callback=solver._on_step,
                options={'maxiter': 3},
            )

        assert solver.step_process
        for row in solver.step_process:
            # vqe_process is empty, so the bare-array fallback would have written nan here.
            # _append_step_row copies params at callback time; scipy reuses one live array.
            assert row.result == pytest.approx(rosen(row.parameters))

    def test_step_std_is_the_std_of_the_evaluation_at_that_x(self) -> None:
        """A step row is read from the evaluation at its own x, not from the latest evaluation:
        on a sampled run the two differ, and 38 of 56 COBYLA rows used to carry the wrong one."""
        solver = _mock_solver()
        x_step, x_probe = np.array([0.1, 0.2]), np.array([0.3, 0.4])

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x_step, MagicMock(), MagicMock(), _estimator(-1.25, std=0.5))
            solver.compute_energy(x_probe, MagicMock(), MagicMock(), _estimator(-1.1, std=0.1))
            solver._on_step(OptimizeResult(x=x_step.copy(), fun=-1.25))

        assert solver.step_process[-1].std == pytest.approx(0.5)

    def test_step_zero_std_is_the_first_evaluations(self) -> None:
        solver = _mock_solver()
        x0 = np.array([0.1, 0.2])
        solver._x0 = x0

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x0, MagicMock(), MagicMock(), _estimator(-1.25, std=0.5))

        assert solver.step_process[0].std == pytest.approx(0.5)

    def test_bare_array_at_an_unseen_point_is_nan_not_a_wrong_energy(self) -> None:
        solver = _mock_solver()

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(np.zeros(2), MagicMock(), MagicMock(), _estimator(-1.25))
            solver._on_step(np.ones(2))

        assert np.isnan(solver.step_process[-1].result)


class TestGradNorm:
    def test_step_takes_grad_norm_only_from_an_evaluation_at_the_same_point(self) -> None:
        solver = _mock_solver()
        solver._minimize_t0 = time.perf_counter()
        last_x = np.array([0.5, 0.5])

        with patch.object(solver.logger, 'debug'):
            solver._record_step(
                last_x, np.float64(-1.0), np.float64(0.0), grad_norm=np.float64(0.25)
            )
            solver._on_step(OptimizeResult(x=last_x.copy(), fun=-1.0))
            solver._on_step(OptimizeResult(x=np.array([0.6, 0.5]), fun=-1.1))

        assert solver.step_process[0].grad_norm == 0.25
        # A point no recent evaluation sits at: no gradient is invented for it.
        assert solver.step_process[1].grad_norm is None

    def test_analytic_run_carries_grad_norm_on_both_row_kinds(self, h2_converged) -> None:
        assert all(row.grad_norm is not None for row in h2_converged.iteration_list)
        assert all(row.grad_norm is not None for row in h2_converged.step_list)
        assert all(
            np.isfinite(row.grad_norm) and row.grad_norm >= 0 for row in h2_converged.step_list
        )
        # A converged L-BFGS-B run ends at a stationary point.
        assert h2_converged.step_list[-1].grad_norm < h2_converged.step_list[0].grad_norm

    def test_step_zero_grad_norm_is_the_first_evaluations(self, h2_converged) -> None:
        assert h2_converged.step_list[0].grad_norm == h2_converged.iteration_list[0].grad_norm

    def test_non_gradient_optimiser_has_no_grad_norm(self, h2_cell) -> None:
        """Nelder-Mead on the exact Aer estimator: no gradient exists, so no row invents one."""
        result = _h2_solver(h2_cell, optimizer='Nelder-Mead', max_steps=6).solve()

        assert len(result.step_list) > 1
        assert all(row.grad_norm is None for row in result.iteration_list)
        assert all(row.grad_norm is None for row in result.step_list)


class TestResultShape:
    def test_step_zero_matches_the_first_evaluation(self, h2_converged) -> None:
        first_eval, step_zero = h2_converged.iteration_list[0], h2_converged.step_list[0]

        assert step_zero.iteration == 0
        assert step_zero.result == first_eval.result
        np.testing.assert_array_equal(step_zero.parameters, first_eval.parameters)
        np.testing.assert_array_equal(
            step_zero.parameters, h2_converged.initial_data.initial_parameters
        )

    def test_wall_time_is_monotone_on_a_real_run(self, h2_converged) -> None:
        for rows in (h2_converged.iteration_list, h2_converged.step_list):
            times = [row.wall_time for row in rows]
            assert all(t is not None for t in times)
            assert times == sorted(times)
            assert times[-1] <= float(h2_converged.minimization_time)

    def test_step_rows_stay_out_of_iteration_list(self, h2_converged) -> None:
        """Airflow dedupes iteration_list on iteration_step, so a step row there would collide
        with the evaluation row of the same index."""
        evals, steps = h2_converged.iteration_list, h2_converged.step_list

        assert {row.iteration_kind for row in evals} == {ITERATION_KIND_EVALUATION}
        assert {row.iteration_kind for row in steps} == {ITERATION_KIND_STEP}
        assert [row.iteration for row in evals] == list(range(1, h2_converged.nfev + 1))
        assert not any(a is b for a in evals for b in steps)

    def test_converged_run_is_not_a_budget_hit(self, h2_converged) -> None:
        assert h2_converged.success is True
        assert h2_converged.budget_hit is False
        assert h2_converged.stop_reason == STOP_REASON_CONVERGED
        # The optimiser's own text is kept apart from the package's reason.
        assert isinstance(h2_converged.optimizer_message, str)
        assert h2_converged.optimizer_message
        assert h2_converged.total_energy == pytest.approx(H2_FCI_TOTAL, abs=1e-6)
        assert len(h2_converged.step_list) == h2_converged.nit + 1

    def test_step_budget_is_a_budget_hit(self, h2_cell) -> None:
        result = _h2_solver(h2_cell, max_steps=5).solve()

        assert result.nit == 5
        assert len(result.step_list) == 6
        assert result.success is False
        assert result.budget_hit is True
        assert result.stop_reason == STOP_REASON_MAX_STEPS

    def test_solve_resets_step_rows(self, h2_cell) -> None:
        solver = _h2_solver(h2_cell, max_steps=3)
        first = solver.solve()
        second = solver.solve()

        assert len(first.step_list) == len(second.step_list) == 4
        assert [row.iteration for row in second.step_list] == [0, 1, 2, 3]


GRADIENT_OPTIMISERS = ['L-BFGS-B', 'SLSQP', 'trust-constr', 'BFGS', 'CG', 'TNC', 'Newton-CG']


class TestCountsAndStepLimit:
    """nfev and nit mean the same for every optimiser, and the step limit counts steps."""

    @pytest.mark.parametrize('optimizer', GRADIENT_OPTIMISERS)
    def test_the_step_limit_ends_the_run_after_that_many_steps(self, h2_cell, optimizer) -> None:
        result = _h2_solver(h2_cell, ansatz_reps=1, optimizer=optimizer, max_steps=4).solve()

        assert result.nit == 4
        assert len(result.step_list) == 5
        assert result.nfev == len(result.iteration_list)
        assert result.success is False
        assert result.budget_hit is True
        assert result.stop_reason == STOP_REASON_MAX_STEPS

    def test_nelder_mead_records_every_step_it_was_given(self, h2_cell) -> None:
        result = _h2_solver(h2_cell, ansatz_reps=1, optimizer='Nelder-Mead', max_steps=4).solve()

        assert result.nit == 4
        assert len(result.step_list) == 5
        assert result.nfev == len(result.iteration_list)
        assert result.stop_reason == STOP_REASON_MAX_STEPS

    def test_cobyla_limit_counts_calls_and_is_still_a_step_limit_hit(self, h2_cell) -> None:
        """COBYLA's maxiter caps objective calls, and it needs num_parameters + 2 = 18 of them
        (scipy warns below that), so 20 calls leave it two past its starting simplex."""
        result = _h2_solver(h2_cell, ansatz_reps=1, optimizer='COBYLA', max_steps=20).solve()

        assert result.nfev == len(result.iteration_list) == 20
        assert result.nit == len(result.step_list) - 1
        assert result.stop_reason == STOP_REASON_MAX_STEPS
        assert result.budget_hit is True

    def test_newton_cg_nfev_counts_the_gradient_calls_scipy_leaves_out(self, h2_cell) -> None:
        result = _h2_solver(h2_cell, ansatz_reps=1, optimizer='Newton-CG', max_steps=3).solve()

        assert result.nfev == len(result.iteration_list)
        assert result.nfev > result.nit

    def test_tnc_step_limit_is_not_an_evaluation_cap(self, h2_cell) -> None:
        """Called from Python with no evaluation limit, max_steps must not become maxfun."""
        result = _h2_solver(
            h2_cell, ansatz_reps=1, optimizer='TNC', max_steps=3, max_evaluations=None
        ).solve()

        assert result.nit == 3
        assert result.stop_reason == STOP_REASON_MAX_STEPS
        assert result.nfev > 3

    def test_an_evaluation_limit_names_the_evaluations_whoever_stopped_the_run(
        self, h2_cell
    ) -> None:
        """TNC and L-BFGS-B stop at their own maxfun; the package's guard stops the others."""
        for optimizer in ('TNC', 'L-BFGS-B', 'BFGS'):
            result = _h2_solver(
                h2_cell, ansatz_reps=1, optimizer=optimizer, max_evaluations=17
            ).solve()

            assert result.stop_reason == STOP_REASON_MAX_EVALUATIONS, optimizer
            assert result.budget_hit is True, optimizer
            assert result.success is False, optimizer
            assert result.nfev == len(result.iteration_list) <= 17, optimizer


class TestStepCallbacks:
    def test_callbacks_see_every_step_row_after_x0(self, h2_cell) -> None:
        seen: list[VQEProcess] = []
        result = _h2_solver(h2_cell, max_steps=4, step_callbacks=[seen.append]).solve()

        assert [row.iteration for row in seen] == [1, 2, 3, 4]
        assert all(row is listed for row, listed in zip(seen, result.step_list[1:], strict=True))

    def test_stop_iteration_ends_the_run_after_three_steps(self, h2_cell) -> None:
        callback = _stop_after(3)
        result = _h2_solver(h2_cell, step_callbacks=[callback]).solve()

        assert [row.iteration for row in result.step_list] == [0, 1, 2, 3]
        assert result.stop_reason == STOP_REASON_CALLBACK_STOP
        assert result.success is False
        assert result.budget_hit is False
        assert len(callback.seen) == 3

    def test_stop_iteration_at_the_step_cap_is_still_not_a_budget_hit(self, h2_cell) -> None:
        result = _h2_solver(h2_cell, max_steps=3, step_callbacks=[_stop_after(3)]).solve()

        assert result.stop_reason == STOP_REASON_CALLBACK_STOP
        assert result.budget_hit is False

    def test_tnc_stop_iteration_escapes_minimize_and_is_caught(self, h2_cell) -> None:
        """scipy lets StopIteration escape TNC; the solver builds the result from the best state."""
        callback = _stop_after(3)
        result = _h2_solver(h2_cell, optimizer='TNC', step_callbacks=[callback]).solve()

        assert [row.iteration for row in result.step_list] == [0, 1, 2, 3]
        assert result.stop_reason == STOP_REASON_CALLBACK_STOP
        assert result.success is False
        assert result.budget_hit is False
        assert result.nit == 3
        assert result.nfev == len(result.iteration_list)
        assert result.minimum == min(row.result for row in result.iteration_list)

    def test_a_stray_stop_iteration_is_not_swallowed(self, h2_cell) -> None:
        solver = _h2_solver(h2_cell)
        with (
            patch('quantum_pipeline.solvers.vqe_solver.minimize', side_effect=StopIteration),
            pytest.raises(StopIteration),
        ):
            solver.solve()

    def test_stop_request_does_not_leak_into_the_next_solve(self, h2_cell) -> None:
        solver = _h2_solver(h2_cell, max_steps=6, step_callbacks=[_stop_after(2)])
        solver.solve()
        solver.step_callbacks = []
        result = solver.solve()

        assert result.stop_reason == STOP_REASON_MAX_STEPS
        assert result.budget_hit is True


class TestOutcomeLog:
    @pytest.mark.parametrize(
        ('options', 'headline', 'reason'),
        [
            ({'max_steps': 3}, 'VQE completed', STOP_REASON_MAX_STEPS),
            (
                {'max_steps': 300, 'max_evaluations': 4},
                'Hard evaluation limit reached',
                STOP_REASON_MAX_EVALUATIONS,
            ),
            (
                {'optimizer': 'TNC', 'max_steps': 2},
                'Step budget reached',
                STOP_REASON_MAX_STEPS,
            ),
        ],
    )
    def test_energies_are_one_per_line_and_the_stop_reason_is_debug(
        self, h2_cell, caplog, options, headline, reason
    ) -> None:
        solver = _h2_solver(h2_cell, ansatz_reps=1, **options)

        with caplog.at_level(logging.DEBUG, logger=solver.logger.name):
            result = solver.solve()

        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        start = next(i for i, (_, text) in enumerate(records) if text.startswith(headline))
        repulsion = float(result.nuclear_repulsion_energy)
        total = float(result.minimum) + repulsion

        assert records[start][1].endswith(':')
        assert records[start + 1 : start + 5] == [
            (
                logging.INFO,
                f'  Best energy: {result.minimum:.8f} Ha (evaluation {result.minimum_evaluation})',
            ),
            (logging.INFO, f'  Total energy (electronic + nuclear repulsion): {total:.8f} Ha'),
            (logging.INFO, f'  Nuclear repulsion: {repulsion:.8f} Ha'),
            (logging.DEBUG, f'  Stop reason: {reason}'),
        ]
        if result.optimizer_message is not None:
            assert records[start + 5] == (
                logging.DEBUG,
                f'  Optimiser message: {result.optimizer_message}',
            )


class TestStopReason:
    def test_evaluation_limit_result_fills_nfev_nit_and_stop_reason(self) -> None:
        solver = _mock_solver(max_steps=300, max_evaluations=4)
        solver.init_data = MagicMock()
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            for k in range(1, 5):
                solver.compute_energy(
                    np.full(2, float(k)), MagicMock(), MagicMock(), _estimator(-1.0 - 0.1 * k)
                )
            solver._on_step(OptimizeResult(x=np.full(2, 4.0), fun=-1.4))

        result = solver._build_result(STOP_REASON_MAX_EVALUATIONS, False, 1.0)

        assert result.stop_reason == STOP_REASON_MAX_EVALUATIONS
        assert result.nfev == 4  # current_evaluation - 1: four completed objective calls
        assert result.nit == 1
        assert result.success is False
        assert result.budget_hit is True
        assert result.optimizer_message is None  # scipy never returned
        assert len(result.step_list) == 1

    def test_the_minimum_names_the_evaluation_that_gave_it(self) -> None:
        """The best evaluation can be a probe after the last step, so the index is recorded."""
        solver = _mock_solver()
        solver.init_data = MagicMock()
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            for k, energy in enumerate((-1.0, -1.2, -1.5, -1.1), start=1):
                solver.compute_energy(
                    np.full(2, float(k)), MagicMock(), MagicMock(), _estimator(energy)
                )
            solver._on_step(OptimizeResult(x=np.full(2, 2.0), fun=-1.2))

        result = solver._build_result(STOP_REASON_MAX_EVALUATIONS, False, 1.0)

        assert result.minimum == pytest.approx(-1.5)
        assert result.minimum_evaluation == 3
        assert result.iteration_list[2].result == result.minimum
        # No step row reaches it: the step list ends at the energy of evaluation 2.
        assert min(row.result for row in result.step_list) > result.minimum

    def test_equal_minima_name_the_first_evaluation(self) -> None:
        solver = _mock_solver()
        solver.init_data = MagicMock()

        with patch.object(solver.logger, 'debug'):
            for k, energy in enumerate((-1.0, -1.5, -1.5), start=1):
                solver.compute_energy(
                    np.full(2, float(k)), MagicMock(), MagicMock(), _estimator(energy)
                )

        result = solver._build_result(STOP_REASON_MAX_EVALUATIONS, False, 1.0)

        assert result.minimum_evaluation == 2

    @pytest.mark.parametrize(
        ('success', 'steps', 'evaluations', 'expected'),
        [
            pytest.param(True, 3, 10, STOP_REASON_CONVERGED, id='converged'),
            pytest.param(True, 5, 10, STOP_REASON_CONVERGED, id='converged-on-the-step-cap'),
            pytest.param(False, 5, 10, STOP_REASON_MAX_STEPS, id='step-cap'),
            pytest.param(False, 3, 20, STOP_REASON_MAX_EVALUATIONS, id='evaluation-cap'),
            pytest.param(False, 5, 20, STOP_REASON_MAX_STEPS, id='both-caps-name-the-steps'),
            pytest.param(False, 3, 10, STOP_REASON_OPTIMIZER_STOPPED, id='no-cap-reached'),
        ],
    )
    def test_classification_reads_counters_and_the_success_flag(
        self, success: bool, steps: int, evaluations: int, expected: str
    ) -> None:
        solver = _mock_solver(max_steps=5, max_evaluations=20)
        solver.current_step = steps
        solver.current_evaluation = evaluations + 1

        assert solver._classify_stop(success, 5, 20) == expected

    def test_no_cap_is_never_reached(self) -> None:
        solver = _mock_solver()
        solver.current_step = 10**6
        solver.current_evaluation = 10**6

        assert solver._classify_stop(False, None, None) == STOP_REASON_OPTIMIZER_STOPPED

    def test_cobyla_limit_counts_objective_calls(self) -> None:
        """COBYLA's maxiter is a call count, so the evaluations are compared, not the steps."""
        solver = _mock_solver()
        solver.optimizer = 'COBYLA'
        solver.current_step = 2
        solver.current_evaluation = 11

        assert solver._classify_stop(False, 10, None) == STOP_REASON_MAX_STEPS

    def test_a_requested_stop_wins_over_the_success_flag(self) -> None:
        solver = _mock_solver()
        solver._stop_requested = True

        assert solver._classify_stop(True, None, None) == STOP_REASON_CALLBACK_STOP
        solver._budget_stop = True
        assert solver._classify_stop(True, None, None) == STOP_REASON_MAX_STEPS

    @pytest.mark.parametrize('success', [True, False])
    def test_a_callback_stop_is_never_a_success(self, h2_cell, success: bool) -> None:
        """Optimisers that absorb StopIteration may still report success=True."""
        solver = _h2_solver(h2_cell, ansatz_reps=1, step_callbacks=[_stop_after(2)])
        real_minimize = minimize

        def minimize_reporting(*args: Any, **kwargs: Any) -> OptimizeResult:
            res = real_minimize(*args, **kwargs)
            res.success = success
            return res

        with patch('quantum_pipeline.solvers.vqe_solver.minimize', side_effect=minimize_reporting):
            result = solver.solve()

        assert result.success is False
        assert result.stop_reason == STOP_REASON_CALLBACK_STOP
        assert result.budget_hit is False

    def test_the_optimizer_message_is_kept_apart_from_the_stop_reason(self) -> None:
        solver = _mock_solver(max_steps=5, max_evaluations=20)
        solver.init_data = MagicMock()
        solver.current_step = 5
        solver.current_evaluation = 11
        res = OptimizeResult(x=np.zeros(2), fun=-1.0, success=False, message='STOP: reworded')

        result = solver._build_result(STOP_REASON_MAX_STEPS, False, 1.0, res)

        assert result.stop_reason == STOP_REASON_MAX_STEPS
        assert result.optimizer_message == 'STOP: reworded'


class TestTncStepBudget:
    """scipy's TNC has no maxiter, so the solver enforces max_steps from the step callback."""

    def test_cap_raises_a_budget_stop_at_the_capth_step(self) -> None:
        solver = _mock_solver(max_steps=2)
        solver.optimizer = 'TNC'
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            solver._on_step(np.array([0.1, 0.2]))
            with pytest.raises(StopIteration):
                solver._on_step(np.array([0.3, 0.4]))

        assert solver.current_step == 2
        assert solver._budget_stop is True
        assert solver._stop_requested is True

    def test_other_optimisers_are_not_capped_by_the_callback(self) -> None:
        """scipy enforces maxiter for them; the callback must not stop a run early."""
        solver = _mock_solver(max_steps=2)
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            for k in range(1, 5):
                solver._on_step(OptimizeResult(x=np.full(2, float(k)), fun=-float(k)))

        assert solver.current_step == 4
        assert solver._stop_requested is False

    def test_no_step_budget_no_cap(self) -> None:
        solver = _mock_solver(max_steps=None, convergence_threshold=1e-6)
        solver.optimizer = 'TNC'
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            for k in range(1, 5):
                solver._on_step(np.full(2, float(k)))

        assert solver._stop_requested is False

    def test_tnc_run_ends_at_max_steps_as_a_budget_hit(self, h2_cell) -> None:
        result = _h2_solver(h2_cell, optimizer='TNC', max_steps=3).solve()

        assert [row.iteration for row in result.step_list] == [0, 1, 2, 3]
        assert result.nit == 3
        assert result.success is False
        assert result.budget_hit is True
        assert result.stop_reason == STOP_REASON_MAX_STEPS
        assert result.nfev == len(result.iteration_list)
        assert result.minimum == min(row.result for row in result.iteration_list)

    def test_a_callback_stop_at_the_cap_wins_over_the_budget(self, h2_cell) -> None:
        result = _h2_solver(
            h2_cell, optimizer='TNC', max_steps=3, step_callbacks=[_stop_after(3)]
        ).solve()

        assert result.stop_reason == STOP_REASON_CALLBACK_STOP
        assert result.budget_hit is False

    def test_budget_stop_does_not_leak_into_the_next_solve(self, h2_cell) -> None:
        solver = _h2_solver(h2_cell, optimizer='TNC', max_steps=2)
        solver.solve()
        solver.max_steps = 3
        second = solver.solve()

        assert second.nit == 3
        assert second.stop_reason == STOP_REASON_MAX_STEPS

    def test_the_exact_x_index_is_rebuilt_per_solve(self, h2_cell) -> None:
        """The index is derived from vqe_process, so a second solve() must not keep the first's.

        Left in place, a step row could join to the previous run's evaluation at the same x and
        report an energy this run never computed. The two runs here differ in seed and budget, so
        a leaked key would show up as an extra entry with no matching evaluation row.
        """
        solver = _h2_solver(h2_cell, optimizer='TNC', no_analytic=True, max_steps=2)
        solver.solve()

        solver.seed = 7
        solver.max_steps = 5
        second = solver.solve()

        keys = {row.parameters.tobytes() for row in second.iteration_list}
        assert set(solver._evaluations_by_x) == keys
        assert len(solver._evaluations_by_x) == len(second.iteration_list)


class TestFiniteDifferenceStepRows:
    def test_tnc_finite_difference_step_energies_are_never_nan(self, h2_cell) -> None:
        """Without an analytic gradient the last call before a TNC callback is the probe
        x + h e_n, not x. The energy is read from the row at the step's own x."""
        result = _h2_solver(h2_cell, optimizer='TNC', no_analytic=True, max_steps=3).solve()

        assert [row.iteration for row in result.step_list] == [0, 1, 2, 3]
        by_params = {row.parameters.tobytes(): row.result for row in result.iteration_list}
        for row in result.step_list:
            assert not np.isnan(row.result), row.iteration
            assert row.result == by_params[row.parameters.tobytes()]
        # Finite differences have no gradient to report.
        assert all(row.grad_norm is None for row in result.step_list)
        assert result.nfev > 3 * 32

    def test_bare_array_finds_its_evaluation_behind_the_probes(self) -> None:
        solver = _mock_solver()
        x = np.array([0.1, 0.2])
        probes = [np.array([0.1 + 1e-8, 0.2]), np.array([0.1, 0.2 + 1e-8])]

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x, MagicMock(), MagicMock(), _estimator(-1.25))
            for probe in probes:
                solver.compute_energy(probe, MagicMock(), MagicMock(), _estimator(-1.2))
            solver._on_step(x.copy())

        assert solver.step_process[-1].result == -1.25

    def test_a_match_older_than_num_parameters_plus_two_rows_is_still_found(self) -> None:
        """The lookup is an index over the whole series, not a window over recent rows.

        A finite-difference inner CG phase evaluates the accepted x long before the callback
        fires: on TNC at 16 parameters the match sat 118 rows back, outside the old
        ``vqe_process[-(num_parameters + 2):]`` window, and the row was recorded as NaN.
        """
        solver = _mock_solver()
        x = np.array([0.1, 0.2])

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x, MagicMock(), MagicMock(), _estimator(-1.25))
            for k in range(1, 5):
                solver.compute_energy(
                    np.full(2, 5.0 + k), MagicMock(), MagicMock(), _estimator(-1.0)
                )
            solver._on_step(x.copy())

        assert solver.step_process[-1].result == -1.25
        # The running minimum carries the matched energy, not a NaN.
        assert solver.step_process[-1].cumulative_min_energy == -1.25


class TestTrustConstrFirstCallback:
    def test_first_callback_at_x0_is_not_a_step(self) -> None:
        solver = _mock_solver()
        solver.optimizer = 'trust-constr'
        x0 = np.array([0.1, 0.2])
        solver._x0 = x0
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x0, MagicMock(), MagicMock(), _estimator(-1.25))
            solver._on_step(OptimizeResult(x=x0.copy(), fun=-1.25))
            assert solver.current_step == 0
            assert [row.iteration for row in solver.step_process] == [0]
            solver._on_step(OptimizeResult(x=np.array([0.3, 0.4]), fun=-1.3))

        assert [row.iteration for row in solver.step_process] == [0, 1]

    def test_a_rejected_first_step_repeats_x0_and_is_recorded(self) -> None:
        """The skipped callback is the first one, whatever its x: the second one is a step even
        when the trust-region step was rejected and x did not move."""
        solver = _mock_solver()
        solver.optimizer = 'trust-constr'
        x0 = np.array([0.1, 0.2])
        solver._x0 = x0
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x0, MagicMock(), MagicMock(), _estimator(-1.25))
            solver._on_step(OptimizeResult(x=x0.copy(), fun=-1.25))
            solver._on_step(OptimizeResult(x=x0.copy(), fun=-1.25))

        assert solver.current_step == 1
        assert [row.iteration for row in solver.step_process] == [0, 1]
        np.testing.assert_array_equal(solver.step_process[1].parameters, x0)

    def test_other_optimisers_keep_a_first_callback_at_x0(self) -> None:
        solver = _mock_solver()
        x0 = np.array([0.1, 0.2])
        solver._x0 = x0
        solver._minimize_t0 = time.perf_counter()

        with patch.object(solver.logger, 'debug'):
            solver._on_step(OptimizeResult(x=x0.copy(), fun=-1.25))

        assert solver.current_step == 1

    def test_scipy_counts_are_logged_once_and_not_stored(self) -> None:
        solver = _mock_solver()
        solver.optimizer = 'trust-constr'
        solver.init_data = MagicMock()
        x0 = np.zeros(2)
        solver._x0 = x0
        solver._minimize_t0 = time.perf_counter()
        res = OptimizeResult(
            x=np.ones(2), fun=-1.3, success=True, nfev=3, nit=2, message='m', maxcv=0.0
        )

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x0, MagicMock(), MagicMock(), _estimator(-1.0))
            solver._on_step(OptimizeResult(x=x0.copy(), fun=-1.0))  # the x0 callback, skipped
            solver._on_step(OptimizeResult(x=np.ones(2), fun=-1.3))

        with (
            patch('quantum_pipeline.solvers.vqe_solver.minimize', return_value=res),
            patch.object(solver.logger, 'info') as info,
        ):
            result = solver._run_optimization(MagicMock(), MagicMock(), MagicMock(), x0)

        # scipy counted the x0 callback as an iteration and made two calls the run never saw.
        assert (result.nfev, result.nit) == (1, 1)
        counted = [call.args[0] for call in info.call_args_list if 'scipy counted' in call.args[0]]
        assert len(counted) == 1
        assert 'nfev=3' in counted[0]
        assert 'nit=2' in counted[0]

    def test_matching_scipy_counts_are_not_logged(self) -> None:
        solver = _mock_solver()
        solver.init_data = MagicMock()
        x0 = np.zeros(2)
        solver._x0 = x0
        solver._minimize_t0 = time.perf_counter()
        res = OptimizeResult(x=x0, fun=-1.0, success=True, nfev=1, nit=0, message='m', maxcv=0.0)

        with patch.object(solver.logger, 'debug'):
            solver.compute_energy(x0, MagicMock(), MagicMock(), _estimator(-1.0))

        with (
            patch('quantum_pipeline.solvers.vqe_solver.minimize', return_value=res),
            patch.object(solver.logger, 'info') as info,
        ):
            solver._run_optimization(MagicMock(), MagicMock(), MagicMock(), x0)

        assert not [c for c in info.call_args_list if 'scipy counted' in c.args[0]]


@pytest.mark.slow
class TestSlowRuns:
    def test_one_step_row_per_callback_plus_x0(self, h2_converged) -> None:
        result = h2_converged
        # nit and nfev are host-specific (BLAS, scipy line search). The structural invariants
        # are exact, the counts get a band.
        # Measured 34 steps and 40 evaluations at seed 4.
        assert 20 <= result.nit <= 110
        assert len(result.step_list) == result.nit + 1
        assert [row.iteration for row in result.step_list] == list(range(result.nit + 1))
        assert result.nit < result.nfev <= 2 * result.nit
        assert result.success is True
        assert result.stop_reason != STOP_REASON_MAX_STEPS
        # Acceptance criterion 4: the energy is the reproducible literal, nit and nfev are not.
        assert float(result.minimum) == pytest.approx(H2_SEED4_ELECTRONIC, abs=1e-9)
        assert float(result.total_energy) == pytest.approx(H2_SEED4_TOTAL, abs=1e-9)

    def test_step_budget_keeps_the_scipy_limit_message_apart(self, h2_cell) -> None:
        """Acceptance criterion 3, the M1 step gate: seed 42 needs 72 steps to converge, so a
        budget of 50 is spent in full (measured 51 step rows, nfev 59)."""
        result = _h2_solver(h2_cell, seed=42, max_steps=50, max_evaluations=5000).solve()

        assert result.nit == 50
        # 50 callback fires plus the x0 row; the M1 threshold is 45.
        assert len(result.step_list) >= 45
        assert len(result.step_list) == 51
        assert result.budget_hit is True
        assert result.success is False
        assert result.stop_reason == STOP_REASON_MAX_STEPS
        assert result.optimizer_message
        assert all(row.wall_time is not None for row in result.step_list)
        # x0 plus about 1.2 per step with an analytic gradient; finite differences would
        # spend about 33 per step here.
        assert 51 <= result.nfev <= 100

    def test_trust_constr_grad_norm_matches_an_evaluation_at_the_same_point(self, h2_cell) -> None:
        """trust-constr's callback x equals the last evaluated x on most steps, not all. A step
        row has a gradient norm only when an evaluation row at identical parameters carries the
        same value; it is never recomputed."""
        result = _h2_solver(h2_cell, optimizer='trust-constr', max_steps=30).solve()

        evaluations = result.iteration_list
        for row in result.step_list:
            if row.grad_norm is None:
                continue
            assert any(
                np.array_equal(ev.parameters, row.parameters) and ev.grad_norm == row.grad_norm
                for ev in evaluations
            ), row.iteration
        assert any(row.grad_norm is not None for row in result.step_list)

    def test_trust_constr_step_k_is_the_kth_move(self, h2_cell, caplog) -> None:
        """trust-constr calls back at x0 itself first; that call is skipped, so row 1 has moved."""
        with caplog.at_level('WARNING'):
            result = _h2_solver(h2_cell, optimizer='trust-constr', max_steps=10).solve()

        assert result.step_list[1].parameter_delta_norm > 0
        assert not np.array_equal(result.step_list[1].parameters, result.step_list[0].parameters)
        # maxiter counts the skipped call, so 10 steps ask scipy for 11; the rows are x0 + 10.
        assert result.nit == 10
        assert len(result.step_list) == 11
        assert 'step rows' not in caplog.text
