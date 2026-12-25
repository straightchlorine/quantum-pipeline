"""VQESolver: start parameters, ansatz, budgets, what scipy is given and what a run records.

The trajectory rows, stop reasons and step callbacks are in test_trajectory_semantics.py, the
analytic path and the choice between the paths in test_fast_path.py."""

import logging
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from qiskit.circuit.library import EfficientSU2
from qiskit.quantum_info import SparsePauliOp, Statevector, state_fidelity
from qiskit_aer import AerSimulator
from scipy.optimize import OptimizeResult

from quantum_pipeline.circuits import HFData, build_hf_initial_state
from quantum_pipeline.configs.constants import (
    COBYLA_DEFAULT_MAXITER,
    LBFGSB_DEFAULT_MAXITER,
    SLSQP_DEFAULT_MAXITER,
)
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.solvers.vqe_solver import MaxFunctionEvalsReachedError, VQESolver
from quantum_pipeline.structures.vqe_observation import (
    STOP_REASON_CONVERGED,
    STOP_REASON_MAX_EVALUATIONS,
    STOP_REASON_MAX_STEPS,
    STOP_REASON_OPTIMIZER_STOPPED,
    VQEProcess,
)

# Lowest eigenvalue -sqrt(1.25), reached by a product state after one rotation
TWO_QUBITS = SparsePauliOp.from_list([('IZ', 1.0), ('IX', 0.5)])

# One electron of each spin in two orbitals, as in H2: qubits 0 and 2 of four are set
H2_LIKE = HFData(num_particles=(1, 1), num_spatial_orbitals=2)


@pytest.fixture
def backend_config():
    return BackendConfig(
        local=True,
        gpu=False,
        optimization_level=1,
        min_num_qubits=None,
        filters=None,
        simulation_method='statevector',
        gpu_opts=None,
        noise=None,
    )


@pytest.fixture
def make_solver(backend_config):
    def make(**overrides):
        kwargs = {
            'qubit_op': TWO_QUBITS,
            'backend_config': backend_config,
            'max_steps': 10,
            'ansatz_reps': 1,
            'default_shots': None,
            'optimization_level': 1,
            'seed': 1,
        }
        if overrides.get('convergence_threshold') is not None:
            del kwargs['max_steps']
        return VQESolver(**{**kwargs, **overrides})

    return make


class TestBudgets:
    def test_step_budget_when_none_is_given(self, backend_config):
        """A step cap next to a threshold would collide inside OptimizerConfig, so the default
        applies only without one."""
        assert VQESolver(TWO_QUBITS, backend_config).max_steps == DEFAULTS['max_steps'] == 300
        assert VQESolver(TWO_QUBITS, backend_config, max_steps=None).max_steps is None
        assert VQESolver(TWO_QUBITS, backend_config, convergence_threshold=1e-6).max_steps is None

    def test_budgets_are_keyword_only(self, backend_config):
        """A positional third argument used to mean evaluations; it must fail, not mean steps."""
        with pytest.raises(TypeError):
            VQESolver(TWO_QUBITS, backend_config, 100)  # type: ignore[misc]

    @pytest.mark.parametrize('max_steps', [None, 1])
    def test_evaluation_limit_counts_only_evaluations(self, make_solver, max_steps):
        """--convergence leaves max_steps None, so max_evaluations is then the only ceiling."""
        solver = make_solver(max_steps=max_steps, max_evaluations=3)
        for energy in (-1.0, -1.5, -1.2):
            solver._enforce_eval_limit()
            solver._record_step(np.array([energy]), np.float64(energy), np.float64(0.0))

        with pytest.raises(MaxFunctionEvalsReachedError, match='after 3 evaluations') as excinfo:
            solver._enforce_eval_limit()

        assert excinfo.value.iteration == 3
        assert excinfo.value.best_energy == -1.5
        assert excinfo.value.best_params == [-1.5]

    def test_no_evaluation_limit_by_default(self, make_solver):
        solver = make_solver(max_steps=1)
        solver.current_evaluation = 10**9

        solver._enforce_eval_limit()


class TestAnsatz:
    def test_generic_circuits_start_without_a_reference_state(self, make_solver):
        """EfficientSU2 has two rotation layers per qubit and repetition, RealAmplitudes one."""
        for ansatz_type, parameters in (('EfficientSU2', 24), ('RealAmplitudes', 12)):
            solver = make_solver(ansatz_type=ansatz_type, ansatz_reps=2, hf_data=H2_LIKE)

            ansatz = solver._build_ansatz(4)

            assert (ansatz.num_qubits, ansatz.num_parameters) == (4, parameters)
            # with every rotation at zero nothing is set: no Hartree-Fock circuit was prepended
            at_zero = Statevector(ansatz.assign_parameters(np.zeros(parameters)))
            assert at_zero.probabilities_dict() == {'0000': pytest.approx(1.0)}

    def test_unknown_name_falls_back_with_a_warning(self, make_solver, caplog):
        with caplog.at_level(logging.WARNING):
            ansatz = make_solver(ansatz_type='Unknown')._build_ansatz(4)

        assert isinstance(ansatz, EfficientSU2)
        assert ansatz.reps == 1
        assert "Unknown ansatz_type 'Unknown'" in caplog.text

    def test_excitation_preserving_never_changes_the_electron_count(self, make_solver):
        solver = make_solver(
            ansatz_type='ExcitationPreserving', hf_data=H2_LIKE, mapper=JordanWignerMapper()
        )
        ansatz = solver._build_ansatz(4)

        at_zero = Statevector(ansatz.assign_parameters(np.zeros(ansatz.num_parameters)))
        assert at_zero.probabilities_dict() == {'0101': pytest.approx(1.0)}

        params = np.random.default_rng(0).uniform(0, 2 * np.pi, ansatz.num_parameters)
        reached = Statevector(ansatz.assign_parameters(params)).probabilities_dict(decimals=12)
        assert len(reached) > 1
        assert {bits.count('1') for bits in reached} == {2}

    def test_excitation_preserving_entangles_every_pair(self, make_solver):
        """Gates between neighbours only give orbital rotations, which cannot leave Hartree-Fock."""
        solver = make_solver(
            ansatz_type='ExcitationPreserving', hf_data=H2_LIKE, mapper=JordanWignerMapper()
        )

        circuit = solver._build_ansatz(4).decompose()

        pairs = {
            tuple(sorted(circuit.find_bit(q).index for q in gate.qubits))
            for gate in circuit
            if len(gate.qubits) == 2
        }
        assert pairs == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}

    @pytest.mark.parametrize(
        'missing', [{'hf_data': H2_LIKE}, {'mapper': JordanWignerMapper()}], ids=['mapper', 'data']
    )
    def test_excitation_preserving_needs_the_reference_state(self, make_solver, missing):
        """Without it the circuit stays in the zero-electron sector, a wrong energy and no error."""
        solver = make_solver(ansatz_type='ExcitationPreserving', **missing)

        with pytest.raises(ValueError, match='requires hf_data and mapper'):
            solver._build_ansatz(4)


class TestInitialParameters:
    @staticmethod
    def _start(solver):
        return solver._compute_initial_parameters(solver._build_ansatz(4))

    def test_random_start_is_uniform_over_the_circle_and_seeded(self, make_solver):
        params = self._start(make_solver(seed=42))

        np.testing.assert_array_equal(params, 2 * np.pi * np.random.default_rng(42).random(16))
        assert not np.array_equal(params, self._start(make_solver(seed=43)))

    def test_no_seed_means_a_new_start_each_time(self, make_solver):
        solver = make_solver(seed=None)

        assert not np.array_equal(self._start(solver), self._start(solver))

    @pytest.mark.parametrize('seed', [None, 3])
    @pytest.mark.parametrize('ansatz_type', ['EfficientSU2', 'RealAmplitudes'])
    def test_hartree_fock_start_prepares_the_hartree_fock_state(
        self, make_solver, ansatz_type, seed
    ):
        # one electron in one orbital: two qubits, so the search takes well under a second
        hf_data = HFData(num_particles=(1, 0), num_spatial_orbitals=1)
        solver = make_solver(
            ansatz_type=ansatz_type,
            init_strategy='hf',
            hf_data=hf_data,
            mapper=JordanWignerMapper(),
            seed=seed,
        )
        ansatz = solver._build_ansatz(2)

        params = solver._compute_initial_parameters(ansatz)

        target = Statevector(build_hf_initial_state(hf_data, JordanWignerMapper()))
        assert state_fidelity(Statevector(ansatz.assign_parameters(params)), target) > 0.9999
        assert solver.effective_init_strategy == 'hf'
        # repeatable without a seed too: the search then uses seed 0
        np.testing.assert_array_equal(params, solver._compute_initial_parameters(ansatz))

    def test_hartree_fock_search_keeps_the_best_attempt(self, make_solver):
        """No attempt reaches the threshold here, so all of them run and the best one wins."""
        solver = make_solver(init_strategy='hf', hf_data=H2_LIKE, mapper=JordanWignerMapper())
        attempts = [OptimizeResult(fun=-f, x=np.full(16, f)) for f in (0.3, 0.8, *[0.5] * 8)]

        with patch('quantum_pipeline.solvers.vqe_solver.minimize', side_effect=attempts) as search:
            params = self._start(solver)

        assert search.call_count == 10
        np.testing.assert_array_equal(params, np.full(16, 0.8))

    @pytest.mark.parametrize('missing', [{'hf_data': H2_LIKE}, {'mapper': JordanWignerMapper()}])
    def test_hartree_fock_search_needs_the_data(self, make_solver, missing):
        solver = make_solver(init_strategy='hf', **missing)

        with pytest.raises(ValueError, match='HF data and mapper must be provided'):
            solver._compute_hf_initial_parameters(solver._build_ansatz(4))

    @pytest.mark.parametrize('missing', [{'hf_data': H2_LIKE}, {'mapper': JordanWignerMapper()}])
    def test_hartree_fock_start_without_the_data_is_random_and_recorded_so(
        self, make_solver, caplog, missing
    ):
        solver = make_solver(init_strategy='hf', **missing)

        with caplog.at_level(logging.WARNING):
            params = self._start(solver)

        np.testing.assert_array_equal(params, self._start(make_solver()))
        assert solver.effective_init_strategy == 'random'
        assert 'falling back to random' in caplog.text

    @pytest.mark.parametrize(('init_strategy', 'width'), [('hf', 0.01), ('random', 0.5)])
    def test_excitation_preserving_starts_near_hartree_fock(
        self, make_solver, init_strategy, width
    ):
        """At exactly zero the gradient vanishes, so both strategies move away from it."""
        for seed in (None, 0, 5):
            solver = make_solver(
                ansatz_type='ExcitationPreserving',
                init_strategy=init_strategy,
                hf_data=H2_LIKE,
                mapper=JordanWignerMapper(),
                seed=seed,
            )

            start = self._start(solver)

            expected = width * np.random.default_rng(seed or 0).standard_normal(len(start))
            np.testing.assert_allclose(start, expected)
            assert solver.effective_init_strategy == init_strategy


def _estimator(energy, std):
    estimator = MagicMock()
    estimator.run.return_value.result.return_value = [
        MagicMock(data=MagicMock(evs=[np.float64(energy)], stds=[np.float64(std)]))
    ]
    return estimator


def test_every_evaluation_becomes_a_row_with_its_changes(make_solver):
    solver = make_solver()
    points = [np.array([1.0, 2.0]), np.array([1.0, 2.5]), np.array([1.0, 2.0])]

    for x, energy, std in zip(points, (-1.0, -1.5, -0.8), (0.1, 0.2, 0.3), strict=True):
        estimator = _estimator(energy, std)
        assert solver.compute_energy(x, 'ansatz', 'hamiltonian', estimator) == energy
        estimator.run.assert_called_once_with(pubs=[('ansatz', ['hamiltonian'], [x])])

    # the optimiser may reuse its array: the row has to keep its own copy
    points[0][:] = 99
    rows = solver.vqe_process
    assert [row.iteration for row in rows] == [1, 2, 3]
    assert [row.result for row in rows] == [-1.0, -1.5, -0.8]
    assert [row.std for row in rows] == [0.1, 0.2, 0.3]
    assert rows[0].parameters.tolist() == [1.0, 2.0]
    assert [row.energy_delta for row in rows] == [None, -0.5, pytest.approx(0.7)]
    assert [row.parameter_delta_norm for row in rows] == [None, 0.5, 0.5]
    assert [row.cumulative_min_energy for row in rows] == [-1.0, -1.5, -1.5]


class TestScipyCall:
    """_run_optimization with scipy replaced: what goes in, and what is made of the answer."""

    @staticmethod
    def _run(solver, *, steps=0, evaluations=1, **result):
        """`steps` and `evaluations` are the counters the run would have left behind."""
        solver.init_data = MagicMock()
        answer = OptimizeResult(
            **{'fun': -1.0, 'x': np.zeros(2), 'success': True, 'message': 'done', **result}
        )

        def finish(*_args, **_kwargs):
            solver.current_step = steps
            solver.current_evaluation = evaluations + 1
            return answer

        with patch('quantum_pipeline.solvers.vqe_solver.minimize', side_effect=finish) as minimize:
            return solver._run_optimization('ansatz', 'h', 'estimator', np.zeros(2)), minimize

    def test_budgets_and_tolerance_are_handed_over(self, make_solver):
        solver = make_solver(optimizer='L-BFGS-B', max_steps=50, max_evaluations=500)
        _, minimize = self._run(solver)

        call = minimize.call_args.kwargs
        assert call['method'] == 'L-BFGS-B'
        assert (call['options']['maxiter'], call['options']['maxfun']) == (50, 500)
        assert call['tol'] is None
        assert call['args'] == ('ansatz', 'h', 'estimator')
        # without the analytic path there is no gradient function to hand over
        assert call['jac'] is False

        _, minimize = self._run(make_solver(convergence_threshold=1e-4))
        assert minimize.call_args.kwargs['tol'] == 1e-4

    @pytest.mark.parametrize(
        ('optimizer', 'steps', 'evaluations', 'reason'),
        [
            ('COBYLA', 0, COBYLA_DEFAULT_MAXITER, STOP_REASON_MAX_STEPS),
            ('COBYLA', 0, COBYLA_DEFAULT_MAXITER - 1, STOP_REASON_OPTIMIZER_STOPPED),
            ('SLSQP', SLSQP_DEFAULT_MAXITER, 150, STOP_REASON_MAX_STEPS),
            ('SLSQP', SLSQP_DEFAULT_MAXITER - 1, 150, STOP_REASON_OPTIMIZER_STOPPED),
            ('L-BFGS-B', LBFGSB_DEFAULT_MAXITER, 16000, STOP_REASON_MAX_STEPS),
        ],
    )
    def test_scipys_own_cap_counts_as_a_budget_in_convergence_mode(
        self, make_solver, optimizer, steps, evaluations, reason
    ):
        """With no max_steps, scipy still stops at the maxiter it was given. That is a step limit,
        so the rule reads the caps from the options actually handed over."""
        solver = make_solver(optimizer=optimizer, convergence_threshold=1e-6)

        result, _ = self._run(solver, steps=steps, evaluations=evaluations, success=False)

        assert result.stop_reason == reason
        assert result.budget_hit is (reason == STOP_REASON_MAX_STEPS)

    def test_result_holds_the_best_evaluation_not_the_last_point(self, make_solver):
        solver = make_solver()
        solver.vqe_process = [
            VQEProcess(iteration=i, parameters=np.array([e, e]), result=np.float64(e), std=0.0)
            for i, e in enumerate((-0.8, -1.5, -1.1), start=1)
        ]

        result, _ = self._run(
            solver, steps=2, evaluations=3, fun=-1.1, x=np.array([9.0, 9.0]), maxcv=0.01
        )

        assert (result.minimum, result.minimum_evaluation) == (-1.5, 2)
        assert result.optimal_parameters.tolist() == [-1.5, -1.5]
        assert (result.nfev, result.nit) == (3, 2)
        assert (result.success, result.stop_reason) == (True, STOP_REASON_CONVERGED)
        assert (result.optimizer_message, result.maxcv) == ('done', 0.01)

    def test_optional_scipy_fields_may_be_missing(self, make_solver):
        solver = make_solver()

        result, _ = self._run(solver, message=None)

        assert result.maxcv is None
        assert result.optimizer_message is None

    def test_no_evaluation_and_no_answer_is_an_error(self, make_solver):
        solver = make_solver()
        solver.init_data = MagicMock()

        with pytest.raises(RuntimeError, match='no evaluation'):
            solver._build_result(STOP_REASON_MAX_EVALUATIONS, False, 1.0)


class TestAerPath:
    @pytest.mark.parametrize('shots', [None, 256])
    def test_run_on_a_real_simulator(self, make_solver, backend_config, shots):
        solver = make_solver(max_steps=60, default_shots=shots, ansatz_reps=1)

        result = solver.via_aer(solver.get_backend())

        assert result.minimum == pytest.approx(-np.sqrt(1.25), abs=0.05 if shots is None else 0.4)
        data = result.initial_data
        assert data.exact_estimator is (shots is None)
        assert data.default_shots == shots
        assert (data.num_qubits, data.num_parameters) == (2, 8)
        assert (data.optimizer, data.ansatz_name, data.ansatz_reps) == (
            'COBYLA',
            'EfficientSU2',
            1,
        )
        assert (data.seed, data.init_strategy) == (1, 'random')
        assert data.noise_backend == 'undef'
        np.testing.assert_array_equal(data.initial_parameters, result.iteration_list[0].parameters)

        # exact values have no spread, sampled ones do
        spread = {float(row.std) for row in result.iteration_list}
        assert (spread == {0.0}) is (shots is None)

    def test_evaluation_limit_ends_the_run(self, make_solver):
        solver = make_solver(max_evaluations=4)

        result = solver.via_aer(solver.get_backend())

        assert (result.nfev, result.stop_reason) == (4, STOP_REASON_MAX_EVALUATIONS)

    def test_exact_estimator_uses_the_configured_simulator(self, make_solver):
        """Without from_backend the estimator silently ignores GPU device, simulation method,
        seed and noise model, so an --exact --gpu run would execute on the CPU."""
        solver = make_solver()
        backend = AerSimulator(method='statevector', seed_simulator=1234)

        with patch.object(solver, '_run_optimization') as run:
            run.return_value = MagicMock(minimization_time=0.1, iteration_list=[], step_list=[])
            solver.via_aer(backend)

        estimator = run.call_args.args[2]
        assert estimator._backend is backend
        assert estimator.options.default_precision == 0.0

    def test_shots_and_noise_reach_the_estimator_and_the_record(self, make_solver, backend_config):
        solver = make_solver(
            default_shots=128, backend_config=replace(backend_config, noise='ibm_brisbane')
        )

        with patch.object(solver, '_run_optimization') as run:
            run.return_value = MagicMock(minimization_time=0.1, iteration_list=[], step_list=[])
            solver.via_aer(AerSimulator(method='statevector'))

        assert run.call_args.args[2].options.default_shots == 128
        assert solver.init_data.noise_backend == 'ibm_brisbane'

    def test_transpiler_gets_the_level_and_the_seed(self, make_solver):
        solver = make_solver(optimization_level=2, seed=7)
        backend = MagicMock()
        ansatz = solver._build_ansatz(2)

        with patch(
            'quantum_pipeline.solvers.vqe_solver.generate_preset_pass_manager'
        ) as pass_manager:
            pass_manager.return_value.run.return_value = MagicMock(layout='layout')
            hamiltonian = MagicMock()
            isa, hamiltonian_isa = solver._optimize_circuits(ansatz, hamiltonian, backend)

        pass_manager.assert_called_once_with(
            target=backend.target, optimization_level=2, seed_transpiler=7
        )
        assert isa is pass_manager.return_value.run.return_value
        # the operator has to follow the qubits to where the transpiler put them
        hamiltonian.apply_layout.assert_called_once_with(layout='layout')
        assert hamiltonian_isa is hamiltonian.apply_layout.return_value


def test_ibm_run_happens_inside_one_session(make_solver):
    solver = make_solver(default_shots=512)
    backend = AerSimulator(method='statevector')
    session = MagicMock()

    def run(*_args):
        session.__exit__.assert_not_called()
        return MagicMock(minimization_time=0.1)

    with (
        patch('quantum_pipeline.solvers.vqe_solver.Session', return_value=session) as open_session,
        patch('quantum_pipeline.solvers.vqe_solver.EstimatorV2') as estimator,
        patch.object(solver, '_run_optimization', side_effect=run) as optimize,
    ):
        result = solver.via_ibmq(backend)

    assert result.minimization_time == 0.1
    open_session.assert_called_once_with(backend=backend)
    estimator.assert_called_once_with(mode=session.__enter__.return_value)
    estimator.return_value.options.update.assert_called_once_with(default_shots=512)
    assert optimize.call_args.args[2] is estimator.return_value
    session.__exit__.assert_called_once()
    assert solver.init_data.backend == backend.name
    assert solver.init_data.exact_estimator is False


class TestIgnoredOptionsWarning:
    """The analytic path builds no backend and transpiles nothing: two flags do nothing there."""

    LEVEL = DEFAULTS['backend']['optimization_level']
    METHOD = DEFAULTS['backend']['method']

    @pytest.mark.parametrize(
        ('method', 'level', 'named'),
        [
            (METHOD, LEVEL, []),
            (None, LEVEL, []),
            ('density_matrix', LEVEL, ['--simulation-method density_matrix']),
            (METHOD, LEVEL - 1, [f'--optimization-level {LEVEL - 1}']),
            (
                'density_matrix',
                LEVEL - 1,
                ['--simulation-method density_matrix', f'--optimization-level {LEVEL - 1}'],
            ),
        ],
    )
    def test_changed_options_are_named_once(
        self, make_solver, backend_config, caplog, method, level, named
    ):
        solver = make_solver(
            optimizer='L-BFGS-B',
            optimization_level=level,
            backend_config=replace(backend_config, simulation_method=method),
        )

        with patch.object(solver, 'via_statevector'), caplog.at_level(logging.WARNING):
            solver.solve()

        messages = [record.getMessage() for record in caplog.records]
        assert len(messages) == bool(named)
        if named:
            assert messages[0].startswith(f'{" and ".join(named)} do not apply')

    def test_aer_path_uses_them_and_does_not_warn(self, make_solver, backend_config, caplog):
        solver = make_solver(
            optimizer='L-BFGS-B',
            no_analytic=True,
            optimization_level=self.LEVEL - 1,
            backend_config=replace(backend_config, simulation_method='density_matrix'),
        )

        with patch.object(solver, 'via_aer'), caplog.at_level(logging.WARNING):
            solver.solve()

        assert caplog.records == []


class TestEnergyOffsets:
    @pytest.mark.parametrize(
        ('core_energy', 'total', 'lines'),
        [
            (
                None,
                -0.785,
                [
                    '  Total energy (electronic + nuclear repulsion): -0.78500000 Ha',
                    '  Nuclear repulsion: 0.71500000 Ha',
                ],
            ),
            (
                -7.8,
                -8.585,
                [
                    '  Total energy (electronic + nuclear repulsion + frozen core): '
                    '-8.58500000 Ha',
                    '  Nuclear repulsion: 0.71500000 Ha',
                    '  Frozen core: -7.80000000 Ha',
                ],
            ),
        ],
    )
    def test_constants_reach_the_total_and_the_log(
        self, make_solver, caplog, core_energy, total, lines
    ):
        hf_data = replace(H2_LIKE, nuclear_repulsion_energy=0.715, core_energy=core_energy)
        solver = make_solver(hf_data=hf_data)
        solver.init_data = MagicMock()
        solver._record_step(np.zeros(1), np.float64(-1.5), np.float64(0.0))

        result = solver._build_result(STOP_REASON_CONVERGED, True, 1.0)
        with caplog.at_level(logging.INFO):
            solver._log_outcome(result)

        assert result.core_energy == core_energy
        assert float(result.total_energy) == pytest.approx(total)
        info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert info == ['  Best energy: -1.50000000 Ha (evaluation 1)', *lines]

    def test_total_is_the_electronic_energy_without_hartree_fock_data(self, make_solver):
        solver = make_solver()
        solver.init_data = MagicMock()
        solver._record_step(np.zeros(1), np.float64(-1.5), np.float64(0.0))

        result = solver._build_result(STOP_REASON_CONVERGED, True, 1.0)

        assert (result.nuclear_repulsion_energy, result.core_energy) == (None, None)
        assert result.total_energy == -1.5
