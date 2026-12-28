"""VQE solver: classical optimization loop over a parameterised ansatz to minimize <H>."""

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from qiskit.circuit.library import EfficientSU2, ExcitationPreserving, RealAmplitudes
from qiskit.quantum_info import Statevector, state_fidelity
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer.backends.aer_simulator import AerBackend
from qiskit_aer.primitives import EstimatorV2 as AerEstimatorV2
from qiskit_algorithms.gradients import ReverseEstimatorGradient
from qiskit_ibm_runtime import EstimatorV2, Session
from scipy.optimize import OptimizeResult, minimize

from quantum_pipeline.circuits import HFData, build_hf_initial_state
from quantum_pipeline.configs.constants import (
    EP_HF_INIT_JITTER,
    EP_INIT_JITTER,
    FAST_PATH_BACKEND,
    FAST_PATH_MAX_QUBITS,
    FINAL_STATE_MAX_QUBITS,
    GRADIENT_OPTIMIZERS,
    HESSIAN_PRODUCT_STEP,
    HF_FIDELITY_THRESHOLD,
    HF_PRE_OPT_ATTEMPTS,
    HF_PRE_OPT_MAXITER,
)
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.solvers.optimizer_config import (
    STEP_LIMIT_COUNTS_CALLS,
    get_optimizer_configuration,
    step_limit,
)
from quantum_pipeline.solvers.solver import Solver
from quantum_pipeline.structures.vqe_observation import (
    ITERATION_KIND_EVALUATION,
    ITERATION_KIND_STEP,
    STOP_REASON_CALLBACK_STOP,
    STOP_REASON_CONVERGED,
    STOP_REASON_MAX_EVALUATIONS,
    STOP_REASON_MAX_STEPS,
    STOP_REASON_OPTIMIZER_STOPPED,
    VQEInitialData,
    VQEProcess,
    VQEResult,
)
from quantum_pipeline.utils.timer import Timer


class MaxFunctionEvalsReachedError(Exception):
    """Raised when the hard function evaluation limit is exceeded."""

    def __init__(self, iteration: int, best_params: np.ndarray, best_energy: float):
        super().__init__(f'Hard function evaluation limit reached after {iteration} evaluations.')
        self.iteration = iteration
        self.best_params = best_params
        self.best_energy = best_energy


# Marks "the caller left max_steps out" in VQESolver.__init__, the only place that reads it.
# --
# max_steps there is one of:
#   a number - stop after that many optimiser steps
#   None     - no step cap; VQERunner passes this in convergence mode
#   _UNSET   - not given, so __init__ picks: no cap when convergence_threshold is set,
#              DEFAULTS['max_steps'] otherwise
#
# With None as the default, the last two would look the same. VQERunner always passes
# max_steps, so _UNSET only matters when VQESolver is built directly from Python.
_UNSET: Any = object()


class InvalidSolverConfigError(ValueError):
    """A combination of flags that cannot produce a correct number, detected before any compute.

    It's distinct from a compute failure so VQERunner's per-molecule catch-all
    re-raises it: condition is identical for every molecule - continuing wastes the batch.
    """


class VQESolver(Solver):
    def __init__(
        self,
        qubit_op,
        backend_config: BackendConfig,
        *,
        max_steps: int | None = _UNSET,
        optimizer: str = 'COBYLA',
        ansatz_reps: int = 3,
        ansatz_type: str = 'EfficientSU2',
        default_shots: int | None = 1024,
        no_analytic: bool = False,
        convergence_threshold: float | None = None,
        optimization_level: int = 3,
        seed: int | None = None,
        init_strategy: str = 'random',
        hf_data: HFData | None = None,
        max_evaluations: int | None = None,
        step_callbacks: Sequence[Callable[[VQEProcess], None]] | None = None,
    ) -> None:
        """Build a solver.

        Everything after `backend_config` is keyword-only: an old positional call that meant
        evaluations by its third argument now fails instead of meaning steps.

        Args:
            max_steps: Optimiser step budget: the run records at most this many steps (for COBYLA
                it caps objective calls, and for TNC the solver enforces it). None means no step
                cap, which convergence mode needs. Absent: no cap under `convergence_threshold`,
                else DEFAULTS['max_steps'].
            max_evaluations: Objective-call budget (scipy `maxfun`), enforced by the solver's own
                guard. None means unbounded; the CLI supplies its default.
            step_callbacks: Callables called with each new step row (index 1 onwards; the x0 row
                is built inside an objective call and does not fire them). One that raises
                StopIteration ends the run with `stop_reason == STOP_REASON_CALLBACK_STOP`.
        """
        super().__init__()
        if max_steps is _UNSET:
            max_steps = None if convergence_threshold is not None else DEFAULTS['max_steps']

        self.qubit_op = qubit_op
        self.ansatz_reps = ansatz_reps
        self.ansatz_type = ansatz_type

        self.optimizer = optimizer
        self.max_steps = max_steps
        self.max_evaluations = max_evaluations
        self.seed = seed

        # log padding, since magnitude differs
        self.step_digits = len(str(max_steps))
        self.eval_digits = len(str(max_evaluations))

        self.default_shots = default_shots
        self.no_analytic = no_analytic
        self.backend_config = backend_config
        self.vqe_process: list[VQEProcess] = []

        # One gradient object per solver.
        # It expands the ansatz' parameter gates into the individual instructions its
        # backward sweep walks (unrolls) and caches this per circuit.
        # A new object for every evaluation would redo that expansion each time.
        # The Aer and IBMQ paths never use it.
        self._gradient = ReverseEstimatorGradient()

        # Objective calls made so far plus one, so the next row's index.
        self.current_evaluation = 1

        # Accepted optimiser steps, advanced by the scipy callback.
        self.current_step = 0
        self.step_callbacks: list[Callable[[VQEProcess], None]] = list(step_callbacks or [])

        # One row per accepted optimiser step, index 0 = x0.
        # These rows stay out of vqe_process (one row per objective call), since
        # Airflow dedupes iteration_list on iteration_step.
        self.step_process: list[VQEProcess] = []
        self._minimize_t0: float | None = None
        self._x0: np.ndarray | None = None

        # Exact-x index into vqe_process.
        # With finite differences the accepted x can sit many evaluations behind the callback,
        # in such case a window over recent rows would miss it.
        self._evaluations_by_x: dict[bytes, VQEProcess] = {}
        self._logged_unmatched_step = False

        # scipy callbacks seen so far; trust-constr's first one is x0, not a step.
        self._callbacks_seen = 0

        # A step callback (or the TNC step budget) asked scipy to stop.
        # _budget_stop manages that, not a callback stop.
        self._stop_requested = False
        self._budget_stop = False

        self.convergence_threshold = convergence_threshold
        self.optimization_level = optimization_level
        self.init_strategy = init_strategy
        self.hf_data = hf_data
        self.effective_init_strategy = init_strategy

    def _optimize_circuits(self, ansatz, hamiltonian, backend):
        """Prepare ISA-compatible circuits and observables"""
        target = backend.target
        pm = generate_preset_pass_manager(
            target=target,
            optimization_level=self.optimization_level,
            seed_transpiler=self.seed,
        )
        ansatz_isa = pm.run(ansatz)

        hamiltonian_isa = hamiltonian.apply_layout(layout=ansatz_isa.layout)
        return ansatz_isa, hamiltonian_isa

    def _build_ansatz(self, n_qubits):
        """Build the parameterised circuit whose parameters the optimizer will tune.

        Args:
            n_qubits: Qubit count of the mapped Hamiltonian (`hamiltonian.num_qubits`
                at the call site), one qubit per spin orbital under Jordan-Wigner.

        Returns:
            An untranspiled Qiskit circuit; `solve` transpiles it for the backend.

        Raises:
            ValueError: If `ansatz_type` is ExcitationPreserving and `hf_data` is
                missing. Without it the circuit has no Hartree-Fock initial state, starts in the zero-electron sector, and no number of
                `reps` can reach a state with the right electron count.

        `EfficientSU2` and `RealAmplitudes` are generic rotation-plus-CX circuits with
        no particle-number constraint. They are built bare, with no initial state.

        Prepending the HF circuit does not help: the fixed CX layers clear it out
        as soon as any rotation is non-zero. HF enters through the initial parameters,
        for both circuits: `_compute_hf_initial_parameters` runs a
        short search for parameters whose output has high fidelity with the HF state.

        `ExcitationPreserving` is built from RZ rotations and XX+YY two-qubit gates.
        An XX+YY gate only moves an excitation between its two qubits, so the number
        of set qubits never changes.
        That is why it needs the HF state prepended as `initial_state`: it fixes
        the electron count and places them in the lowest orbitals before any gate
        runs - the circuit can never leave that sector.
        `build_hf_initial_state` builds it.

        Its initial parameters are a seeded Gaussian jitter around zero, set in
        `_compute_initial_parameters`; the width depends on `init_strategy`. `'hf'` uses
        N(0, `EP_HF_INIT_JITTER`) = N(0, 0.01), `'random'` uses N(0, `EP_INIT_JITTER`) =
        N(0, 0.5). The start is not exactly zero - there the circuit outputs the
        HF state unchanged, and HF is a stationary point of the energy with respect to
        single excitations (Brillouin's theorem): the gradient there is zero and an
        optimizer started there has nothing to follow. That is why even the `hf` arm
        carries a small jitter.
        Measured on H2/sto3g at 2 reps with COBYLA, seeds 1-3: the `hf` arm stays within
        0.1 mHa of HF; the `random` arm starts about 0.5 Ha above HF and reaches the
        correlation energy (20.6 mHa below HF) on every seed. `init_strategy` records the
        arm that ran.

        `entanglement='full'` is also needed. With gates only between neighbouring qubits,
        every XX+YY gate is a rotation between two adjacent spin orbitals.

        Under Jordan-Wigner the adjacent hopping term has no Z string, so the gate
        is a one-body orbital rotation, and a product of orbital rotations maps
        a Slater determinant to another Slater determinant.

        The best such state is HF itself, so the correlation energy stays out of
        reach at any `reps`. A gate between non-adjacent qubits is the same
        hopping term dressed with the parity of the qubits in between, which is
        a many-body operation; that is what lets the circuit build superpositions
        of determinants.

        An unknown `ansatz_type` falls back to `EfficientSU2` with a warning rather than
        failing. The result record stores `ansatz_name=self.ansatz_type` verbatim, so a
        typo produces rows labelled with a name that was never run.
        """
        if self.ansatz_type == 'ExcitationPreserving':
            if self.hf_data is None:
                raise ValueError(
                    'ExcitationPreserving requires hf_data. '
                    'Without an HF initial state the circuit starts in the 0-electron sector '
                    'and cannot reach the molecular ground state at any reps.'
                )

            hf_state = build_hf_initial_state(self.hf_data)
            return ExcitationPreserving(
                n_qubits, reps=self.ansatz_reps, entanglement='full', initial_state=hf_state
            )

        ansatze = {
            'EfficientSU2': lambda: EfficientSU2(n_qubits, reps=self.ansatz_reps),
            'RealAmplitudes': lambda: RealAmplitudes(n_qubits, reps=self.ansatz_reps),
        }

        if self.ansatz_type not in ansatze:
            self.logger.warning(
                'Unknown ansatz_type %r, falling back to EfficientSU2', self.ansatz_type
            )

        return ansatze.get(self.ansatz_type, ansatze['EfficientSU2'])()

    def _compute_hf_initial_parameters(self, ansatz):
        """Find parameters of a bare `EfficientSU2` or `RealAmplitudes` that prepare the HF state.

        Performs a short classical pre-optimization to find parameters where
        the ansatz output matches the HF state (maximizes state fidelity).
        This avoids the problem of prepending HF circuit + zero params, where
        the fixed CX gates in both circuits destroy the HF state.
        """
        if self.hf_data is None:
            raise ValueError('HF data must be provided for HF parameter computation')

        hf_circuit = build_hf_initial_state(self.hf_data)
        target_sv = Statevector(hf_circuit)

        def neg_fidelity(params):
            bound = ansatz.assign_parameters(params)
            sv = Statevector(bound)
            return -state_fidelity(sv, target_sv)

        best_fid = 0.0
        best_params = np.zeros(ansatz.num_parameters)
        n_attempts = HF_PRE_OPT_ATTEMPTS

        # Default to seed 0 for reproducible HF pre-optimization
        seed = self.seed if self.seed is not None else 0

        for i in range(n_attempts):
            rng = np.random.default_rng(seed + i)
            x0 = 2 * np.pi * rng.random(ansatz.num_parameters)
            res = minimize(
                neg_fidelity, x0, method='COBYLA', options={'maxiter': HF_PRE_OPT_MAXITER}
            )

            fid = -res.fun
            if fid > best_fid:
                best_fid = fid
                best_params = res.x
            if best_fid > HF_FIDELITY_THRESHOLD:
                break

        self.logger.info(
            f'HF parameter pre-optimization: fidelity={best_fid:.6f} after {i + 1} attempts'
        )
        return best_params

    def _compute_initial_parameters(self, ansatz):
        """Compute initial ansatz parameters based on the configured strategy.

        Sets `effective_init_strategy` to what actually produced the start point, and
        `_build_init_data` stores that value, not the requested `init_strategy`:

        - `'hf'` when the HF pre-optimization ran (`EfficientSU2`, `RealAmplitudes`),
        - `'hf'` or `'random'` for `ExcitationPreserving`, as requested: HF reference state
          plus a seeded N(0, `EP_HF_INIT_JITTER`) jitter for `'hf'` and N(0,
          `EP_INIT_JITTER`) for `'random'`,
        - `'random'` when `'hf'` was requested for the other ansatzes but `hf_data` is
          missing (a warning is logged).
        """
        param_num = ansatz.num_parameters

        # ExcitationPreserving prepends the HF circuit as initial_state (see _build_ansatz).
        if self.ansatz_type == 'ExcitationPreserving':
            sigma = EP_HF_INIT_JITTER if self.init_strategy == 'hf' else EP_INIT_JITTER
            self.effective_init_strategy = 'hf' if self.init_strategy == 'hf' else 'random'
            rng = np.random.default_rng(self.seed if self.seed is not None else 0)

            self.logger.info(
                'ExcitationPreserving: HF reference state plus N(0, %s) parameter jitter, '
                'recorded as %s',
                sigma,
                self.effective_init_strategy,
            )

            return sigma * rng.standard_normal(param_num)

        self.effective_init_strategy = 'random'
        if self.init_strategy == 'hf':
            if self.hf_data is not None:
                self.logger.info('Computing HF-equivalent initial parameters...')
                params = self._compute_hf_initial_parameters(ansatz)
                self.effective_init_strategy = 'hf'
                return params

            self.logger.warning(
                'HF init strategy requested but no HF data available, falling back to random'
            )

        if self.seed is not None:
            rng = np.random.default_rng(self.seed)
            self.logger.info(f'Using seed {self.seed} for parameter initialization')
        else:
            rng = np.random.default_rng()

        return 2 * np.pi * rng.random(param_num)

    @property
    def _nuclear_repulsion(self) -> np.float64 | None:
        if self.hf_data is not None and self.hf_data.nuclear_repulsion_energy is not None:
            return np.float64(self.hf_data.nuclear_repulsion_energy)
        return None

    @property
    def _core_energy(self) -> np.float64 | None:
        if self.hf_data is not None and self.hf_data.core_energy is not None:
            return np.float64(self.hf_data.core_energy)
        return None

    def _log_outcome(self, result: VQEResult) -> None:
        """Log the energies indented under the headline, and why the run stopped at DEBUG.

        The gpu-qp benchmark tool reads 'Best energy: X Ha' and 'Total energy (electronic +
        nuclear repulsion): X Ha' from this output, so keep those two texts as they are.
        """
        best_energy = float(result.minimum)
        self.logger.info(
            f'  Best energy: {best_energy:.8f} Ha (evaluation {result.minimum_evaluation})'
        )

        if result.nuclear_repulsion_energy is not None:
            core = '' if result.core_energy is None else ' + frozen core'
            self.logger.info(
                f'  Total energy (electronic + nuclear repulsion{core}): '
                f'{result.total_energy:.8f} Ha'
            )
            self.logger.info(f'  Nuclear repulsion: {result.nuclear_repulsion_energy:.8f} Ha')

        if result.core_energy is not None:
            self.logger.info(f'  Frozen core: {result.core_energy:.8f} Ha')

        self.logger.debug(f'  Stop reason: {result.stop_reason}')
        if result.optimizer_message is not None:
            self.logger.debug(f'  Optimiser message: {result.optimizer_message}')

    def _best_step(self) -> VQEProcess:
        """Return the VQEProcess with the lowest evaluated energy.

        Keys on the raw per-iteration `result` (not `cumulative_min_energy`), so the
        returned step's energy and parameters are self-consistent.
        """
        return min(self.vqe_process, key=lambda p: p.result)

    def _classify_stop(
        self, success: bool, step_cap: int | None, evaluation_cap: int | None
    ) -> str:
        """Name why the run ended, as one STOP_REASON_* value.

        Decided from the counters and the optimiser's success flag, never from its message: the
        text differs by optimiser and release. A stop the package asked for wins, then success
        (the optimiser's own test passed, even if it passed exactly on a cap), then the first
        limit the counters show was reached. A failure at no limit is the optimiser's own stop.
        The step limit is named before the evaluation limit when one step spends both.

        Args:
            success: The optimiser's flag, already false after a stop the package requested.
            step_cap: The step limit in recorded steps (objective calls for COBYLA), or None.
            evaluation_cap: The evaluation limit the optimiser or the solver was given, or None.
        """
        if self._stop_requested:
            return STOP_REASON_MAX_STEPS if self._budget_stop else STOP_REASON_CALLBACK_STOP
        if success:
            return STOP_REASON_CONVERGED

        evaluations = self.current_evaluation - 1
        steps = evaluations if self.optimizer in STEP_LIMIT_COUNTS_CALLS else self.current_step
        if step_cap is not None and steps >= step_cap:
            return STOP_REASON_MAX_STEPS
        if evaluation_cap is not None and evaluations >= evaluation_cap:
            return STOP_REASON_MAX_EVALUATIONS
        return STOP_REASON_OPTIMIZER_STOPPED

    def _build_result(
        self,
        stop_reason: str,
        success: bool,
        elapsed: float,
        res: OptimizeResult | None = None,
    ) -> VQEResult:
        """Build the VQEResult of every exit path, so a field means one thing on all of them.

        nfev and nit are the run's own counts (evaluation rows, recorded steps), not scipy's.
        The minimum is the best evaluation row, which after an evaluation limit can belong to the
        unfinished step; `minimum_evaluation` says which row. `res` is the optimiser's result
        when it returned one, and is only read for its message and, with no rows, its minimum.
        """
        minimum_evaluation: int | None = None
        if self.vqe_process:
            best = self._best_step()
            minimum, parameters = float(best.result), best.parameters
            minimum_evaluation = best.iteration
        elif res is not None:
            # only a patched minimize returns without calling the objective
            minimum, parameters = res.fun, res.x
        else:
            raise RuntimeError('Optimization produced no evaluation (minimize did not run).')

        message = getattr(res, 'message', None)
        return VQEResult(
            initial_data=self.init_data,
            iteration_list=self.vqe_process,
            minimum=np.float64(minimum),
            optimal_parameters=parameters,
            maxcv=getattr(res, 'maxcv', None),
            minimization_time=np.float64(elapsed),
            nuclear_repulsion_energy=self._nuclear_repulsion,
            core_energy=self._core_energy,
            success=success,
            nfev=self.current_evaluation - 1,
            nit=self.current_step,
            stop_reason=stop_reason,
            step_list=self.step_process,
            budget_hit=stop_reason in (STOP_REASON_MAX_STEPS, STOP_REASON_MAX_EVALUATIONS),
            optimizer_message=None if message is None else str(message),
            minimum_evaluation=minimum_evaluation,
        )

    def final_state(self, result: VQEResult) -> tuple[float, float] | None:
        """Energy in Ha and number of electrons of the circuit at the reported parameters.

        Computed without sampling or noise, whichever backend ran. The energy leaves out the
        nuclear repulsion and the frozen core, like `minimum`. Under Jordan-Wigner every electron
        is a qubit in state 1. None above FINAL_STATE_MAX_QUBITS.
        """
        num_qubits = self.qubit_op.num_qubits
        if num_qubits > FINAL_STATE_MAX_QUBITS:
            return None

        # built again: the circuit in init_data can be transpiled to more qubits than these
        circuit = self._build_ansatz(num_qubits).assign_parameters(result.optimal_parameters)
        state = Statevector(circuit)
        probabilities = state.probabilities()
        # shortcut: a mean, so equal parts of one electron more and one less look right; compare the
        # single electron numbers when a run ever does that
        electrons = probabilities @ np.bitwise_count(np.arange(probabilities.size))

        return float(state.expectation_value(self.qubit_op).real), float(electrons)

    def _enforce_eval_limit(self) -> None:
        """Raise MaxFunctionEvalsReachedError once the evaluation budget is spent.

        max_evaluations bounds objective calls. max_steps bounds accepted optimiser steps and is
        enforced by scipy's maxiter (by _on_step for TNC, which has no step cap), not here. This
        guard is the backstop for a run whose line search keeps calling the objective without
        accepting a step.
        Raising rather than returning a sentinel keeps the partial trajectory intact
        for the truncated result.
        """
        if self.max_evaluations is not None and self.current_evaluation > self.max_evaluations:
            best = self._best_step()
            raise MaxFunctionEvalsReachedError(
                iteration=self.current_evaluation - 1,
                best_params=best.parameters,
                best_energy=float(best.result),
            )

    def _wall_time(self) -> float | None:
        """Seconds since minimize() started, cumulative.

        Cumulative rather than a per-row delta: the saved compute of stopping at step k is
        minimization_time - wall_time[k], the series is monotone, and deltas are recoverable by
        differencing.
        """
        if self._minimize_t0 is None:
            return None
        return time.perf_counter() - self._minimize_t0

    @staticmethod
    def _step_deltas(
        prev: VQEProcess | None, params: np.ndarray, energy: np.float64
    ) -> tuple[np.float64 | None, np.float64 | None, np.float64]:
        """(energy_delta, parameter_delta_norm, cumulative_min_energy) relative to `prev`.

        The first two are None only for the first row of a series. Shared by the evaluation and
        the step series so both define a delta identically.
        """
        if prev is None:
            return None, None, np.float64(energy)

        prev_min = prev.cumulative_min_energy
        return (
            np.float64(energy - prev.result),
            np.float64(np.linalg.norm(params - prev.parameters)),
            # fmin, not min: one row with an unknown energy must not blank the running minimum.
            np.float64(energy if prev_min is None else np.fmin(energy, prev_min)),
        )

    def _append_step_row(
        self,
        index: int,
        params: np.ndarray,
        energy: np.float64,
        std: np.float64,
        grad_norm: np.float64 | None = None,
    ) -> VQEProcess:
        """Append one row to step_process and return it.

        A step is a position in parameter space, not a measurement, so energy and std are the
        ones of the evaluation at that x rather than a second measurement.
        """
        energy_delta, parameter_delta_norm, cumulative_min_energy = self._step_deltas(
            self.step_process[-1] if self.step_process else None, params, energy
        )

        row = VQEProcess(
            iteration=index,
            parameters=np.array(params, copy=True),
            result=energy,
            std=std,
            energy_delta=energy_delta,
            parameter_delta_norm=parameter_delta_norm,
            cumulative_min_energy=cumulative_min_energy,
            wall_time=self._wall_time(),
            iteration_kind=ITERATION_KIND_STEP,
            grad_norm=grad_norm,
        )

        self.step_process.append(row)
        return row

    def _find_evaluation(self, x: np.ndarray) -> VQEProcess | None:
        """Latest evaluation row at exactly x, over the whole series, else None.

        A step's x was evaluated earlier in the line search, but not necessarily recently: with
        finite differences the accepted x sat up to 118 rows behind the callback (measured on TNC
        with 16 parameters), which is why this is an index and not a window over the last
        num_parameters + 2 rows.
        """
        return self._evaluations_by_x.get(self._x_key(x))

    @staticmethod
    def _x_key(x: np.ndarray) -> bytes:
        """Exact-x key: float64, C-contiguous, so two equal arrays give the same bytes."""
        return np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()

    def _on_step(self, intermediate_result) -> None:
        """scipy per-step callback: record the step, then run the step callbacks.

        The parameter name is load-bearing. scipy hands over an OptimizeResult only when the
        signature is exactly {'intermediate_result'}, otherwise a bare array (TNC always does).

        Energy comes from the OptimizeResult when it has one. Otherwise, and for the gradient
        norm always, it is read from the evaluation row recorded at exactly this x (indexed, not
        searched), so a bare array on the finite-difference path (where the last call is a probe
        at x + h e_n, not x) still finds its energy however far back that row sits. NaN and None
        only when no row at that x was ever recorded; nothing is recomputed.

        scipy's TNC has no step cap, so its `max_steps` is enforced here. trust-constr calls
        back once at x0 itself, which is not a step and is skipped. It is the first callback, so it
        is told apart by its position, not by its x: a rejected first trust-region step repeats x0
        and is a step.

        Raises:
            StopIteration: Re-raised from a step callback, or raised at the TNC step cap, so
                scipy ends the run (TNC lets it escape minimize(); _run_optimization catches it).
        """
        x = np.asarray(getattr(intermediate_result, 'x', intermediate_result), dtype=float)

        self._callbacks_seen += 1
        if self.optimizer == 'trust-constr' and self._callbacks_seen == 1:
            return

        fun = getattr(intermediate_result, 'fun', None)
        evaluated = self._find_evaluation(x)
        std = np.float64(np.nan) if evaluated is None else np.float64(evaluated.std)

        if fun is not None:
            energy = np.float64(fun)
        elif evaluated is not None:
            energy = np.float64(evaluated.result)
        else:
            energy = np.float64(np.nan)

            # Unreachable while every optimiser evaluates the accepted x. If it fires, the row's
            # energy is unknown, so say so once rather than writing a silent NaN.
            if not self._logged_unmatched_step:
                self.logger.warning(
                    f'No evaluation row at the parameters of step {self.current_step + 1}; '
                    'its energy is recorded as NaN.'
                )
                self._logged_unmatched_step = True

        self.current_step += 1
        row = self._append_step_row(
            self.current_step, x, energy, std, None if evaluated is None else evaluated.grad_norm
        )

        self.logger.debug(
            f'Steps done: {self.current_step:0{self.step_digits}d} [Step energy: {energy}]'
        )

        try:
            for callback in self.step_callbacks:
                callback(row)
        except StopIteration:
            self._stop_requested = True
            raise

        if (
            self.optimizer == 'TNC'
            and self.max_steps is not None
            and self.current_step >= self.max_steps
        ):
            self._stop_requested = True
            self._budget_stop = True
            raise StopIteration

    def _record_step(
        self,
        params,
        energy: np.float64,
        std: np.float64,
        *,
        grad_norm: np.float64 | None = None,
    ) -> np.float64:
        """Append one row for this objective call, advance the counter, and return energy.

        energy is electronic (Ha); the nuclear-repulsion offset lives on VQEResult, never on a
        row. Derived features compare against the previous row, so they only hold while one
        row is one objective call. The analytic objective passes its gradient norm as `grad_norm`.
        """
        energy_delta, parameter_delta_norm, cumulative_min_energy = self._step_deltas(
            self.vqe_process[-1] if self.vqe_process else None, params, energy
        )

        row = VQEProcess(
            iteration=self.current_evaluation,
            parameters=np.array(params, copy=True),
            result=energy,
            std=std,
            energy_delta=energy_delta,
            parameter_delta_norm=parameter_delta_norm,
            cumulative_min_energy=cumulative_min_energy,
            wall_time=self._wall_time(),
            iteration_kind=ITERATION_KIND_EVALUATION,
            grad_norm=grad_norm,
        )

        self.vqe_process.append(row)
        self._evaluations_by_x[self._x_key(row.parameters)] = row

        self.logger.debug(
            f'Evals. done: {self.current_evaluation:0{self.eval_digits}d} [Current cost: {energy}]'
        )

        self.current_evaluation += 1

        # scipy's callback never fires at x0, so x0 gets a step row built from the evaluation
        # that just landed. Every supported optimiser evaluates x0 first; if one did not, there
        # is no step-0 row rather than a wrong one.
        if not self.step_process and self._x0 is not None and np.array_equal(params, self._x0):
            self._append_step_row(0, params, np.float64(energy), std, grad_norm)

        return energy

    def compute_energy(self, params, ansatz, hamiltonian, estimator):
        """scipy objective callback: enforce the eval limit, evaluate <H>, record the step.

        MaxFunctionEvalsReachedError propagates through scipy; _run_optimization catches it.
        """
        self._enforce_eval_limit()
        pub = (ansatz, [hamiltonian], [params])
        result = estimator.run(pubs=[pub]).result()
        energy, std = result[0].data.evs[0], result[0].data.stds[0]
        return self._record_step(params, energy, std)

    def _fast_path_eligible(self) -> bool:
        """True when the analytic statevector path may replace the Aer path.

        The analytic path changes energies by at most about 1e-13 Ha. So it may only
        replace a run that already asked for exact, noiseless, local expectation values
        with a gradient optimizer.

        no_analytic forces the Aer path even when the run is otherwise eligible; it exists so
        a benchmark can measure the Aer exact CPU lane that the analytic path would replace.

        gpu is excluded even though the analytic path is faster. The analytic path runs on
        the host CPU, while vqe_runner reports backend_type='GPU' from the flag alone.

        Problems above FAST_PATH_MAX_QUBITS are excluded: the per-call sparse Hamiltonian
        in ReverseEstimatorGradient runs out of memory around 20 qubits.

        TODO: consider how to include gpu for this path also.
        """
        if self.no_analytic:
            return False

        # local is bool | None. "is True" rejects None, which means "not asked for".
        return (
            self.default_shots is None
            and self.optimizer in GRADIENT_OPTIMIZERS
            and not self.backend_config.noise
            and self.backend_config.local is True
            and not self.backend_config.gpu
            and self.qubit_op.num_qubits <= FAST_PATH_MAX_QUBITS
        )

    def _fast_path_objective(self, params, ansatz, hamiltonian) -> tuple[float, np.ndarray]:
        """scipy objective for via_statevector: returns (energy, gradient) in one call.

        Recorded std is 0.0, the same as the exact Aer estimator, so rows from both paths
        agree field by field.
        """
        self._enforce_eval_limit()
        energy = float(
            Statevector(ansatz.assign_parameters(params)).expectation_value(hamiltonian).real
        )

        gradient = np.asarray(
            self._gradient.run([ansatz], [hamiltonian], [params]).result().gradients[0],
            dtype=np.float64,
        )

        self._record_step(
            params,
            np.float64(energy),
            np.float64(0.0),
            grad_norm=np.float64(np.linalg.norm(gradient)),
        )
        return energy, gradient

    def _hessian_product(self, params, direction, ansatz, hamiltonian) -> np.ndarray:
        """scipy hessp for Newton-CG: the Hessian times `direction`, from two gradients.

        scipy's own estimate moves the parameters by 1.5e-8 times `direction`. Near a minimum the
        direction is short, so rounding hides the difference: the run then wastes hundreds of
        evaluations or stops far from the minimum. Here the move always has the same length.
        """
        length = np.linalg.norm(direction)
        move = HESSIAN_PRODUCT_STEP * direction / length
        _, ahead = self._fast_path_objective(params + move, ansatz, hamiltonian)
        _, behind = self._fast_path_objective(params - move, ansatz, hamiltonian)

        return np.asarray((ahead - behind) * length / (2 * HESSIAN_PRODUCT_STEP))

    def _prepare_circuit(self, backend):
        """Build and transpile the ansatz and Hamiltonian for the given backend.

        Returns:
            Tuple of (x0, ansatz_isa, hamiltonian_isa) where x0 contains the
            initial parameters and the _isa variants are the backend-compatible
            transpiled forms.
        """
        hamiltonian = self.qubit_op

        self.logger.info(f'Initializing the ansatz with {self.ansatz_reps} reps...')
        ansatz = self._build_ansatz(hamiltonian.num_qubits)
        self.logger.info('Ansatz initialized.')

        x0 = self._compute_initial_parameters(ansatz)
        self.logger.debug(f'Initial ansatz parameters:\n\n{x0}\n')

        self.logger.info('Optimizing ansatz and hamiltonian...')
        ansatz_isa, hamiltonian_isa = self._optimize_circuits(ansatz, hamiltonian, backend)
        self.logger.info('Ansatz and hamiltonian optimized.')

        return x0, ansatz_isa, hamiltonian_isa

    def _build_init_data(
        self, backend_name, ansatz_isa, hamiltonian_isa, x0, exact_estimator=False
    ):
        """Construct and store VQEInitialData on self.init_data."""
        self.init_data = VQEInitialData(
            backend=backend_name,
            num_qubits=hamiltonian_isa.num_qubits,
            hamiltonian=hamiltonian_isa.to_list(),
            num_parameters=ansatz_isa.num_parameters,
            initial_parameters=x0,
            optimizer=self.optimizer,
            ansatz=ansatz_isa,
            ansatz_reps=self.ansatz_reps,
            noise_backend=self.backend_config.noise if self.backend_config.noise else 'undef',
            default_shots=self.default_shots,
            seed=self.seed,
            init_strategy=self.effective_init_strategy,
            ansatz_name=self.ansatz_type,
            exact_estimator=exact_estimator,
        )

    def _run_optimization(
        self, ansatz_isa, hamiltonian_isa, estimator, x0, *, analytic: bool = False
    ) -> VQEResult:
        """Run scipy minimize; a hard-limit abort in the objective still yields a result.

        analytic picks the objective, its arguments and the gradient source together, so a
        caller cannot mix them up. compute_energy takes the estimator; _fast_path_objective
        does not and returns its own gradient. Both paths build the same partial VQEResult
        on MaxFunctionEvalsReachedError.

        Raises:
            ValueError: If both `max_steps` and `convergence_threshold` are set
                (mutually exclusive, enforced by `OptimizerConfig`).
        """
        optimization_params, minimize_tol = get_optimizer_configuration(
            optimizer=self.optimizer,
            max_steps=self.max_steps,
            max_evaluations=self.max_evaluations,
            convergence_threshold=self.convergence_threshold,
            num_parameters=len(x0),
        )

        self.logger.debug(f'Optimization params: {optimization_params}')
        if minimize_tol is not None:
            self.logger.debug(f'Minimize tolerance: {minimize_tol}')

        if self.convergence_threshold:
            self.logger.info(
                f'Starting VQE optimization with convergence threshold {self.convergence_threshold}'
            )
        elif self.max_steps is not None or self.max_evaluations is not None:
            self.logger.info(
                f'Starting VQE optimization with max_steps={self.max_steps}, '
                f'max_evaluations={self.max_evaluations}'
            )
        else:
            self.logger.info('Starting VQE optimization with default settings')

        self._x0 = np.asarray(x0, dtype=float)
        truncated = None
        res = None
        with Timer() as t:
            self._minimize_t0 = time.perf_counter()

            try:
                # With analytic False scipy estimates any gradient it needs by finite
                # differences, and gradient-free optimizers ignore it without a warning.
                # So one call serves both paths.
                objective = self._fast_path_objective if analytic else self.compute_energy
                minimize_args = (
                    (ansatz_isa, hamiltonian_isa)
                    if analytic
                    else (ansatz_isa, hamiltonian_isa, estimator)
                )

                res = minimize(
                    objective,
                    x0,
                    args=minimize_args,
                    jac=analytic,
                    # Newton-CG runs only on the analytic path
                    hessp=self._hessian_product if self.optimizer == 'Newton-CG' else None,
                    method=self.optimizer,
                    options=optimization_params,
                    tol=minimize_tol,
                    callback=self._on_step,
                )
            except MaxFunctionEvalsReachedError as e:
                truncated = e
            except StopIteration:
                # TNC lets a callback's StopIteration escape minimize(); the other optimisers
                # absorb it and return. Only a stop our own callbacks asked for is swallowed.
                if not self._stop_requested:
                    raise

        if truncated is not None:
            self.logger.info(
                f'Hard evaluation limit reached after {truncated.iteration} function evaluations '
                # max_evaluations, not max_steps: only the compute_energy guard raises this.
                f'(limit: {self.max_evaluations}):'
            )
            result = self._build_result(STOP_REASON_MAX_EVALUATIONS, False, t.elapsed)
            self._log_outcome(result)
            return result

        if res is None and self._stop_requested:
            stop_reason = self._classify_stop(False, None, None)
            result = self._build_result(stop_reason, False, t.elapsed)

            self.logger.info(
                f'{"Step budget reached" if self._budget_stop else "Step callback stopped the run"}'
                f' after {len(self.vqe_process)} function evaluations and {self.current_step} '
                'steps:'
            )
            self._log_outcome(result)
            return result

        # Past the two returns above, minimize() completed normally, so res is set.
        if res is None:
            raise RuntimeError('Optimization produced no result (minimize did not run).')

        # A stop the package asked for is never a success, whatever the optimiser says.
        success = bool(res.success) and not self._stop_requested

        # The limits scipy was actually given, not the configured budgets: in convergence mode
        # max_steps is None while scipy still stops at its own maxiter (COBYLA 1000, SLSQP 100,
        # BFGS 1000, L-BFGS-B 15000), and that stop is a budget hit too.
        stop_reason = self._classify_stop(
            success,
            step_limit(self.optimizer, optimization_params, self.max_steps),
            optimization_params.get('maxfun', self.max_evaluations),
        )
        result = self._build_result(stop_reason, success, t.elapsed, res)
        self._log_scipy_counts(res, result)

        evaluations = len(self.vqe_process)
        if self.convergence_threshold:
            if success:
                self.logger.info(
                    f'VQE converged after {evaluations} evaluations over {self.current_step} '
                    f'steps (threshold: {self.convergence_threshold}):'
                )
            else:
                self.logger.info(
                    f'VQE stopped after {evaluations} evaluations over {self.current_step} '
                    'steps - convergence not achieved:'
                )
        else:
            self.logger.info(
                f'VQE completed {evaluations} evaluations over {self.current_step} steps:'
            )

        self._log_outcome(result)
        return result

    def _log_scipy_counts(self, res: OptimizeResult, result: VQEResult) -> None:
        """Say once, at INFO, when scipy counted differently from what the run recorded.

        scipy's own nfev and nit differ per optimiser (Newton-CG's nfev leaves out the calls of
        _hessian_product, trust-constr and Nelder-Mead start nit at one), so the result stores the
        recorded counts and this line keeps scipy's for anyone comparing with a bare scipy run.
        """
        scipy_nfev = getattr(res, 'nfev', None)
        scipy_nit = getattr(res, 'nit', None)
        if scipy_nfev in (None, result.nfev) and scipy_nit in (None, result.nit):
            return

        self.logger.info(
            f'scipy counted nfev={scipy_nfev} and nit={scipy_nit}; the run recorded '
            f'{result.nfev} evaluations and {result.nit} steps, which are the counts stored.'
        )

    def via_ibmq(self, backend) -> VQEResult:
        """Run the VQE simulation on IBM Quantum backend."""
        x0, ansatz_isa, hamiltonian_isa = self._prepare_circuit(backend)
        self._build_init_data(backend.name, ansatz_isa, hamiltonian_isa, x0)

        self.logger.info('Opening a session...')
        with Session(backend=backend) as session:
            estimator = EstimatorV2(mode=session)
            estimator.options.update(default_shots=self.default_shots)
            result = self._run_optimization(ansatz_isa, hamiltonian_isa, estimator, x0)

        self.logger.info('Session closed.')
        self.logger.info(
            f'Calculations on quantum hardware via IBMQ completed in {result.minimization_time:.6f} seconds.'
        )
        return result

    def via_aer(self, backend) -> VQEResult:
        """Run the VQE simulation via Aer simulator.

        When default_shots is None, uses qiskit_aer.primitives.EstimatorV2 with
        default_precision=0.0: exact expectation values, no shot noise. A noise model on
        the backend still applies. Otherwise uses qiskit_ibm_runtime.EstimatorV2 in local
        mode with the specified shot count.
        """
        x0, ansatz_isa, hamiltonian_isa = self._prepare_circuit(backend)

        exact = self.default_shots is None
        self._build_init_data(backend.name, ansatz_isa, hamiltonian_isa, x0, exact_estimator=exact)

        if exact:
            # from_backend, not AerEstimatorV2(): the bare constructor spins up its own
            # default AerSimulator and would drop the configured method, noise model and GPU.
            estimator = AerEstimatorV2.from_backend(backend, options={'default_precision': 0.0})

            self.logger.info(
                f'Using exact Aer estimator on {backend.name} '
                '(default_precision=0.0, no shot noise).'
            )
        else:
            estimator = EstimatorV2(mode=backend)
            estimator.options.default_shots = self.default_shots

        result = self._run_optimization(ansatz_isa, hamiltonian_isa, estimator, x0)

        self.logger.info(
            f'Simulation via Aer completed in {result.minimization_time:.6f} seconds, '
            # Step rows, not steps: row 0 holds x0, so the count is one above the accepted steps.
            f'{len(result.iteration_list)} evaluations and {len(result.step_list)} step rows.'
        )
        return result

    def via_statevector(self) -> VQEResult:
        """Run VQE on an exact statevector with analytic gradients.

        No backend, no transpilation and no sampling. The ansatz and the Hamiltonian stay
        logical. Transpiling would give the same gradient on a relabelled circuit, and it
        would add optimization_level and seed_transpiler to what decides a trajectory.
        """
        ansatz = self._build_ansatz(self.qubit_op.num_qubits)
        x0 = self._compute_initial_parameters(ansatz)

        self._build_init_data(FAST_PATH_BACKEND, ansatz, self.qubit_op, x0, exact_estimator=True)

        self.logger.info(
            f'Analytic-gradient statevector path: {self.qubit_op.num_qubits} qubits, '
            f'{ansatz.num_parameters} parameters, optimizer {self.optimizer}.'
        )

        # The estimator is None on purpose: with analytic=True it is not passed to scipy.
        # It stays a positional argument so all three paths share one signature.
        result = self._run_optimization(ansatz, self.qubit_op, None, x0, analytic=True)

        self.logger.info(
            f'Analytic path completed in {result.minimization_time:.6f} seconds, '
            # Step rows, not steps: row 0 holds x0, so the count is one above the accepted steps.
            f'{len(result.iteration_list)} evaluations and {len(result.step_list)} step rows.'
        )
        return result

    def _warn_unused_backend_options(self) -> None:
        """Warn once when the analytic path ignores a simulation method or optimisation level.

        The analytic path builds no backend and transpiles nothing, so both settings are dropped
        silently unless said here. Only a value that differs from its default is worth a line.
        """
        defaults = DEFAULTS['backend']
        ignored = []
        if self.backend_config.simulation_method not in (None, defaults['method']):
            ignored.append(f'--simulation-method {self.backend_config.simulation_method}')
        if self.optimization_level != defaults['optimization_level']:
            ignored.append(f'--optimization-level {self.optimization_level}')

        if ignored:
            self.logger.warning(
                f'{" and ".join(ignored)} do not apply to the analytic path, which uses no '
                'backend and does not transpile. Pass --no-analytic to run the Aer path, which '
                'uses them.'
            )

    def solve(self) -> VQEResult:
        """Run the VQE simulation and return the result.

        Raises InvalidSolverConfigError before any compute in two cases, checked in this order.
        Newton-CG on a run the analytic path cannot take: Newton-CG needs an analytic gradient
        and scipy rejects it without one.

        Any other gradient optimizer paired with sampled shots: finite-difference gradients
        of a sampled energy aren't helpful.

        Otherwise dispatches, in priority order, to the analytic statevector path, Aer, then IBMQ.
        """
        self.current_evaluation = 1
        self.current_step = 0
        self.vqe_process = []
        self.step_process = []

        # The exact-x index is derived from vqe_process, so it resets with it. Left in place, a
        # second solve() would join its step rows to the first run's evaluations.
        self._evaluations_by_x = {}

        self._logged_unmatched_step = False
        self._callbacks_seen = 0
        self._stop_requested = False
        self._budget_stop = False

        eligible = self._fast_path_eligible()

        if self.optimizer == 'Newton-CG' and not eligible:
            # Only the analytic path passes a gradient function to scipy. Elsewhere scipy
            # would stop with 'Jacobian is required for Newton-CG method'.
            raise InvalidSolverConfigError(
                'Optimizer Newton-CG needs an analytic gradient. Only an exact, local, noiseless, '
                f'non-GPU run of at most {FAST_PATH_MAX_QUBITS} qubits provides one. Use --exact '
                'on a local run without --noise or --gpu, or pick another optimizer '
                '(--optimizer L-BFGS-B, BFGS or COBYLA).'
            )

        if self.default_shots is not None and self.optimizer in GRADIENT_OPTIMIZERS:
            # Finite differences over shot noise give noise gradients. scipy's first line search
            # then fails and it returns nit=0 with success=True: a wrong energy marked converged.
            raise InvalidSolverConfigError(
                f'Optimizer {self.optimizer} needs a gradient, but default_shots='
                f'{self.default_shots} samples the objective. Finite-difference gradients of a '
                'sampled energy are meaningless and scipy reports nit=0 with success=True. '
                'Use exact expectation values (--exact) or a gradient-free optimizer '
                '(--optimizer COBYLA).'
            )

        if eligible:
            self._warn_unused_backend_options()
            return self.via_statevector()

        n_qubits = self.qubit_op.num_qubits
        if n_qubits > FAST_PATH_MAX_QUBITS and self.optimizer in GRADIENT_OPTIMIZERS:
            self.logger.info(
                f'{n_qubits} qubits is above the analytic-path limit of {FAST_PATH_MAX_QUBITS}; '
                'using the Aer path with finite-difference gradients.'
            )

        backend = self.get_backend()
        return self.via_aer(backend) if isinstance(backend, AerBackend) else self.via_ibmq(backend)
