"""Records of a VQE run.

Energies come in two kinds, both in Hartree. The electronic energy is what the optimiser
minimises: `VQEProcess.result` and `VQEResult.minimum`. The total energy adds two constants to
it, the nuclear repulsion and the energy of the frozen core; `VQEResult.total_energy` adds them.
"""

from dataclasses import dataclass, field

import numpy as np
from qiskit.circuit import QuantumCircuit

from quantum_pipeline.structures.molecule import MoleculeInfo


@dataclass
class VQEInitialData:
    backend: str
    num_qubits: int
    hamiltonian: np.ndarray
    num_parameters: int
    initial_parameters: np.ndarray
    noise_backend: str
    optimizer: str
    ansatz: QuantumCircuit
    ansatz_reps: int
    default_shots: int | None
    seed: int | None = None
    init_strategy: str = 'random'
    ansatz_name: str = 'EfficientSU2'
    exact_estimator: bool = False
    # width in radians of the random push from the Hartree-Fock start;
    # None for a random start.
    init_sigma: float | None = None


# One objective call.
# Rows written before iteration_kind existed are all of this kind.
ITERATION_KIND_EVALUATION = 'evaluation'
# One accepted optimiser step.
# Index 0 is x0 - scipy's callback never fires for this.
ITERATION_KIND_STEP = 'step'

# stop_reason is one of these values:
# it's selected by the solver from its counters and the optimiser's success flag,
# not from the optimizer's message text

# Optimizer's own convergence test passed (doesn't imply a result close to FCI).
STOP_REASON_CONVERGED = 'CONVERGED'
# The step limit was reached without convergence.
# For COBYLA the limit counts objective calls.
STOP_REASON_MAX_STEPS = 'MAX_STEPS_REACHED'
# The evaluation limit was reached without convergence:
# - the solver's guard,
# - or the optimiser's own cap ended the run.
STOP_REASON_MAX_EVALUATIONS = 'MAX_EVALUATIONS_REACHED'
# A step callback stopped the run.
STOP_REASON_CALLBACK_STOP = 'CALLBACK_STOP'
# The optimiser reported failure with no limit reached, for example a loss of precision.
STOP_REASON_OPTIMIZER_STOPPED = 'OPTIMIZER_STOPPED'


@dataclass
class VQEProcess:
    iteration: int
    parameters: np.ndarray
    result: np.float64
    std: np.float64
    energy_delta: np.float64 | None = None
    parameter_delta_norm: np.float64 | None = None
    cumulative_min_energy: np.float64 | None = None
    # seconds since minimize() started, cumulative
    wall_time: float | None = None
    iteration_kind: str = ITERATION_KIND_EVALUATION
    # gradient norm at this row's parameters, when the gradient was analytic
    grad_norm: np.float64 | None = None


@dataclass
class VQEResult:
    initial_data: VQEInitialData
    iteration_list: list[VQEProcess]
    minimum: np.float64
    optimal_parameters: np.ndarray
    maxcv: np.float64 | None
    minimization_time: np.float64
    nuclear_repulsion_energy: np.float64 | None = None
    # False if the package ended the run, whatever the optimiser would have reported.
    success: bool | None = None
    # Energy evaluations of the run: the length of iteration_list, for every optimiser.
    nfev: int | None = None
    # Optimiser steps: the length of step_list less the x0 row, for every optimiser.
    nit: int | None = None
    # One of the STOP_REASON_* values.
    stop_reason: str | None = None
    # One row per accepted optimiser step, index 0 = x0, apart from iteration_list.
    step_list: list[VQEProcess] = field(default_factory=list)
    # True exactly when stop_reason is a limit (steps or evaluations).
    budget_hit: bool | None = None
    # The optimiser's own message, verbatim;
    # None when the optimiser never returned.
    optimizer_message: str | None = None
    # `iteration` of the evaluation row that gave `minimum`:
    # the lowest energy over all evaluation rows, the first of them on a tie.
    # After an evaluation limit this row can lie beyond the last step row,
    # no step row need reach the minimum.
    minimum_evaluation: int | None = None
    # Energy of the frozen core orbitals.
    # None - no core was frozen; 0.0 - the molecule has no core orbital to freeze.
    core_energy: np.float64 | None = None

    @property
    def energy_offset(self) -> np.float64:
        """Nuclear repulsion plus frozen core, in Ha; a missing one counts as zero."""
        constants = (self.nuclear_repulsion_energy, self.core_energy)
        return np.float64(sum(c for c in constants if c is not None))

    @property
    def total_energy(self) -> np.float64:
        """Electronic minimum plus nuclear repulsion plus frozen core, in Ha."""
        return self.minimum + self.energy_offset


@dataclass
class VQEDecoratedResult:
    vqe_result: VQEResult
    molecule: MoleculeInfo
    basis_set: str
    hamiltonian_time: np.float64
    mapping_time: np.float64
    vqe_time: np.float64
    total_time: np.float64
    molecule_id: int
    # Bond-stretch factor already applied to molecule.coords; 1.0 = the data file's geometry.
    geometry_scale: float = 1.0
    # Total energies in Ha to compare the result with, for the orbitals the run solved.
    # exact_energy is None when the problem was too large to solve exactly.
    hf_energy: float | None = None
    mp2_energy: float | None = None
    exact_energy: float | None = None
    # The circuit at the reported parameters, computed without sampling or noise. None when the state
    # was not computed.
    # Total energy in Ha: on an exact run the same as total_energy.
    state_energy: float | None = None
    # Mean number of electrons in that state; those in a frozen core are not counted.
    n_particles_expect: float | None = None
    # True when that is not the molecule's own number: the energy is then not one of this molecule.
    sector_drift: bool | None = None
    # What state_energy means for the molecule; see structures/outcome.py.
    outcome_class: str | None = None
    variational_violation: bool | None = None
    fcr: float | None = None

    # performance monitoring data (optional)
    performance_start: dict | None = None
    performance_end: dict | None = None

    def get_performance_delta(self) -> dict:
        """Calculate performance metrics delta between start and end snapshots."""
        if not (self.performance_start and self.performance_end):
            return {}

        try:
            delta = {}

            # system performance
            start_sys = self.performance_start.get('system', {})
            end_sys = self.performance_end.get('system', {})

            # cpu metrics
            start_cpu = start_sys.get('cpu', {})
            end_cpu = end_sys.get('cpu', {})
            if start_cpu.get('percent') is not None and end_cpu.get('percent') is not None:
                delta['cpu_usage_delta'] = end_cpu['percent'] - start_cpu['percent']

            # memory metrics
            start_mem = start_sys.get('memory', {})
            end_mem = end_sys.get('memory', {})
            if start_mem.get('used') is not None and end_mem.get('used') is not None:
                delta['memory_usage_delta'] = end_mem['used'] - start_mem['used']
                delta['memory_usage_delta_gb'] = delta['memory_usage_delta'] / (1024**3)

            # gpu metrics
            start_gpu = self.performance_start.get('gpu', [])
            end_gpu = self.performance_end.get('gpu', [])
            if start_gpu and end_gpu:
                gpu_deltas = []
                for i, (start_g, end_g) in enumerate(zip(start_gpu, end_gpu, strict=False)):
                    if isinstance(start_g, dict) and isinstance(end_g, dict):
                        gpu_delta = {}
                        for metric in ['utilization_gpu', 'utilization_memory', 'power_draw']:
                            if start_g.get(metric) is not None and end_g.get(metric) is not None:
                                gpu_delta[f'{metric}_delta'] = end_g[metric] - start_g[metric]
                        if gpu_delta:
                            gpu_delta['gpu_index'] = i
                            gpu_deltas.append(gpu_delta)
                if gpu_deltas:
                    delta['gpu_deltas'] = gpu_deltas

            # vqe timing
            delta['vqe_total_time'] = float(self.total_time)
            delta['container_type'] = self.performance_start.get('container_type', 'unknown')

            return delta

        except Exception as e:
            return {'error': str(e)}
