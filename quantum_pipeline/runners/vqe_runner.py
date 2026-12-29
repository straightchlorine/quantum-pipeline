from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from pyscf import lib as pyscf_lib
from pyscf import mcscf

from quantum_pipeline.circuits import HFData
from quantum_pipeline.configs.constants import FINAL_STATE_MAX_QUBITS, SECTOR_DRIFT_TOLERANCE
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.drivers.basis_sets import validate_basis_set
from quantum_pipeline.drivers.geometry import scale_geometry
from quantum_pipeline.drivers.hartree_fock import (
    active_integrals,
    count_core_orbitals,
    exact_energy,
    mp2_energy,
    run_hartree_fock,
)
from quantum_pipeline.drivers.molecule_loader import load_molecule, load_molecule_names
from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.monitoring import get_performance_monitor
from quantum_pipeline.report.report_generator import ReportGenerator
from quantum_pipeline.runners.runner import Runner
from quantum_pipeline.solvers.optimizer_config import OptimizerConfigFactory
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError, VQESolver, resolve_start
from quantum_pipeline.stream.kafka_interface import KafkaProducerError, VQEKafkaProducer
from quantum_pipeline.stream.serialization.interfaces.vqe import VQEDecoratedResultInterface
from quantum_pipeline.structures.outcome import Outcome, judge
from quantum_pipeline.structures.vqe_observation import VQEDecoratedResult
from quantum_pipeline.utils.schema_registry import SchemaRegistry
from quantum_pipeline.utils.timer import Timer
from quantum_pipeline.visual.ansatz import AnsatzViewer

if TYPE_CHECKING:
    from quantum_pipeline.drivers.hartree_fock import ElectronicIntegrals
    from quantum_pipeline.structures.molecule import MoleculeInfo
    from quantum_pipeline.structures.vqe_observation import VQEResult

# Local dead-letter directory for results that failed to reach Kafka.
UNDELIVERED_DIR = Path('gen/undelivered')

# hf_deviation_score scaling (see VQERunner._collect_hf_deviation_metrics).
_HA_TO_MILLIHARTREE = 1000.0
_LOG_DECADES_TO_ZERO = 5.0  # ~5 decades of mHa deviation spans the full 100..0 range


def _steps_count(result: VQEResult) -> int:
    """Accepted optimiser steps: row 0 of step_list is x0, not a step."""
    return max(len(result.step_list) - 1, 0)


class VQERunOutput(NamedTuple):
    """Per-molecule outputs of run_vqe, returned instead of being stashed on self."""

    result: VQEResult
    hamiltonian_time: float
    mapping_time: float
    vqe_time: float
    hf_reference_energy: float | None
    mp2_energy: float | None = None
    exact_energy: float | None = None
    state_energy: float | None = None
    n_particles_expect: float | None = None
    sector_drift: bool | None = None


class VQERunner(Runner):
    """Drives a batch of molecules from file through Hamiltonian, VQE, streaming and report."""

    def __init__(
        self,
        filepath: str,
        basis_set: str = 'sto3g',
        *,
        max_steps: int | None = None,
        convergence_threshold: float | None = None,
        max_evaluations: int | None = None,
        optimizer: str = 'COBYLA',
        ansatz_reps: int = 3,
        ansatz_type: str = 'EfficientSU2',
        default_shots: int | None = 1024,
        no_analytic: bool = False,
        seed: int | None = None,
        init_strategy: str | None = None,
        init_sigma: float | None = None,
        freeze_core: bool = False,
        report: bool = False,
        kafka: bool = False,
        kafka_config: ProducerConfig | None = None,
        backend_config: BackendConfig | None = None,
        molecule_index: int | None = None,
        max_iterations: int | None = None,
        geometry_scale: float = 1.0,
    ) -> None:
        """Build a runner.

        Everything after `basis_set` is keyword-only, the budgets included: an old positional call
        that meant evaluations by its third argument now fails instead of meaning steps.
        """
        super().__init__()
        if max_iterations is not None:
            if max_steps is not None:
                raise InvalidSolverConfigError(
                    'max_iterations is a deprecated alias for max_steps; pass one.'
                )

            self.logger.warning('max_iterations is deprecated; use max_steps.')
            max_steps = max_iterations

        # None is a real budget only in convergence mode - no step cap.
        # Bbare runner outside that mode takes the project default, as the CLI does.
        if max_steps is None and convergence_threshold is None:
            max_steps = DEFAULTS['max_steps']

        for name, value in (('max_steps', max_steps), ('max_evaluations', max_evaluations)):
            if value is None:
                continue

            # A --load file or the Python API never passes through the CLI's positive_int.
            if isinstance(value, bool) or not isinstance(value, int):
                raise InvalidSolverConfigError(f'{name} must be an int, got {value!r}')
            if value < 1:
                raise InvalidSolverConfigError(f'{name} must be at least 1, got {value}')

        self.filepath = filepath
        self.molecule_index = molecule_index
        self.basis_set = basis_set

        # checked here, not in the parser: a --load file and the Python API skip the parser
        if (
            isinstance(geometry_scale, bool)
            or not isinstance(geometry_scale, (int, float))
            or not 0.1 <= geometry_scale <= 10.0
        ):
            raise InvalidSolverConfigError(
                f'geometry_scale must be a number in [0.1, 10.0], got {geometry_scale!r}'
            )

        # float: a config file can hold 1, which would get its own metric label next to 1.0
        self.geometry_scale = float(geometry_scale)
        self.max_steps = max_steps

        self.ansatz_reps = ansatz_reps
        self.ansatz_type = ansatz_type
        self.optimizer = optimizer
        self.default_shots = default_shots
        self.no_analytic = no_analytic

        self.convergence_threshold = convergence_threshold
        self.max_evaluations = max_evaluations
        self.seed = seed
        self.init_strategy, self.init_sigma = resolve_start(ansatz_type, init_strategy, init_sigma)
        self.freeze_core = freeze_core

        # A bad optimiser name or budget fails here, not once per molecule inside the loop.
        # Only config errors are converted: InvalidSolverConfigError is re-raised by run().
        try:
            OptimizerConfigFactory.create_config(
                optimizer,
                max_steps=max_steps,
                max_evaluations=max_evaluations,
                convergence_threshold=convergence_threshold,
            )
        except ValueError as e:
            raise InvalidSolverConfigError(str(e)) from e

        self.report = report
        if self.report:
            self.report_gen = ReportGenerator()

        self.kafka = kafka
        if self.kafka:
            # fills in the defaults in case no config
            self.kafka_config = kafka_config or ProducerConfig.from_dict({})

        # backend_config is the single source of truth; fall back to the project
        # defaults (statevector method, gpu_opts, ...) when the caller passes none.
        self.backend_config = (
            backend_config
            if backend_config is not None
            else BackendConfig.default_backend_config()
        )

        # A config may leave optimization_level unset; fall back to VQESolver's default of 3.
        self.optimization_level = (
            self.backend_config.optimization_level
            if self.backend_config.optimization_level is not None
            else 3
        )

        # molecule results
        self.run_results: list[VQEDecoratedResult] = []

        # indices whose results failed to reach Kafka (spooled to disk)
        self._undelivered: list[int] = []

        # indices whose computation raised;
        # the batch carries on and run() raises once every molecule has been attempted.
        self._failed: list[int] = []

        # lazy-created shared Kafka producer
        self._producer: VQEKafkaProducer | None = None

        self.performance_monitor = get_performance_monitor()

    @property
    def max_iterations(self) -> int | None:
        """Deprecated read alias for ``max_steps``.

        Read-only: a write cannot say whether the caller means steps or evaluations, and the two
        budgets are separate now.
        """
        return self.max_steps

    @staticmethod
    def default_backend() -> BackendConfig:
        return BackendConfig.default_backend_config()

    def load_molecules(self) -> list[MoleculeInfo]:
        """Load molecule data and validate the basis set."""
        self.logger.info(f'Loading molecule data from {self.filepath}')
        molecules = load_molecule(self.filepath)
        self.molecule_names = load_molecule_names(self.filepath)
        validate_basis_set(self.basis_set)
        return molecules

    def provide_hamiltonian(self, molecule: MoleculeInfo) -> tuple[ElectronicIntegrals, HFData]:
        """Return the integrals to solve and the Hartree-Fock data that belongs to them.

        With freeze_core both describe the orbitals left after freezing the core.
        """
        # SCF and integral transforms sum (threaded) in a timing-dependent order, so two builds of
        # one molecule differ in the last bits.
        # One OpenMP thread, for these calls only, fixes this.
        with pyscf_lib.with_omp_threads(1):
            mean_field = run_hartree_fock(molecule, self.basis_set)

            # PySCF does not raise, and every number below would come from a wrong starting point
            if not mean_field.converged:
                raise ValueError(
                    f'Hartree-Fock did not converge for {molecule.symbols} in {self.basis_set} '
                    f'at geometry scale {self.geometry_scale}'
                )

            num_core = count_core_orbitals(molecule.symbols) if self.freeze_core else 0
            num_spatial_orbitals = mean_field.mo_coeff.shape[1] - num_core
            num_electrons = mean_field.mol.nelectron - 2 * num_core

            # with nothing left to solve the run would return 0.0 Ha as if it were a result;
            # with fewer electrons than unpaired ones the core was not full
            if num_spatial_orbitals < 1 or num_electrons < max(1, mean_field.mol.spin):
                raise ValueError(
                    f'Active space for {molecule.symbols} is empty with freeze_core='
                    f'{self.freeze_core}: {num_electrons} electrons in '
                    f'{num_spatial_orbitals} orbitals'
                )

            active = mcscf.CASCI(mean_field, num_spatial_orbitals, num_electrons)
            integrals, constant = active_integrals(active)
            mp2 = mp2_energy(mean_field, num_core)

        nuclear_repulsion_energy = float(mean_field.mol.energy_nuc())
        hf_data = HFData(
            num_particles=active.nelecas,
            num_spatial_orbitals=num_spatial_orbitals,
            reference_energy=float(mean_field.e_tot),
            nuclear_repulsion_energy=nuclear_repulsion_energy,
            core_energy=constant - nuclear_repulsion_energy if self.freeze_core else None,
            mp2_energy=mp2,
        )
        if self.freeze_core:
            self.logger.info(
                f'Frozen core: {2 * num_spatial_orbitals} qubits and {num_electrons} electrons '
                'left to solve.'
            )

        self.logger.debug(f'Nuclear repulsion energy: {nuclear_repulsion_energy:.8f} Ha')

        return integrals, hf_data

    def _exact_total_energy(self, integrals: ElectronicIntegrals, hf_data: HFData) -> float | None:
        """The energy a perfect run would report, or None if it cannot be computed."""
        electronic = exact_energy(integrals, sum(hf_data.num_particles))
        if electronic is None:
            self.logger.info(
                'Exact energy: not available, the problem is too large or did not converge.'
            )
            return None

        constants = (hf_data.nuclear_repulsion_energy, hf_data.core_energy)
        exact = electronic + sum(c for c in constants if c is not None)
        self.logger.info(f'Exact energy: {exact:.6f} Ha')
        return exact

    def run_vqe(self, molecule: MoleculeInfo, backend_config: BackendConfig) -> VQERunOutput:
        """Prepare and run the VQE algorithm."""

        self.logger.info('Generating hamiltonian based on the molecule...')
        with Timer() as t:
            integrals, hf_data = self.provide_hamiltonian(molecule)

        hamiltonian_time = t.elapsed
        hf_reference_energy = hf_data.reference_energy
        self.logger.info(f'Hamiltonian generated in {hamiltonian_time:.6f} seconds.')
        if hf_reference_energy is not None:
            self.logger.info(f'HF reference energy: {hf_reference_energy:.6f} Ha')

        # outside the timer: the run does not need it
        exact = self._exact_total_energy(integrals, hf_data)

        mapper = JordanWignerMapper()

        self.logger.info('Mapping the Hamiltonian to qubits')
        with Timer() as t:
            qubit_op = mapper.map(integrals)

        mapping_time = t.elapsed
        self.logger.info(f'Problem mapped to qubits in {mapping_time:.6f} seconds.')

        self.logger.info('Running VQE procedure...')
        with Timer() as t:
            solver = VQESolver(
                qubit_op=qubit_op,
                backend_config=backend_config,
                max_steps=self.max_steps,
                optimization_level=self.optimization_level,
                optimizer=self.optimizer,
                ansatz_reps=self.ansatz_reps,
                ansatz_type=self.ansatz_type,
                default_shots=self.default_shots,
                no_analytic=self.no_analytic,
                convergence_threshold=self.convergence_threshold,
                seed=self.seed,
                init_strategy=self.init_strategy,
                init_sigma=self.init_sigma,
                # ceiling on objective calls (see VQESolver._enforce_eval_limit)
                max_evaluations=self.max_evaluations,
                # 'hf' init needs hf_data; ExcitationPreserving requires it structurally.
                # Other ansatze never read it.
                hf_data=hf_data,
            )
            result = solver.solve()

        vqe_time = t.elapsed
        self.logger.info(f'VQE procedure completed in {vqe_time:.6f} seconds')

        return VQERunOutput(
            result=result,
            hamiltonian_time=hamiltonian_time,
            mapping_time=mapping_time,
            vqe_time=vqe_time,
            hf_reference_energy=hf_reference_energy,
            mp2_energy=hf_data.mp2_energy,
            exact_energy=exact,
            **self._describe_final_state(solver, result, sum(hf_data.num_particles)),
        )

    def _describe_final_state(
        self, solver: VQESolver, result: VQEResult, num_electrons: int
    ) -> dict[str, Any]:
        """The fields of VQERunOutput about the final state; empty when it was not computed."""
        try:
            state = solver.final_state(result)
        except Exception as e:
            # the run itself is done and must not be lost
            self.logger.warning(f'Could not compute the final state: {e}')
            return {}

        if state is None:
            self.logger.info(
                f'Final state: not computed above {FINAL_STATE_MAX_QUBITS} qubits, so no outcome.'
            )
            return {}

        energy, electrons = state
        drifted = abs(electrons - num_electrons) > SECTOR_DRIFT_TOLERANCE
        if drifted:
            self.logger.warning(
                f'The final state has {electrons:.2f} electrons instead of {num_electrons}: '
                'its energy does not belong to this molecule.'
            )

        return {
            'state_energy': energy + float(result.energy_offset),
            'n_particles_expect': electrons,
            'sector_drift': drifted,
        }

    def _log_outcome(self, run: VQERunOutput, outcome: Outcome) -> None:
        """Log the difference to the exact energy, the noiseless energy and the outcome."""
        reported = float(run.result.total_energy)
        if run.exact_energy is not None:
            above = (reported - run.exact_energy) * _HA_TO_MILLIHARTREE
            self.logger.info(f'Difference to the exact energy: {above:+.3f} mHa')

        # sampled and noisy runs report another energy than their state has
        if run.state_energy is not None and abs(run.state_energy - reported) > 1e-6:
            self.logger.info(f'Energy of the final state without noise: {run.state_energy:.8f} Ha')

        if outcome.variational_violation:
            self.logger.warning('Outcome: invalid, the final state lies below the exact energy')
        elif outcome.outcome_class is not None:
            share = '' if outcome.fcr is None else f', {outcome.fcr:.1%} of the correlation energy'
            self.logger.info(f'Outcome: {outcome.outcome_class}{share}')

    def _collect_hf_deviation_metrics(
        self, molecule_name: str, result: VQEResult, hf_energy: float | None
    ) -> dict:
        """Quantify how far the VQE energy sits from the Hartree-Fock reference.

        This measures deviation from HF, which is itself an approximation, not the
        exact ground state. It is a convergence/sanity indicator, NOT accuracy
        against the true ground-state energy. `hf_deviation_score` is a bounded
        [0, 100] heuristic: 100 at the HF energy, decaying with the log of the
        millihartree deviation. Both sides are total energies; freezing the core does not
        change the reference.
        """
        if hf_energy is None:
            return {
                'reference_available': False,
                'reference_energy_hartree': None,
                'energy_error_hartree': None,
                'energy_error_millihartree': None,
                'relative_error_percent': None,
                'hf_deviation_score': None,
            }

        vqe_energy = float(result.total_energy)
        energy_error = vqe_energy - hf_energy
        relative_error = abs(energy_error / hf_energy) * 100

        if abs(energy_error) < 1e-10:
            hf_deviation_score = 100.0
        else:
            log_error = math.log10(abs(energy_error) * _HA_TO_MILLIHARTREE + 1)
            hf_deviation_score = 100.0 * (1.0 - log_error / _LOG_DECADES_TO_ZERO)
        hf_deviation_score = max(0.0, min(100.0, hf_deviation_score))

        self.logger.info(f'HF-deviation assessment for {molecule_name}:')
        self.logger.info(f'  VQE Total Energy: {vqe_energy:.6f} Ha')
        self.logger.info(f'  HF Reference:     {hf_energy:.6f} Ha')
        self.logger.info(f'  Deviation:        {energy_error * 1000:.3f} mHa')
        self.logger.info(f'  HF-deviation score: {hf_deviation_score:.1f}/100')

        return {
            'reference_available': True,
            'reference_energy_hartree': hf_energy,
            'energy_error_hartree': energy_error,
            'energy_error_millihartree': energy_error * 1000,
            'relative_error_percent': relative_error,
            'hf_deviation_score': hf_deviation_score,
        }

    def _build_metrics_data(
        self,
        molecule_id: int,
        molecule_name: str,
        run: VQERunOutput,
        total_time: float,
        deviation_metrics: dict,
    ) -> dict:
        """Build the metrics dict used for Prometheus export."""
        result = run.result
        return {
            'container_type': os.getenv('CONTAINER_TYPE', 'unknown'),
            'molecule_id': molecule_id,
            'molecule_symbols': molecule_name,
            'basis_set': self.basis_set,
            'optimizer': self.optimizer,
            'geometry_scale': self.geometry_scale,
            'backend_type': 'GPU' if self.backend_config.gpu else 'CPU',
            'total_time': float(total_time),
            'hamiltonian_time': float(run.hamiltonian_time),
            'mapping_time': float(run.mapping_time),
            'vqe_time': float(run.vqe_time),
            # minimum_energy is the total; next to it go the electronic energy and the two
            # constants it is made of.
            'minimum_energy': float(result.total_energy),
            'electronic_minimum_energy': float(result.minimum),
            'nuclear_repulsion_energy': (
                None
                if result.nuclear_repulsion_energy is None
                else float(result.nuclear_repulsion_energy)
            ),
            # 0.0 without a frozen core, not left out: the Pushgateway keeps the last value of a
            # metric that a later push leaves out.
            'core_energy': 0.0 if result.core_energy is None else float(result.core_energy),
            'iterations_count': len(result.iteration_list),
            'steps_count': _steps_count(result),
            'nfev': result.nfev,
            'nit': result.nit,
            # bools are not exported as numbers, so a flag goes out as 0/1
            'budget_hit': None if result.budget_hit is None else int(result.budget_hit),
            'stop_reason': result.stop_reason or 'unknown',
            'optimal_parameters_count': len(result.optimal_parameters),
            # HF-deviation metrics
            'reference_energy': deviation_metrics.get('reference_energy_hartree'),
            'energy_error_hartree': deviation_metrics.get('energy_error_hartree'),
            'energy_error_millihartree': deviation_metrics.get('energy_error_millihartree'),
            'hf_deviation_score': deviation_metrics.get('hf_deviation_score'),
        }

    def _process_molecule(self, molecule_id: int, molecule: MoleculeInfo) -> VQEDecoratedResult:
        """Run the full VQE pipeline for a single molecule and return a decorated result."""
        molecule_name = self.molecule_names[molecule_id]
        backend_type = 'GPU' if self.backend_config.gpu else 'CPU'

        self.performance_monitor.set_experiment_context(
            molecule_id=molecule_id,
            molecule_symbols=molecule_name,
            basis_set=self.basis_set,
            optimizer=self.optimizer,
            max_steps=self.max_steps,
            max_evaluations=self.max_evaluations,
            backend_type=backend_type,
        )

        performance_start = self.performance_monitor.collect_metrics_snapshot()

        run = self.run_vqe(molecule, self.backend_config)
        result = run.result

        performance_end = self.performance_monitor.collect_metrics_snapshot()

        total_time = run.hamiltonian_time + run.mapping_time + run.vqe_time
        self.logger.info(f'Result provided in {total_time:.6f} seconds.')
        outcome = judge(run.state_energy, run.hf_reference_energy, run.exact_energy)
        self._log_outcome(run, outcome)

        self.performance_monitor.set_experiment_context(
            total_time=total_time,
            minimum_energy=float(result.total_energy),
            hamiltonian_time=run.hamiltonian_time,
            mapping_time=run.mapping_time,
            vqe_time=run.vqe_time,
            iterations_count=len(result.iteration_list),
            steps_count=_steps_count(result),
            stop_reason=result.stop_reason,
            optimal_parameters_count=len(result.optimal_parameters),
        )

        deviation_metrics = self._collect_hf_deviation_metrics(
            molecule_name, result, run.hf_reference_energy
        )

        try:
            vqe_metrics_data = self._build_metrics_data(
                molecule_id, molecule_name, run, total_time, deviation_metrics
            )
            self.performance_monitor.export_vqe_metrics_immediate(vqe_metrics_data)
        except Exception as e:
            self.logger.warning(f'Metrics export failed (non-fatal): {e}')

        decorated_result = VQEDecoratedResult(
            vqe_result=result,
            molecule=molecule,
            basis_set=self.basis_set,
            molecule_id=molecule_id,
            geometry_scale=self.geometry_scale,
            hf_energy=run.hf_reference_energy,
            mp2_energy=run.mp2_energy,
            exact_energy=run.exact_energy,
            state_energy=run.state_energy,
            n_particles_expect=run.n_particles_expect,
            sector_drift=run.sector_drift,
            **outcome._asdict(),
            hamiltonian_time=np.float64(run.hamiltonian_time),
            mapping_time=np.float64(run.mapping_time),
            vqe_time=np.float64(run.vqe_time),
            total_time=np.float64(total_time),
            performance_start=performance_start if self.performance_monitor.is_enabled() else None,
            performance_end=performance_end if self.performance_monitor.is_enabled() else None,
        )
        self.logger.debug('Appended run information to the result.')

        return decorated_result

    def _get_producer(self) -> VQEKafkaProducer:
        """Return the shared Kafka producer, creating it on first use."""
        if self._producer is None:
            self._producer = VQEKafkaProducer(self.kafka_config)
        return self._producer

    def _close_producer(self) -> None:
        """Close the Kafka producer if it was created."""
        if self._producer is not None:
            try:
                self._producer.close()
            except Exception as e:
                self.logger.debug(f'Error closing Kafka producer: {e}')
            self._producer = None

    def _stream_result(self, decorated_result: VQEDecoratedResult, molecule_id: int) -> bool:
        """Send a decorated VQE result to the Kafka broker.

        A failed send must never be silent: the computed result is spooled to disk
        as JSON and the molecule is recorded so run() can exit non-zero. Otherwise
        a downed broker would drop paid GPU output while the job still reported success.

        Returns True on success, False on failure.
        """
        try:
            producer = self._get_producer()
            producer.send_result(decorated_result)
            return True
        except Exception as e:
            self.logger.error(
                f'Failed to stream result for molecule index {molecule_id} to Kafka: {e}'
            )
            self._undelivered.append(molecule_id)
            self._spool_undelivered(decorated_result, molecule_id)
            return False

    def _spool_undelivered(self, decorated_result: VQEDecoratedResult, molecule_id: int) -> None:
        """Persist an undelivered result to disk as JSON so the computation is not lost.

        Best-effort: uses the Avro interface's registry-free serialize() to write a
        JSON record. It is not the Avro wire format and nothing re-submits it yet;
        the file is for inspection or manual re-submission.
        """
        try:
            # Broker unreachable raises inside VQEKafkaProducer.__init__, so
            # self._producer may never be set; build a serializer regardless.
            serializer = (
                self._producer.serializer
                if self._producer is not None
                else VQEDecoratedResultInterface(SchemaRegistry())
            )

            payload = serializer.serialize(decorated_result)
            UNDELIVERED_DIR.mkdir(parents=True, exist_ok=True)
            # The scale is in the name because a study reruns every index at each scale.
            path = UNDELIVERED_DIR / f'molecule_{molecule_id}_s{self.geometry_scale}.json'
            with open(path, 'w') as f:
                json.dump(payload, f, default=str)
            self.logger.warning(f'Spooled undelivered result to {path} as JSON.')

        except Exception as e:
            self.logger.error(
                f'Failed to spool undelivered result for molecule {molecule_id}: {e}'
            )

    def run(self) -> None:
        self.molecules = self.load_molecules()

        if self.molecule_index is not None:
            # Negative indices must be rejected too: Python would silently wrap them
            # and run a different molecule than the caller asked for.
            # InvalidSolverConfigError, not IndexError: the CLI turns it into a usage error.
            if not 0 <= self.molecule_index < len(self.molecules):
                valid = (
                    f'valid: 0 to {len(self.molecules) - 1}'
                    if self.molecules
                    else 'the file has no molecules'
                )
                raise InvalidSolverConfigError(
                    f'--molecule-index {self.molecule_index} is out of range for '
                    f'{self.filepath} ({valid})'
                )

            # molecule_id stays the molecule's position in the file
            # (for identification in the result + metrics)
            selected = [self.molecule_index]
        else:
            selected = list(range(len(self.molecules)))

        try:
            with self.performance_monitor:
                for molecule_id in selected:
                    try:
                        # inside the try: a molecule that cannot be scaled fails alone
                        molecule = scale_geometry(self.molecules[molecule_id], self.geometry_scale)
                        self.logger.info(
                            f'Processing molecule {molecule_id + 1} '
                            f'(geometry scale {self.geometry_scale}):\n\n{molecule}\n'
                        )

                        decorated_result = self._process_molecule(molecule_id, molecule)
                    # A config error fails every molecule the same way, so skipping and continuing
                    # would burn the whole batch and report a flag mistake as compute failures.
                    except InvalidSolverConfigError:
                        raise
                    except Exception:
                        # One bad molecule (SCF failure, OOM, driver error) must not
                        # discard hours of already-computed results from this batch.
                        self.logger.exception(
                            f'Molecule index {molecule_id} failed; continuing with the rest.'
                        )
                        self._failed.append(molecule_id)
                        continue

                    self.run_results.append(decorated_result)

                    if self.kafka:
                        self._stream_result(decorated_result, molecule_id)

        finally:
            if self.kafka:
                self._close_producer()

        self.logger.info('All molecules processed.')

        if self.report:
            # Build content once over all results. Calling this per-molecule would
            # re-append every earlier molecule's content (O(N^2) duplicated pages).
            self.logger.info('Generating report...')
            self.generate_report()
            self.report_gen.generate_report()

        # message so they are not lost when both happened in one run.
        # streaming failures are higher priority - jobs are retried for them;
        # if both happen - solver message is appended
        failed_msg = (
            f'{len(self._failed)} of {len(selected)} molecules failed '
            f'(indices {self._failed}); {len(self.run_results)} results completed.'
        )

        if self._undelivered:
            msg = (
                f'{len(self._undelivered)} of {len(self.run_results)} results failed to '
                f'stream to Kafka (molecule indices {self._undelivered}). They were spooled '
                f'to {UNDELIVERED_DIR}/ as JSON (see _spool_undelivered). Failing non-zero '
                f'so the job is retried.'
            )
            if self._failed:
                msg = f'{msg} Also: {failed_msg}'
            raise KafkaProducerError(msg)

        if self._failed:
            raise RuntimeError(failed_msg)

    def generate_report(self) -> None:
        for result in self.run_results:
            self.report_gen.add_header('Structure of the molecule in 3D')
            self.report_gen.add_molecule_plot(result.molecule)

            self.report_gen.add_insight('Energy analysis', 'Results of VQE algorithm:')
            self.report_gen.add_metrics(
                {
                    'Minimum Energy (total)': f'{float(result.vqe_result.total_energy):.6f} Ha',
                    'Minimum Energy (electronic)': (f'{float(result.vqe_result.minimum):.6f} Ha'),
                    'Energy offset (nuclear repulsion + frozen core)': (
                        f'{float(result.vqe_result.energy_offset):.6f} Ha'
                    ),
                    'Optimizer': result.vqe_result.initial_data.optimizer,
                    'Evaluations': len(result.vqe_result.iteration_list),
                    'Steps': _steps_count(result.vqe_result),
                    'nfev': result.vqe_result.nfev,
                    'nit': result.vqe_result.nit,
                    'Stop reason': result.vqe_result.stop_reason,
                    'Optimizer message': result.vqe_result.optimizer_message,
                    'Minimum from evaluation': result.vqe_result.minimum_evaluation,
                    'Budget hit': result.vqe_result.budget_hit,
                    'Ansatz Repetitions': result.vqe_result.initial_data.ansatz_reps,
                    'Basis set': result.basis_set,
                    'Geometry scale': result.geometry_scale,
                }
            )

            self.report_gen.new_page()
            self.report_gen.add_header('Real coefficients of the operators')

            self.report_gen.add_operator_coefficients_plot(
                result.vqe_result.initial_data.hamiltonian, result.molecule.symbols
            )

            self.report_gen.add_header('Complex coefficients of the operators')
            self.report_gen.add_complex_operator_coefficients_plot(
                result.vqe_result.initial_data.hamiltonian, result.molecule.symbols
            )

            self.report_gen.new_page()
            self.report_gen.add_insight(
                'Energy convergence of the algorithm',
                'Energy levels for each iteration:',
            )

            self.report_gen.add_convergence_plot(
                result.vqe_result.iteration_list, result.molecule.symbols
            )

            self.report_gen.add_insight(
                'Ansatz circuit for the molecule was generated in the project directory.',
                'They often take too much space to display. See graph/ansatz and graph/ansatz_decomposed.',
            )
            self.report_gen.new_page()

            AnsatzViewer(
                result.vqe_result.initial_data.ansatz, result.molecule.symbols
            ).save_circuit()
