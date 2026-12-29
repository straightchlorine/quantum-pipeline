"""VQERunner: settings, the Hamiltonian, the batch loop, metrics, Kafka delivery and the report.

The chemistry runs for real on H2. For the batch loop only the compute step (`run_vqe`) is
replaced. Frozen-core energies are in test_frozen_core_chemistry.py."""

import json
import re
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from pyscf import lib

from quantum_pipeline.configs import settings
from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.drivers.hartree_fock import run_hartree_fock
from quantum_pipeline.mappers import JordanWignerMapper
from quantum_pipeline.runners import vqe_runner
from quantum_pipeline.runners.vqe_runner import VQERunner, VQERunOutput
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError
from quantum_pipeline.stream.kafka_interface import KafkaProducerError
from quantum_pipeline.structures.molecule import MoleculeInfo
from quantum_pipeline.structures.vqe_observation import (
    STOP_REASON_MAX_STEPS,
    VQEProcess,
    VQEResult,
)

H2 = {'name': 'H2', 'symbols': ['H', 'H'], 'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]]}
WATER = {
    'name': 'H2O',
    'symbols': ['O', 'H', 'H'],
    'coords': [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]],
}


@pytest.fixture
def molecule_file(tmp_path):
    def write(*molecules):
        path = tmp_path / 'molecules.json'
        path.write_text(json.dumps(molecules))
        return str(path)

    return write


@pytest.fixture(autouse=True)
def undelivered(tmp_path, monkeypatch):
    """Results that cannot be sent are saved here instead of in gen/."""
    monkeypatch.setattr(vqe_runner, 'UNDELIVERED_DIR', tmp_path / 'gen' / 'undelivered')
    return tmp_path / 'gen' / 'undelivered'


def _output(minimum=-1.85, nuclear=0.715, core=None, hf=-1.117):
    """What run_vqe returns: three evaluations, two steps after the starting point."""
    rows = [
        VQEProcess(iteration=i, parameters=np.zeros(4), result=np.float64(e), std=np.float64(0))
        for i, e in enumerate((-1.0, -1.5, minimum), start=1)
    ]
    result = VQEResult(
        initial_data=MagicMock(),
        iteration_list=rows,
        minimum=np.float64(minimum),
        optimal_parameters=np.zeros(4),
        maxcv=None,
        minimization_time=np.float64(4.0),
        nuclear_repulsion_energy=None if nuclear is None else np.float64(nuclear),
        core_energy=None if core is None else np.float64(core),
        nfev=3,
        nit=2,
        stop_reason=STOP_REASON_MAX_STEPS,
        step_list=rows,
        budget_hit=True,
    )
    return VQERunOutput(
        result=result, hamiltonian_time=1.0, mapping_time=2.0, vqe_time=4.0, hf_reference_energy=hf
    )


class TestSettings:
    def test_step_default_applies_only_outside_convergence_mode(self):
        """The two are exclusive, so applying it there would make convergence mode unusable."""
        assert VQERunner('x.json').max_steps == DEFAULTS['max_steps']
        assert VQERunner('x.json', convergence_threshold=1e-6).max_steps is None

    def test_budgets_are_keyword_only(self):
        """A positional third argument used to mean evaluations; it must fail, not mean steps."""
        with pytest.raises(TypeError):
            VQERunner('x.json', 'sto3g', 100)  # type: ignore[misc]

    def test_the_deprecated_alias_still_sets_the_step_budget(self):
        runner = VQERunner('x.json', max_iterations=7)

        assert (runner.max_steps, runner.max_iterations) == (7, 7)

    @pytest.mark.parametrize(
        ('overrides', 'message'),
        [
            ({'max_steps': 5, 'max_iterations': 7}, 'deprecated alias'),
            ({'max_steps': 10, 'convergence_threshold': 1e-6}, 'mutually exclusive'),
            ({'optimizer': 'NOT-AN-OPTIMIZER'}, 'NOT-AN-OPTIMIZER'),
            ({'max_steps': 0}, 'max_steps must be at least 1'),
            ({'max_steps': 'abc'}, 'max_steps must be an int'),
            ({'max_steps': 2.5}, 'max_steps must be an int'),
            ({'max_steps': True}, 'max_steps must be an int'),
            ({'max_evaluations': 0}, 'max_evaluations must be at least 1'),
            ({'init_sigma': 0.1}, 'this run is random'),
            *[
                ({'geometry_scale': scale}, 'geometry_scale must be a number')
                for scale in (0, 0.09, 10.01, None, float('nan'), float('inf'), True, '1.25')
            ],
        ],
    )
    def test_bad_settings_are_config_errors_before_any_molecule(self, overrides, message):
        """--load and the Python API skip the CLI's checks. InvalidSolverConfigError ends as a
        usage error; anything later would fail once per molecule."""
        with pytest.raises(InvalidSolverConfigError, match=message):
            VQERunner('x.json', **overrides)

    @pytest.mark.parametrize('overrides', [{'max_steps': 1}, {'max_evaluations': 1}])
    def test_a_budget_of_one_is_valid(self, overrides):
        VQERunner('x.json', **overrides)

    @pytest.mark.parametrize(('given', 'name'), [(0.1, '0.1'), (1, '1.0'), (10, '10.0')])
    def test_scale_has_one_name_for_int_and_float(self, given, name):
        """It becomes a metric label and a file name."""
        assert str(VQERunner('x.json', geometry_scale=given).geometry_scale) == name

    @pytest.mark.parametrize(('level', 'used'), [(None, 3), (0, 0), (2, 2)])
    def test_optimization_level_comes_from_the_backend_config(self, level, used):
        backend = BackendConfig.default_backend_config()
        backend.optimization_level = level

        assert VQERunner('x.json', backend_config=backend).optimization_level == used


class TestHamiltonian:
    MOLECULE = MoleculeInfo(symbols=H2['symbols'], coords=H2['coords'])

    def test_h2_has_the_known_ground_state(self):
        integrals, hf_data = VQERunner('x.json').provide_hamiltonian(self.MOLECULE)

        ground_state = np.linalg.eigvalsh(JordanWignerMapper().map(integrals).to_matrix())[0]
        assert ground_state + hf_data.nuclear_repulsion_energy == pytest.approx(-1.1372702)
        assert hf_data.reference_energy == pytest.approx(-1.1166844)
        assert (hf_data.num_particles, hf_data.num_spatial_orbitals) == ((1, 1), 2)
        # None says "no core was frozen", 0.0 would say "there was no core to freeze"
        assert hf_data.core_energy is None

    def test_the_basis_set_is_used(self):
        _, hf_data = VQERunner('x.json', basis_set='6-31g').provide_hamiltonian(self.MOLECULE)

        assert hf_data.num_spatial_orbitals == 4

    def test_unconverged_hartree_fock_is_an_error(self):
        # HF at three times its bond length: the SCF does not converge at STO-3G
        stretched = MoleculeInfo(symbols=['F', 'H'], coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 2.7504)])

        with pytest.raises(ValueError, match=r"converge for \['F', 'H'\] in sto3g at .* 3\.0"):
            VQERunner('x.json', geometry_scale=3).provide_hamiltonian(stretched)

    @pytest.mark.parametrize(
        ('charge', 'multiplicity', 'electrons'),
        [(1, 1, 0), (0, 4, 1)],
        ids=['only-core-electrons', 'unpaired-core-electron'],
    )
    def test_nothing_to_solve_is_an_error(self, charge, multiplicity, electrons):
        """Without this the run would return 0.0 Ha as if it were a result."""
        lithium = MoleculeInfo(['Li'], [[0, 0, 0]], multiplicity, charge)

        with pytest.raises(ValueError, match=f'is empty .*: {electrons} electrons in 4 orbitals'):
            VQERunner('x.json', freeze_core=True).provide_hamiltonian(lithium)

    def test_one_electron_in_one_orbital_is_enough(self):
        hydrogen = MoleculeInfo(['H'], [[0, 0, 0]], multiplicity=2)

        _, hf_data = VQERunner('x.json').provide_hamiltonian(hydrogen)

        assert (hf_data.num_particles, hf_data.num_spatial_orbitals) == ((1, 0), 1)
        assert hf_data.reference_energy == pytest.approx(-0.4665819)

    @pytest.mark.parametrize('fails', [False, True])
    def test_pyscf_runs_on_one_thread_and_the_count_comes_back(self, fails):
        """Threaded PySCF sums in a timing-dependent order; the simulation keeps its threads."""
        seen = []

        def spy(*args):
            seen.append(lib.num_threads())
            if fails:
                raise RuntimeError('scf failed')
            return run_hartree_fock(*args)

        before = lib.num_threads()
        with (
            patch.object(vqe_runner, 'run_hartree_fock', spy),
            pytest.raises(RuntimeError) if fails else nullcontext(),
        ):
            VQERunner('x.json').provide_hamiltonian(self.MOLECULE)

        assert seen == [1]
        assert lib.num_threads() == before


def test_a_real_run_keeps_the_energies_to_compare_with(molecule_file, caplog):
    runner = VQERunner(
        molecule_file(H2),
        max_steps=3,
        optimizer='L-BFGS-B',
        ansatz_type='ExcitationPreserving',
        ansatz_reps=2,
        default_shots=None,
        seed=1,
    )
    with caplog.at_level('INFO'):
        runner.run()

    (result,) = runner.run_results
    assert result.hf_energy == pytest.approx(-1.1166844, abs=1e-6)
    assert result.mp2_energy == pytest.approx(-1.1298552, abs=1e-6)
    assert result.exact_energy == pytest.approx(-1.1372702, abs=1e-6)
    # three steps from this start point leave the energy about 18 mHa too high
    difference = float(re.search(r'Difference to the exact energy: (\S+) mHa', caplog.text)[1])
    assert difference == pytest.approx(
        (result.vqe_result.total_energy + 1.1372702) * 1000, abs=2e-3
    )
    assert 5 < difference < 50


class TestRun:
    """The batch loop with the compute step replaced."""

    @staticmethod
    def _run(runner, outcome):
        """`outcome` maps the symbols of a molecule to its output or its error."""

        def compute(molecule, _backend):
            value = outcome(molecule) if callable(outcome) else outcome
            if isinstance(value, Exception):
                raise value
            return value

        with patch.object(runner, 'run_vqe', side_effect=compute) as run_vqe:
            try:
                runner.run()
            finally:
                runner.computed = [call.args[0].symbols for call in run_vqe.call_args_list]

    def test_every_molecule_becomes_a_result(self, molecule_file):
        runner = VQERunner(molecule_file(H2, WATER), basis_set='6-31g', geometry_scale=1.5)

        self._run(runner, _output())

        assert [r.molecule_id for r in runner.run_results] == [0, 1]
        assert [r.molecule.symbols for r in runner.run_results] == [['H', 'H'], ['O', 'H', 'H']]
        first = runner.run_results[0]
        assert (first.basis_set, first.geometry_scale) == ('6-31g', 1.5)
        assert (first.hamiltonian_time, first.mapping_time, first.vqe_time) == (1.0, 2.0, 4.0)
        assert first.total_time == 7.0
        # the stored molecule is the stretched one that was computed
        assert np.linalg.norm(np.subtract(*first.molecule.coords)) == pytest.approx(1.1121)

    def test_basis_set_is_checked_before_the_loop(self, molecule_file):
        runner = VQERunner(molecule_file(H2), basis_set='sto-3g')

        with pytest.raises(ValueError, match='Unsupported basis set'):
            self._run(runner, _output())

        assert runner.computed == []

    @pytest.mark.parametrize(
        ('index', 'atoms', 'name'), [(0, ['H', 'H'], 'H2'), (1, ['O', 'H', 'H'], 'H2O')]
    )
    def test_molecule_index_runs_one_and_keeps_its_position_as_id(
        self, molecule_file, index, atoms, name
    ):
        """The id is recorded, streamed and read back by the tables. Slicing the list used to
        make every such run report id 0."""
        runner = VQERunner(molecule_file(H2, WATER), molecule_index=index)
        runner.performance_monitor = MagicMock()

        self._run(runner, _output())

        assert runner.computed == [atoms]
        assert [r.molecule_id for r in runner.run_results] == [index]
        (metrics,), _ = runner.performance_monitor.export_vqe_metrics_immediate.call_args
        assert (metrics['molecule_id'], metrics['molecule_symbols']) == (index, name)

    @pytest.mark.parametrize(
        ('molecules', 'index', 'valid'),
        [
            ([H2], 1, 'valid: 0 to 0'),
            ([H2, WATER], -1, 'valid: 0 to 1'),
            ([], 0, 'the file has no molecules'),
        ],
    )
    def test_molecule_index_outside_the_file_is_a_config_error(
        self, molecule_file, molecules, index, valid
    ):
        path = molecule_file(*molecules)

        with pytest.raises(InvalidSolverConfigError) as excinfo:
            VQERunner(path, molecule_index=index).run()

        assert str(excinfo.value) == (
            f'--molecule-index {index} is out of range for {path} ({valid})'
        )

    def test_failing_molecule_does_not_stop_the_others(self, molecule_file):
        """The exit is still an error, but hours of finished results and the report survive."""
        broken = {**H2, 'name': 'broken', 'masses': [1.008]}  # cannot be scaled
        runner = VQERunner(molecule_file(broken, WATER, H2), geometry_scale=1.25, report=True)
        runner.report_gen = MagicMock()

        with (
            patch.object(vqe_runner, 'AnsatzViewer'),
            pytest.raises(
                RuntimeError,
                match=r'2 of 3 molecules failed \(indices \[0, 1\]\); 1 results completed',
            ),
        ):
            self._run(runner, lambda m: RuntimeError('SCF') if 'O' in m.symbols else _output())

        assert [r.molecule_id for r in runner.run_results] == [2]
        runner.report_gen.generate_report.assert_called_once_with()

    def test_config_error_stops_the_batch(self, molecule_file):
        """A flag mistake fails every molecule the same way."""
        runner = VQERunner(molecule_file(H2, WATER))

        with pytest.raises(InvalidSolverConfigError, match='needs a gradient'):
            self._run(runner, InvalidSolverConfigError('L-BFGS-B needs a gradient'))

        assert runner.computed == [['H', 'H']]

    def test_settings_reach_the_solver(self, molecule_file):
        runner = VQERunner(
            molecule_file(H2),
            max_steps=7,
            max_evaluations=70,
            optimizer='SLSQP',
            ansatz_reps=2,
            ansatz_type='RealAmplitudes',
            default_shots=None,
            no_analytic=True,
            seed=11,
            init_strategy='hf',
            init_sigma=0.25,
        )
        with patch.object(vqe_runner, 'VQESolver') as solver:
            solver.return_value.solve.return_value = _output().result
            solver.return_value.final_state.return_value = None
            runner.run()

        kwargs = solver.call_args.kwargs
        assert kwargs.pop('qubit_op').num_qubits == 4
        assert kwargs.pop('hf_data').num_particles == (1, 1)
        assert kwargs == {
            'backend_config': runner.backend_config,
            'optimization_level': runner.optimization_level,
            'max_steps': 7,
            'max_evaluations': 70,
            'convergence_threshold': None,
            'optimizer': 'SLSQP',
            'ansatz_reps': 2,
            'ansatz_type': 'RealAmplitudes',
            'default_shots': None,
            'no_analytic': True,
            'seed': 11,
            'init_strategy': 'hf',
            'init_sigma': 0.25,
        }


class TestDeviationScore:
    """100 at the Hartree-Fock energy, minus 20 per factor of ten in millihartree."""

    @staticmethod
    def _score(total, hf):
        result = _output(minimum=total, nuclear=None).result
        return VQERunner('x.json')._collect_hf_deviation_metrics('H2', result, hf)

    @pytest.mark.parametrize(
        ('deviation', 'score'),
        [
            (-0.009, 80.0),  # 9 mHa + 1 = 10
            (-0.099, 60.0),  # 99 mHa + 1 = 100
            (0.099, 60.0),  # above the reference counts the same
            (-1000.0, 0.0),  # never negative
        ],
    )
    def test_score_falls_with_the_logarithm(self, deviation, score):
        metrics = self._score(-2.0 + deviation, -2.0)

        assert metrics == {
            'reference_available': True,
            'reference_energy_hartree': -2.0,
            'energy_error_hartree': pytest.approx(deviation),
            'energy_error_millihartree': pytest.approx(1000 * deviation),
            'relative_error_percent': pytest.approx(50 * abs(deviation)),
            'hf_deviation_score': pytest.approx(score),
        }

    def test_rounding_noise_scores_exactly_one_hundred(self):
        assert self._score(-2.0 - 5e-11, -2.0)['hf_deviation_score'] == 100.0
        assert self._score(-2.0 - 5e-10, -2.0)['hf_deviation_score'] < 100.0

    def test_no_reference_no_score(self):
        metrics = self._score(-1.0, None)

        assert metrics.pop('reference_available') is False
        assert set(metrics.values()) == {None}


class TestMetrics:
    @pytest.fixture
    def exported(self, molecule_file, monkeypatch):
        """Run one molecule and return the metrics dict pushed for it."""

        def run(output, **settings):
            monkeypatch.setenv('CONTAINER_TYPE', 'gpu1')
            runner = VQERunner(molecule_file(H2), **settings)
            runner.performance_monitor = MagicMock()
            with patch.object(runner, 'run_vqe', return_value=output):
                runner.run()
            self.monitor = runner.performance_monitor
            (metrics,), _ = self.monitor.export_vqe_metrics_immediate.call_args
            return metrics

        return run

    def test_everything_a_run_exports(self, exported):
        metrics = exported(_output(core=-7.8, hf=-8.935 + 0.099), geometry_scale=1.25)

        assert metrics == {
            'container_type': 'gpu1',
            'molecule_id': 0,
            'molecule_symbols': 'H2',
            'basis_set': 'sto3g',
            'optimizer': 'COBYLA',
            'geometry_scale': 1.25,
            'backend_type': 'CPU',
            'total_time': 7.0,
            'hamiltonian_time': 1.0,
            'mapping_time': 2.0,
            'vqe_time': 4.0,
            # the total: electronic + nuclear repulsion + frozen core
            'minimum_energy': pytest.approx(-8.935),
            'electronic_minimum_energy': -1.85,
            'nuclear_repulsion_energy': 0.715,
            'core_energy': -7.8,
            'iterations_count': 3,
            'steps_count': 2,  # row 0 is the starting point, not a step
            'nfev': 3,
            'nit': 2,
            'budget_hit': 1,
            'stop_reason': STOP_REASON_MAX_STEPS,
            'optimal_parameters_count': 4,
            'reference_energy': pytest.approx(-8.836),
            'energy_error_hartree': pytest.approx(-0.099),
            'energy_error_millihartree': pytest.approx(-99),
            'hf_deviation_score': pytest.approx(60),
        }

    def test_values_a_run_does_not_have(self, exported):
        output = _output(nuclear=None, hf=None)
        output.result.budget_hit = output.result.stop_reason = None

        metrics = exported(output)

        # pushed as a number, so an older value cannot stay behind in the PushGateway
        assert metrics['core_energy'] == 0.0
        assert metrics['stop_reason'] == 'unknown'
        for name in ('nuclear_repulsion_energy', 'budget_hit', 'hf_deviation_score'):
            assert metrics[name] is None

    def test_context_is_set_before_and_after_the_run(self, exported):
        """Snapshots taken during a run carry the settings; the one at the end the outcome."""
        exported(_output(), max_steps=5, max_evaluations=50)

        before, after = (c.kwargs for c in self.monitor.set_experiment_context.call_args_list)
        assert before == {
            'molecule_id': 0,
            'molecule_symbols': 'H2',
            'basis_set': 'sto3g',
            'optimizer': 'COBYLA',
            'max_steps': 5,
            'max_evaluations': 50,
            'backend_type': 'CPU',
        }
        assert after == {
            'total_time': 7.0,
            'minimum_energy': pytest.approx(-1.135),
            'hamiltonian_time': 1.0,
            'mapping_time': 2.0,
            'vqe_time': 4.0,
            'iterations_count': 3,
            'steps_count': 2,
            'stop_reason': STOP_REASON_MAX_STEPS,
            'optimal_parameters_count': 4,
        }

    @pytest.mark.parametrize('enabled', [True, False])
    def test_snapshots_are_stored_only_when_monitoring_is_on(self, molecule_file, enabled):
        runner = VQERunner(molecule_file(H2))
        runner.performance_monitor = MagicMock()
        runner.performance_monitor.is_enabled.return_value = enabled
        runner.performance_monitor.collect_metrics_snapshot.side_effect = ['start', 'end']

        with patch.object(runner, 'run_vqe', return_value=_output()):
            runner.run()

        (result,) = runner.run_results
        stored = (result.performance_start, result.performance_end)
        assert stored == (('start', 'end') if enabled else (None, None))

    def test_failed_export_does_not_fail_the_molecule(self, molecule_file):
        runner = VQERunner(molecule_file(H2))
        runner.performance_monitor = MagicMock()
        runner.performance_monitor.export_vqe_metrics_immediate.side_effect = OSError('down')

        with patch.object(runner, 'run_vqe', return_value=_output()):
            runner.run()

        assert len(runner.run_results) == 1


class TestKafka:
    """A result that cannot be sent must be saved and must make the run fail."""

    @pytest.fixture
    def producer(self):
        with patch.object(vqe_runner, 'VQEKafkaProducer') as producer:
            producer.return_value.serializer.serialize.side_effect = lambda r: {
                'molecule_id': r.molecule_id
            }
            yield producer

    @staticmethod
    def _run(runner, fail=()):
        def compute(molecule, _backend):
            if len(molecule.symbols) in fail:
                raise RuntimeError('SCF')
            return _output()

        with patch.object(runner, 'run_vqe', side_effect=compute):
            runner.run()

    def test_all_results_go_through_one_producer(self, molecule_file, producer, undelivered):
        runner = VQERunner(molecule_file(H2, WATER), kafka=True)

        self._run(runner)

        producer.assert_called_once_with(runner.kafka_config)
        sent = [call.args[0] for call in producer.return_value.send_result.call_args_list]
        assert sent == runner.run_results
        producer.return_value.close.assert_called_once_with()
        assert not undelivered.exists()

    def test_unsent_results_are_saved_per_scale(self, molecule_file, producer, undelivered):
        producer.return_value.send_result.side_effect = [KafkaProducerError('down'), None]
        path = molecule_file(H2, WATER)

        with pytest.raises(
            KafkaProducerError, match=r'1 of 2 results .* \(molecule indices \[0\]\)'
        ):
            self._run(VQERunner(path, kafka=True))
        # a second run at another scale: the folder is already there, the file has its own name
        producer.return_value.send_result.side_effect = KafkaProducerError('down')
        with pytest.raises(KafkaProducerError):
            self._run(VQERunner(path, kafka=True, geometry_scale=1.5))

        saved = {p.name: json.loads(p.read_text()) for p in undelivered.iterdir()}
        assert saved == {
            'molecule_0_s1.0.json': {'molecule_id': 0},
            'molecule_0_s1.5.json': {'molecule_id': 0},
            'molecule_1_s1.5.json': {'molecule_id': 1},
        }
        producer.return_value.close.assert_called()

    def test_no_broker_at_all_still_saves_the_result(self, molecule_file, producer, undelivered):
        producer.side_effect = KafkaProducerError('no brokers')

        with (
            patch.object(vqe_runner, 'VQEDecoratedResultInterface') as interface,
            pytest.raises(KafkaProducerError, match='1 of 1 results'),
        ):
            interface.return_value.serialize.return_value = {'molecule_id': 0}
            self._run(VQERunner(molecule_file(H2), kafka=True))

        assert (undelivered / 'molecule_0_s1.0.json').exists()

    def test_both_kinds_of_failure_are_reported(self, molecule_file, producer):
        producer.return_value.send_result.side_effect = KafkaProducerError('down')
        runner = VQERunner(molecule_file(H2, WATER), kafka=True)

        with pytest.raises(
            KafkaProducerError,
            match=r'indices \[1\].*Also: 1 of 2 molecules failed \(indices \[0\]\)',
        ):
            self._run(runner, fail={2})

    @pytest.mark.parametrize('problem', ['close', 'save'])
    def test_trouble_while_cleaning_up_does_not_hide_the_results(
        self, molecule_file, producer, problem
    ):
        runner = VQERunner(molecule_file(H2), kafka=True)
        if problem == 'close':
            producer.return_value.close.side_effect = OSError('gone')
            self._run(runner)
        else:
            producer.return_value.send_result.side_effect = KafkaProducerError('down')
            producer.return_value.serializer.serialize.side_effect = OSError('disk full')
            with pytest.raises(KafkaProducerError, match='1 of 1 results'):
                self._run(runner)

        assert len(runner.run_results) == 1

    def test_without_kafka_nothing_is_created(self, molecule_file, producer):
        self._run(VQERunner(molecule_file(H2)))

        producer.assert_not_called()


def test_report_of_a_real_run(molecule_file, tmp_path, monkeypatch, pdf_pages):
    """H2 from the molecule file to the finished PDF."""
    monkeypatch.setattr(settings, 'GEN_DIR', tmp_path)
    for name in (
        'MOLECULE_PLOT_DIR',
        'OPERATOR_COEFFS_PLOT_DIR',
        'OPERATOR_CPLX_COEFFS_PLOT_DIR',
        'ENERGY_CONVERGENCE_PLOT_DIR',
    ):
        monkeypatch.setattr(settings, name, tmp_path / name)
    runner = VQERunner(
        molecule_file({**H2, 'masses': [1.008, 1.008]}),
        optimizer='L-BFGS-B',
        default_shots=None,
        ansatz_reps=1,
        max_steps=3,
        seed=4,
        report=True,
        geometry_scale=1.25,
    )

    with patch.object(vqe_runner, 'AnsatzViewer') as ansatz_viewer:
        runner.run()
    plt.close('all')

    (result,) = runner.run_results
    ansatz_viewer.assert_called_once_with(result.vqe_result.initial_data.ansatz, ['H', 'H'])
    ansatz_viewer.return_value.save_circuit.assert_called_once_with()

    structure, table, operators, convergence = pdf_pages(tmp_path / 'quantum_report.pdf')
    assert structure.text == (
        'Structure of the molecule in 3D Energy analysis Results of VQE algorithm:'
    )
    for name, value in {
        'Minimum Energy \\(total\\)': f'{result.vqe_result.total_energy:.6f} Ha',
        'Minimum Energy \\(electronic\\)': f'{result.vqe_result.minimum:.6f} Ha',
        'Energy offset \\(nuclear repulsion + frozen core\\)': '0.571003 Ha',
        'Optimizer': 'L-BFGS-B',
        'Steps': '3',
        'nfev': str(result.vqe_result.nfev),
        'nit': '3',
        'Stop reason': STOP_REASON_MAX_STEPS,
        'Minimum from evaluation': str(result.vqe_result.minimum_evaluation),
        'Budget hit': 'True',
        'Ansatz Repetitions': '1',
        'Basis set': 'sto3g',
        'Geometry scale': '1.25',
    }.items():
        assert f' {name} {value}' in table.text, name
    assert operators.text == (
        'Real coefficients of the operators Complex coefficients of the operators'
    )
    assert convergence.text.startswith('Energy convergence of the algorithm')
    assert 'Ansatz circuit for the molecule was generated' in convergence.text
    assert [len(p.images) for p in (structure, table, operators, convergence)] == [1, 0, 2, 1]
