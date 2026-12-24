import contextlib
import json
from unittest.mock import ANY, MagicMock, Mock, patch

import numpy as np
import pytest
from kafka.errors import KafkaError
from pyscf import lib
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo

from quantum_pipeline.configs.defaults import DEFAULTS
from quantum_pipeline.configs.module.backend import BackendConfig
from quantum_pipeline.configs.module.producer import ProducerConfig
from quantum_pipeline.configs.module.security import SecurityConfig
from quantum_pipeline.runners.vqe_runner import VQERunner, VQERunOutput
from quantum_pipeline.solvers.vqe_solver import InvalidSolverConfigError
from quantum_pipeline.stream.kafka_interface import KafkaProducerError
from quantum_pipeline.structures.vqe_observation import (
    STOP_REASON_MAX_STEPS,
    VQEDecoratedResult,
    VQEResult,
)


def _mock_result(iteration_list=None, optimal_parameters=None):
    """The VQEResult stand-in every runner test feeds to the mocked solver."""
    result = Mock()
    result.minimum = -1.0
    result.total_energy = -1.0
    result.nuclear_repulsion_energy = None
    result.core_energy = None
    result.energy_offset = 0.0
    result.iteration_list = [0.5, 0.0, -0.5, -1.0] if iteration_list is None else iteration_list
    result.step_list = [0.5, 0.0, -0.5]
    result.budget_hit = False
    result.optimal_parameters = (
        [0.1, 0.2, 0.3] if optimal_parameters is None else optimal_parameters
    )
    result.initial_data = Mock()
    result.initial_data.optimizer = 'COBYLA'
    result.initial_data.ansatz_reps = 3
    result.initial_data.hamiltonian = Mock()
    result.initial_data.ansatz = Mock()
    return result


H2 = {'symbols': ['H', 'H'], 'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]]}


class TestVQERunner:
    @pytest.fixture
    def mock_dependencies(self):
        """Create mock dependencies for consistent testing."""
        with (
            patch('quantum_pipeline.drivers.molecule_loader.load_molecule') as mock_load,
            patch('quantum_pipeline.drivers.basis_sets.validate_basis_set') as mock_validate,
            patch('quantum_pipeline.solvers.vqe_solver.VQESolver') as mock_solver,
            patch('quantum_pipeline.report.report_generator.ReportGenerator') as mock_report,
            patch('quantum_pipeline.stream.kafka_interface.VQEKafkaProducer') as mock_kafka,
            patch(
                'qiskit_nature.second_q.drivers.pyscfd.pyscfdriver.PySCFDriver.from_molecule'
            ) as mock_driver,
            patch('quantum_pipeline.utils.timer.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            yield {
                'load_molecule': mock_load,
                'validate_basis_set': mock_validate,
                'vqe_solver': mock_solver,
                'report_generator': mock_report,
                'kafka_producer': mock_kafka,
                'mock_molecule': mock_molecule,
                'mock_result': mock_result,
                'mock_second_q_op': mock_second_q_op,
                'mock_driver': mock_driver,
                'mock_timer': mock_timer,
            }

    @pytest.fixture
    def single_molecule_file(self, tmp_path):
        """Create a temporary file with a single H2 molecule in XYZ format."""
        file_path = tmp_path / 'h2_molecule.xyz'
        with open(file_path, 'w') as f:
            f.write('[\n')
            f.write('{\n')
            f.write('"symbols": ["H", "H"],')
            f.write('"coords": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],')
            f.write('"multiplicity": 1,')
            f.write('"charge": 0,')
            f.write('"units": "angstrom",')
            f.write('"masses": [1.008, 1.008]')
            f.write('}\n')
            f.write(']')
        return file_path

    @pytest.fixture
    def multiple_molecules_file(self, tmp_path):
        """Create a temporary file with multiple molecules in XYZ format."""
        file_path = tmp_path / 'multiple_molecules.xyz'
        with open(file_path, 'w') as f:
            f.write('[\n')
            f.write('{\n')
            f.write('"symbols": ["H", "H"],')
            f.write('"coords": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],')
            f.write('"multiplicity": 1,')
            f.write('"charge": 0,')
            f.write('"units": "angstrom",')
            f.write('"masses": [1.008, 1.008]')
            f.write('},\n')
            f.write('{\n')
            f.write('"symbols": ["O", "H", "H"],')
            f.write('"coords": [[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]],')
            f.write('"multiplicity": 1,')
            f.write('"charge": 0,')
            f.write('"units": "angstrom",')
            f.write('"masses": [15.999, 1.008, 1.008]')
            f.write('}\n')
            f.write(']')
        return file_path

    @pytest.fixture
    def invalid_molecule_file(self, tmp_path):
        """Create a temporary file with invalid molecule data."""
        file_path = tmp_path / 'invalid_molecule.xyz'
        with open(file_path, 'w') as f:
            f.write('Invalid XYZ data\n')
        return file_path

    def test_initialization_with_minimal_params(self):
        """Test VQERunner initialization with minimal parameters."""
        runner = VQERunner(filepath='/path/to/molecules.xyz', basis_set='sto3g')
        assert runner.filepath == '/path/to/molecules.xyz'
        assert runner.basis_set == 'sto3g'
        assert runner.max_steps == DEFAULTS['max_steps']  # Default value
        assert runner.max_evaluations is None
        assert runner.kafka is False
        assert runner.report is False
        assert runner.run_results == []
        assert runner.backend_config is not None
        assert runner.molecule_index is None

    @pytest.mark.parametrize(
        'overrides, message',
        [
            ({'optimizer': 'NOT-AN-OPTIMIZER'}, 'NOT-AN-OPTIMIZER'),
            ({'max_steps': 10, 'convergence_threshold': 1e-6}, 'mutually exclusive'),
        ],
    )
    def test_invalid_optimizer_config_fails_before_the_molecule_loop(self, overrides, message):
        """A config error is raised by the constructor as InvalidSolverConfigError, so it exits
        as a usage error instead of failing every molecule inside the loop."""
        with (
            patch.object(VQERunner, 'load_molecules') as mock_load,
            pytest.raises(InvalidSolverConfigError, match=message),
        ):
            VQERunner(filepath='/path/to/molecules.xyz', basis_set='sto3g', **overrides)
        mock_load.assert_not_called()

    def test_the_deprecated_alias_still_sets_the_step_budget(self):
        """``max_iterations`` is the documented entry point's old name; it stays an alias."""
        runner = VQERunner(filepath='/path/to/molecules.xyz', max_iterations=7)

        assert runner.max_steps == 7
        assert runner.max_iterations == 7

    def test_alias_and_max_steps_together_are_rejected(self):
        with pytest.raises(InvalidSolverConfigError, match='deprecated alias'):
            VQERunner(filepath='/path/to/molecules.xyz', max_steps=5, max_iterations=7)

    @pytest.mark.parametrize(
        'scale', [0, 0.09, 10.01, None, float('nan'), float('inf'), True, '1.25']
    )
    def test_geometry_scale_outside_the_range_is_rejected(self, scale):
        with pytest.raises(InvalidSolverConfigError, match='geometry_scale'):
            VQERunner(filepath='/path/to/molecules.xyz', geometry_scale=scale)

    @pytest.mark.parametrize('scale', [0.1, 10.0])
    def test_geometry_scale_accepts_the_range_ends(self, scale):
        assert VQERunner(filepath='/x.json', geometry_scale=scale).geometry_scale == scale

    def test_convergence_mode_leaves_the_step_budget_unset(self):
        """The default applies only outside convergence mode: the pair is mutually exclusive,
        so applying it here would make convergence mode unusable from the API."""
        runner = VQERunner(filepath='/path/to/molecules.xyz', convergence_threshold=1e-6)

        assert runner.max_steps is None

    def test_a_bare_runner_takes_the_project_step_default(self):
        runner = VQERunner(filepath='/path/to/molecules.xyz')

        assert runner.max_steps == DEFAULTS['max_steps']

    @pytest.mark.parametrize(
        'overrides, message',
        [
            ({'max_steps': 0}, 'at least 1'),
            ({'max_steps': -5}, 'at least 1'),
            ({'max_steps': 'abc'}, 'must be an int'),
            ({'max_steps': 2.5}, 'must be an int'),
            ({'max_steps': True}, 'must be an int'),
            ({'max_evaluations': 0}, 'at least 1'),
        ],
    )
    def test_budgets_from_a_config_file_or_the_api_are_validated(self, overrides, message):
        """--load and the Python API skip the CLI's positive_int, so the runner checks here:
        max_evaluations=0 used to reach the solver and crash its best-step lookup."""
        with pytest.raises(InvalidSolverConfigError, match=message):
            VQERunner(filepath='/path/to/molecules.xyz', **overrides)

    def test_metrics_and_context_expose_steps_and_stop_state(self):
        """Prometheus metrics carry steps, nfev, nit, budget_hit as numbers and stop_reason."""
        runner = VQERunner(filepath='/path/to/molecules.xyz', basis_set='sto3g')
        result = Mock(
            total_energy=-1.0,
            minimum=-1.0,
            nuclear_repulsion_energy=None,
            core_energy=None,
            iteration_list=[0.5, 0.0, -1.0],
            step_list=[0.5, 0.0, -1.0],
            optimal_parameters=[0.1],
            nfev=3,
            nit=2,
            budget_hit=True,
            stop_reason=STOP_REASON_MAX_STEPS,
        )
        run = Mock(result=result, hamiltonian_time=0.1, mapping_time=0.1, vqe_time=0.1)
        metrics = runner._build_metrics_data(0, 'H2', run, 0.3, {})
        assert metrics['iterations_count'] == 3
        assert metrics['steps_count'] == 2  # row 0 is x0, not a step
        assert metrics['nfev'] == 3
        assert metrics['nit'] == 2
        assert metrics['budget_hit'] == 1
        assert metrics['stop_reason'] == STOP_REASON_MAX_STEPS

    def test_budgets_are_keyword_only(self):
        """A positional third argument used to mean evaluations; it must fail, not mean steps."""
        with pytest.raises(TypeError):
            VQERunner('/path/to/molecules.xyz', 'sto3g', 100)  # type: ignore[misc]

    def test_report_metrics_carry_the_stop_state_and_the_minimum_evaluation(self):
        runner = VQERunner(filepath='/path/to/molecules.xyz', basis_set='sto3g')
        runner.report_gen = MagicMock()
        vqe_result = Mock(
            minimum=-1.0,
            total_energy=-0.285,
            energy_offset=0.715,
            iteration_list=[0.5, -1.0],
            step_list=[0.5, -1.0],
            nfev=2,
            nit=1,
            stop_reason=STOP_REASON_MAX_STEPS,
            optimizer_message='scipy words',
            budget_hit=True,
            minimum_evaluation=2,
        )
        vqe_result.initial_data = Mock(optimizer='COBYLA', ansatz_reps=1)
        runner.run_results = [Mock(vqe_result=vqe_result, basis_set='sto3g', molecule=Mock())]

        with patch('quantum_pipeline.runners.vqe_runner.AnsatzViewer'):
            runner.generate_report()

        metrics = runner.report_gen.add_metrics.call_args.args[0]
        assert metrics['Stop reason'] == STOP_REASON_MAX_STEPS
        assert metrics['Optimizer message'] == 'scipy words'
        assert metrics['Minimum from evaluation'] == 2
        assert metrics['nfev'] == 2
        assert metrics['nit'] == 1
        assert metrics['Minimum Energy (total)'] == '-0.285000 Ha'
        assert metrics['Minimum Energy (electronic)'] == '-1.000000 Ha'
        assert metrics['Energy offset (nuclear repulsion + frozen core)'] == '0.715000 Ha'

    def test_initialization_with_molecule_index(self):
        """Test VQERunner initialization with molecule_index parameter."""
        runner = VQERunner(filepath='/path/to/molecules.xyz', basis_set='sto3g', molecule_index=0)
        assert runner.molecule_index == 0

    def test_molecule_index_none_by_default(self):
        """Test molecule_index defaults to None (process all)."""
        runner = VQERunner(filepath='/path/to/molecules.xyz', basis_set='sto3g')
        assert runner.molecule_index is None

    def test_initialization_with_custom_backend(self):
        """Test VQERunner initialization with custom backend config."""
        custom_backend = BackendConfig(
            local=True,
            optimization_level=2,
            min_num_qubits=None,
            filters=None,
            gpu=None,
            simulation_method=None,
            gpu_opts=None,
            noise=None,
        )

        runner = VQERunner(
            filepath='/path/to/molecules.xyz', basis_set='sto3g', backend_config=custom_backend
        )

        assert runner.backend_config == custom_backend
        assert runner.backend_config.optimization_level == 2

    def test_initialization_with_kafka_config(self):
        """Test VQERunner initialization with Kafka config."""
        security_config = SecurityConfig.get_default()
        kafka_config = ProducerConfig(
            servers='test-server:9092',
            topic='test-topic',
            security=security_config,
            retries=5,
            timeout=30,
        )

        runner = VQERunner(
            filepath='/path/to/molecules.xyz',
            basis_set='sto3g',
            kafka=True,
            kafka_config=kafka_config,
        )

        assert runner.kafka is True
        assert runner.kafka_config == kafka_config
        assert runner.kafka_config.servers == 'test-server:9092'
        assert runner.kafka_config.topic == 'test-topic'

    def test_load_molecules(self, single_molecule_file):
        """Test molecule loading functionality with a real temporary file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set') as mock_validate,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            runner = VQERunner(filepath=str(single_molecule_file), basis_set='sto3g')
            molecules = runner.load_molecules()

            mock_load.assert_called_once_with(str(single_molecule_file))
            mock_validate.assert_called_once_with('sto3g')
            assert molecules == [mock_molecule]

    @staticmethod
    def _run_with_scale(tmp_path, molecules, **kwargs):
        """Run the batch loop on a real file; return the runner and the molecules it processed."""
        path = tmp_path / 'molecules.json'
        path.write_text(json.dumps(molecules))
        runner = VQERunner(filepath=str(path), basis_set='sto3g', **kwargs)

        # RuntimeError: raised at the end when a molecule failed
        with (
            patch.object(runner, '_process_molecule') as process,
            contextlib.suppress(RuntimeError),
        ):
            runner.run()

        return runner, {call.args[0]: call.args[1] for call in process.call_args_list}

    def test_run_applies_the_geometry_scale(self, tmp_path):
        _, processed = self._run_with_scale(tmp_path, [H2], geometry_scale=1.5)

        coords = np.asarray(processed[0].coords, dtype=float)
        assert float(np.linalg.norm(coords[1] - coords[0])) == pytest.approx(1.1121, abs=1e-12)

    def test_molecule_that_cannot_be_scaled_fails_alone(self, tmp_path):
        broken = {**H2, 'masses': [1.008]}
        runner, processed = self._run_with_scale(tmp_path, [broken, H2], geometry_scale=1.25)

        assert runner._failed == [0]
        assert list(processed) == [1]

    def test_whole_number_scale_has_the_same_name_as_the_float(self):
        runner = VQERunner(filepath='/path/to/molecules.json', geometry_scale=1)
        assert str(runner.geometry_scale) == '1.0'

    def test_unconverged_hartree_fock_is_an_error(self):
        # HF at three times its bond length: the SCF does not converge at STO-3G
        runner = VQERunner(filepath='/path/to/molecules.json', basis_set='sto3g', geometry_scale=3)
        stretched = MoleculeInfo(symbols=['F', 'H'], coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 2.7504)])
        with pytest.raises(ValueError, match='did not converge'):
            runner.provide_hamiltonian(stretched)

    def test_process_molecule_records_the_geometry_scale(self, single_molecule_file):
        runner = VQERunner(
            filepath=str(single_molecule_file), basis_set='sto3g', geometry_scale=1.25
        )
        runner.molecule_names = ['H2']
        run = Mock(
            hamiltonian_time=0.1, mapping_time=0.1, vqe_time=0.1, hf_reference_energy=-1.117
        )
        run.result = Mock(
            total_energy=-1.0, iteration_list=[], step_list=[], optimal_parameters=[]
        )
        with (
            patch.object(runner, 'run_vqe', return_value=run),
            patch.object(runner, '_collect_hf_deviation_metrics', return_value={}),
            patch.object(runner, '_build_metrics_data', return_value={}),
        ):
            decorated = runner._process_molecule(0, Mock())
        assert decorated.geometry_scale == 1.25

    def test_load_molecules_error(self, invalid_molecule_file):
        """Test error handling during molecule loading with invalid file."""
        with patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load:
            mock_load.side_effect = ValueError('Invalid XYZ format')

            runner = VQERunner(filepath=str(invalid_molecule_file), basis_set='sto3g')

            with pytest.raises(ValueError):
                runner.load_molecules()

    def test_provide_hamiltonian(self):
        """Test Hamiltonian generation."""
        with patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver:
            mock_molecule = Mock()
            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            runner = VQERunner(filepath='dummy.xyz', basis_set='sto3g')
            result, hf_data = runner.provide_hamiltonian(mock_molecule)

            mock_driver.assert_called_once_with(mock_molecule, basis='sto3g')
            assert result == mock_second_q_op
            assert hf_data.num_particles == (1, 1)
            assert hf_data.num_spatial_orbitals == 2
            assert hf_data.reference_energy == -1.117

    def test_provide_hamiltonian_without_freeze_core_leaves_core_energy_none(self):
        with (
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.FreezeCoreTransformer') as mock_transformer,
        ):
            mock_driver.return_value.run.return_value = Mock(
                num_particles=(1, 1),
                num_spatial_orbitals=2,
                reference_energy=-1.117,
                **{'second_q_ops.return_value': [Mock()]},
            )

            _, hf_data = VQERunner(filepath='dummy.xyz', basis_set='sto3g').provide_hamiltonian(
                Mock()
            )

        assert hf_data.core_energy is None
        mock_transformer.assert_not_called()

    def test_provide_hamiltonian_applies_freeze_core_transformer(self):
        full = Mock(num_particles=(2, 2), num_spatial_orbitals=6)
        frozen = Mock(num_particles=(1, 1), num_spatial_orbitals=5, reference_energy=-7.86)
        frozen.second_q_ops.return_value = [Mock()]
        frozen.hamiltonian.constants = {
            'nuclear_repulsion_energy': 0.99,
            'FreezeCoreTransformer': -7.8,
        }
        with (
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.FreezeCoreTransformer') as mock_transformer,
        ):
            # a Mock has no __name__, and the runner looks the energy up by it
            mock_transformer.__name__ = 'FreezeCoreTransformer'
            mock_transformer.return_value.transform.return_value = frozen
            mock_driver.return_value.run.return_value = full

            runner = VQERunner(filepath='dummy.xyz', basis_set='sto3g', freeze_core=True)
            _, hf_data = runner.provide_hamiltonian(Mock())

        mock_transformer.return_value.transform.assert_called_once_with(full)
        assert hf_data.core_energy == -7.8
        assert hf_data.num_spatial_orbitals == 5
        assert hf_data.num_particles == (1, 1)

    def test_provide_hamiltonian_rejects_empty_active_space(self):
        with patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver:
            mock_driver.return_value.run.return_value = Mock(
                num_particles=(0, 0),
                num_spatial_orbitals=2,
                **{'second_q_ops.return_value': [Mock()]},
            )

            with pytest.raises(ValueError, match='Active space'):
                VQERunner(filepath='dummy.xyz', basis_set='sto3g').provide_hamiltonian(Mock())

    def test_metrics_data_carries_the_total_and_its_parts(self):
        result = VQEResult(
            initial_data=MagicMock(),
            iteration_list=[],
            minimum=np.float64(-1.85),
            optimal_parameters=np.array([0.0]),
            maxcv=None,
            minimization_time=np.float64(1.0),
            nuclear_repulsion_energy=np.float64(0.715),
        )
        run = VQERunOutput(
            result=result,
            hamiltonian_time=0.0,
            mapping_time=0.0,
            vqe_time=0.0,
            hf_reference_energy=None,
        )

        metrics = VQERunner(filepath='dummy.xyz')._build_metrics_data(0, 'H2', run, 1.0, {})

        assert metrics['minimum_energy'] == pytest.approx(-1.135)
        assert metrics['electronic_minimum_energy'] == pytest.approx(-1.85)
        assert metrics['nuclear_repulsion_energy'] == pytest.approx(0.715)
        assert metrics['core_energy'] == 0.0  # pushed, so an older value cannot stay behind

    def test_provide_hamiltonian_runs_pyscf_on_one_thread_and_restores_the_count(self):
        """Threaded PySCF sums in a timing-dependent order; the simulation keeps its threads."""
        seen = []

        def run_driver():
            seen.append(lib.num_threads())
            problem = Mock()
            problem.second_q_ops.return_value = [Mock()]
            problem.num_particles = (1, 1)
            problem.num_spatial_orbitals = 2
            problem.reference_energy = -1.117
            return problem

        before = lib.num_threads()
        with patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver:
            mock_driver.return_value.run.side_effect = run_driver
            VQERunner(filepath='dummy.xyz', basis_set='sto3g').provide_hamiltonian(Mock())

        assert seen == [1]
        assert lib.num_threads() == before

    def test_provide_hamiltonian_restores_the_thread_count_when_pyscf_fails(self):
        before = lib.num_threads()
        with patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver:
            mock_driver.return_value.run.side_effect = RuntimeError('scf failed')
            runner = VQERunner(filepath='dummy.xyz', basis_set='sto3g')
            with pytest.raises(RuntimeError, match='scf failed'):
                runner.provide_hamiltonian(Mock())

        assert lib.num_threads() == before

    def test_run_method(self, single_molecule_file):
        """Test the full VQE run method with a real file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(filepath=str(single_molecule_file), basis_set='sto3g')
            runner.run()

            mock_load.assert_called_once()
            mock_solver.assert_called_once()

            assert len(runner.run_results) == 1
            result = runner.run_results[0]
            assert isinstance(result, VQEDecoratedResult)
            assert result.hamiltonian_time == 0.5
            assert result.mapping_time == 0.5
            assert result.vqe_time == 0.5

    def test_no_analytic_defaults_off(self):
        """The benchmark opt-out is off unless asked for."""
        runner = VQERunner(filepath='/path/to/molecules.xyz', basis_set='sto3g')
        assert runner.no_analytic is False

    def test_run_passes_no_analytic_to_solver(self, single_molecule_file):
        """run() forwards no_analytic to VQESolver: the benchmark CPU-Aer lane depends on it."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(
                filepath=str(single_molecule_file), basis_set='sto3g', no_analytic=True
            )
            runner.run()

            mock_solver.assert_called_once()
            assert mock_solver.call_args.kwargs['no_analytic'] is True

    def test_run_with_molecule_index(self, multiple_molecules_file):
        """Test run() with molecule_index filters to a single molecule."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.load_molecule_names') as mock_names,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_mol_a = Mock()
            mock_mol_a.symbols = ['H', 'H']
            mock_mol_b = Mock()
            mock_mol_b.symbols = ['O', 'H', 'H']
            mock_load.return_value = [mock_mol_a, mock_mol_b]
            mock_names.return_value = ['H2', 'H2O']

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(
                filepath=str(multiple_molecules_file),
                basis_set='sto3g',
                molecule_index=1,
            )
            runner.run()

            # Only one molecule processed (index 1 = H2O), and the id it carries is its file
            # index. molecule_names stays intact so _process_molecule can index it by that id.
            assert len(runner.run_results) == 1
            assert runner.run_results[0].molecule_id == 1
            assert runner.molecule_names == ['H2', 'H2O']

    @pytest.mark.parametrize('index', [5, -1])
    def test_run_with_molecule_index_out_of_range(self, single_molecule_file, index):
        """run() refuses an index outside the file with a config error naming the flag and range.

        The CLI turns InvalidSolverConfigError into a usage error; a negative index must not wrap.
        """
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.load_molecule_names') as mock_names,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]
            mock_names.return_value = ['H2']

            runner = VQERunner(
                filepath=str(single_molecule_file),
                basis_set='sto3g',
                molecule_index=index,
            )

            with pytest.raises(InvalidSolverConfigError) as excinfo:
                runner.run()

        assert str(excinfo.value) == (
            f'--molecule-index {index} is out of range for {single_molecule_file} (valid: 0 to 0)'
        )

    def test_molecule_index_keeps_the_file_index_as_molecule_id(self, multiple_molecules_file):
        """--molecule-index runs one molecule, but molecule_id must stay that molecule's
        position in the file: it is recorded on the result and streamed to Kafka, and the
        Iceberg pipeline reads it back. Slicing the list made every run report id 0."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.load_molecule_names') as mock_names,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mols = []
            for symbols in (['H', 'H'], ['O', 'H', 'H'], ['N', 'H', 'H', 'H']):
                m = Mock()
                m.symbols = symbols
                mols.append(m)
            mock_load.return_value = mols
            mock_names.return_value = ['H2', 'H2O', 'NH3']

            mock_problem = Mock()
            mock_problem.second_q_ops.return_value = [Mock()]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem
            mock_mapper.return_value.map.return_value = Mock()

            mock_result = _mock_result(iteration_list=[0.5, 0.0], optimal_parameters=[0.1])
            mock_solver.return_value.solve.return_value = mock_result

            timer_ctx = MagicMock()
            timer_ctx.__enter__.return_value = timer_ctx
            timer_ctx.elapsed = 0.5
            mock_timer.return_value = timer_ctx

            runner = VQERunner(
                filepath=str(multiple_molecules_file), basis_set='sto3g', molecule_index=2
            )
            runner.run()

            assert len(runner.run_results) == 1
            assert runner.run_results[0].molecule_id == 2

    def test_molecule_index_failure_message_counts_only_the_selected_molecule(
        self, multiple_molecules_file
    ):
        """One molecule is attempted, so the failure count is '1 of 1', not '1 of <file size>'."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.load_molecule_names') as mock_names,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule'),
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper'),
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
        ):
            mols = []
            for symbols in (['H', 'H'], ['O', 'H', 'H'], ['N', 'H', 'H', 'H']):
                m = Mock()
                m.symbols = symbols
                mols.append(m)
            mock_load.return_value = mols
            mock_names.return_value = ['H2', 'H2O', 'NH3']
            mock_solver.return_value.solve.side_effect = RuntimeError('SCF did not converge')

            runner = VQERunner(
                filepath=str(multiple_molecules_file), basis_set='sto3g', molecule_index=1
            )

            with pytest.raises(RuntimeError, match=r'1 of 1 molecules failed \(indices \[1\]\)'):
                runner.run()

    def test_run_with_kafka_enabled(self, single_molecule_file):
        """Test running with Kafka enabled using a real file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.VQEKafkaProducer') as mock_kafka,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(
                filepath=str(single_molecule_file),
                basis_set='sto3g',
                kafka=True,
            )
            runner.run()

            mock_kafka.assert_called_once()
            mock_kafka.return_value.send_result.assert_called_once()

    def test_run_with_kafka_error(self, single_molecule_file):
        """Test handling of Kafka errors with a real file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.VQEKafkaProducer') as mock_kafka,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            mock_kafka.side_effect = KafkaError('Kafka connection error')

            runner = VQERunner(filepath=str(single_molecule_file), basis_set='sto3g', kafka=True)

            # A failed send must NOT pass as success: run() exits non-zero so the job
            # is retried instead of silently dropping the paid compute output.
            with pytest.raises(KafkaProducerError):
                runner.run()

            # compute is preserved (not lost) and the failure is recorded
            assert len(runner.run_results) == 1
            assert runner._undelivered == [0]

    def test_run_with_report_generation(self, single_molecule_file):
        """Test running with report generation enabled using a real file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.ReportGenerator') as mock_report,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(filepath=str(single_molecule_file), basis_set='sto3g', report=True)
            runner.run()

            mock_report.return_value.add_header.assert_called()
            mock_report.return_value.add_molecule_plot.assert_called_once_with(mock_molecule)
            mock_report.return_value.generate_report.assert_called_once()

    def test_vqe_algorithm_error(self, single_molecule_file):
        """Test handling of VQE algorithm errors with a real file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            mock_solver.return_value.solve.side_effect = RuntimeError('Convergence error')

            runner = VQERunner(filepath=str(single_molecule_file), basis_set='sto3g')

            with pytest.raises(RuntimeError):
                runner.run()

    def test_multiple_molecules(self, multiple_molecules_file):
        """Test processing multiple molecules from a real file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            molecule1 = Mock()
            molecule1.symbols = ['H', 'H']
            molecule2 = Mock()
            molecule2.symbols = ['C', 'O']
            mock_load.return_value = [molecule1, molecule2]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(filepath=str(multiple_molecules_file), basis_set='sto3g')
            runner.run()

            assert mock_solver.call_count == 2
            assert len(runner.run_results) == 2

            mock_driver.assert_any_call(molecule1, basis='sto3g')
            mock_driver.assert_any_call(molecule2, basis='sto3g')

    def test_failing_molecule_does_not_abort_the_batch(self, multiple_molecules_file):
        """A molecule that raises is skipped, the rest still run, and run() exits non-zero."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.ReportGenerator') as mock_report,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            molecule1 = Mock()
            molecule1.symbols = ['H', 'H']
            molecule2 = Mock()
            molecule2.symbols = ['C', 'O']
            mock_load.return_value = [molecule1, molecule2]

            mock_problem = Mock()
            mock_problem.second_q_ops.return_value = [Mock()]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.side_effect = [
                RuntimeError('SCF did not converge'),
                mock_result,
            ]

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(
                filepath=str(multiple_molecules_file), basis_set='sto3g', report=True
            )

            with pytest.raises(RuntimeError, match=r'1 of 2 molecules failed \(indices \[0\]\)'):
                runner.run()

            assert mock_solver.return_value.solve.call_count == 2
            assert runner._failed == [0]
            assert len(runner.run_results) == 1
            # The partial report is the point of continuing: it must survive the failure.
            mock_report.return_value.generate_report.assert_called_once()

    def test_invalid_solver_config_propagates(self, multiple_molecules_file):
        """A flag mistake fails every molecule the same way, so run() stops on the first one
        and raises the config error itself, not the 'N molecules failed' RuntimeError."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            molecule1 = Mock()
            molecule1.symbols = ['H', 'H']
            molecule2 = Mock()
            molecule2.symbols = ['C', 'O']
            mock_load.return_value = [molecule1, molecule2]

            mock_problem = Mock()
            mock_problem.second_q_ops.return_value = [Mock()]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem
            mock_mapper.return_value.map.return_value = Mock()

            mock_solver.return_value.solve.side_effect = InvalidSolverConfigError(
                'Optimizer L-BFGS-B needs a gradient'
            )

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(filepath=str(multiple_molecules_file), basis_set='sto3g')

            with pytest.raises(InvalidSolverConfigError, match='needs a gradient'):
                runner.run()

            assert mock_solver.return_value.solve.call_count == 1
            assert runner._failed == []
            assert runner.run_results == []

    def test_failed_molecule_and_undelivered_result_both_reported(
        self, multiple_molecules_file, tmp_path, monkeypatch
    ):
        """A solver failure plus a spooled send failure surface in one KafkaProducerError."""
        monkeypatch.setattr(
            'quantum_pipeline.runners.vqe_runner.UNDELIVERED_DIR', tmp_path / 'undelivered'
        )
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper'),
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.VQEKafkaProducer') as mock_kafka,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_load.return_value = [Mock(symbols=['H', 'H']), Mock(symbols=['C', 'O'])]
            mock_driver.return_value.run.return_value = Mock(
                num_particles=(1, 1),
                num_spatial_orbitals=2,
                reference_energy=-1.117,
                second_q_ops=Mock(return_value=[Mock()]),
            )
            mock_result = Mock(
                minimum=-1.0,
                total_energy=-1.0,
                iteration_list=[0.5, -1.0],
                step_list=[0.5, -1.0],
                budget_hit=False,
                optimal_parameters=[0.1],
            )
            mock_result.initial_data.optimizer = 'COBYLA'
            mock_result.initial_data.ansatz_reps = 3
            mock_solver.return_value.solve.side_effect = [RuntimeError('SCF'), mock_result]
            mock_kafka.return_value.send_result.side_effect = KafkaProducerError('broker down')
            mock_kafka.return_value.serializer.serialize.return_value = {'molecule_id': 1}
            mock_timer.return_value.__enter__.return_value.elapsed = 0.5

            runner = VQERunner(
                filepath=str(multiple_molecules_file), basis_set='sto3g', kafka=True
            )

            with pytest.raises(
                KafkaProducerError,
                match=r'failed to stream.*Also: 1 of 2 molecules failed \(indices \[0\]\)',
            ):
                runner.run()

            assert runner._failed == [0]
            assert runner._undelivered == [1]

    def test_with_convergence_threshold(self, single_molecule_file):
        """Test with custom convergence threshold using a real file."""
        with (
            patch('quantum_pipeline.runners.vqe_runner.load_molecule') as mock_load,
            patch('quantum_pipeline.runners.vqe_runner.validate_basis_set'),
            patch('quantum_pipeline.runners.vqe_runner.PySCFDriver.from_molecule') as mock_driver,
            patch('quantum_pipeline.runners.vqe_runner.JordanWignerMapper') as mock_mapper,
            patch('quantum_pipeline.runners.vqe_runner.VQESolver') as mock_solver,
            patch('quantum_pipeline.runners.vqe_runner.Timer') as mock_timer,
        ):
            mock_molecule = Mock()
            mock_molecule.symbols = ['H', 'H']
            mock_load.return_value = [mock_molecule]

            mock_problem = Mock()
            mock_second_q_op = Mock()
            mock_problem.second_q_ops.return_value = [mock_second_q_op]
            mock_problem.num_particles = (1, 1)
            mock_problem.num_spatial_orbitals = 2
            mock_problem.reference_energy = -1.117
            mock_driver.return_value.run.return_value = mock_problem

            mock_qubit_op = Mock()
            mock_mapper.return_value.map.return_value = mock_qubit_op

            mock_result = _mock_result()
            mock_solver.return_value.solve.return_value = mock_result

            mock_timer_context = MagicMock()
            mock_timer_context.__enter__.return_value = mock_timer_context
            mock_timer_context.elapsed = 0.5
            mock_timer.return_value = mock_timer_context

            runner = VQERunner(
                filepath=str(single_molecule_file),
                basis_set='sto3g',
                max_steps=None,
                convergence_threshold=1e-6,
            )
            runner.run()

            mock_solver.assert_called_once_with(
                qubit_op=mock_qubit_op,
                backend_config=runner.backend_config,
                max_steps=None,
                optimization_level=3,
                optimizer='COBYLA',
                ansatz_reps=3,
                ansatz_type='EfficientSU2',
                default_shots=1024,
                no_analytic=False,
                convergence_threshold=1e-6,
                seed=None,
                init_strategy='random',
                # Defaults to None at the VQERunner/VQESolver level; the CLI supplies
                # DEFAULTS['max_evaluations']. This test constructs the runner directly, so the
                # ceiling is unset here even though convergence_threshold is set.
                max_evaluations=None,
                # hf_data is now always passed (EP needs it structurally); ANY because
                # it wraps a Mock nuclear_repulsion_energy that can't be reconstructed here.
                hf_data=ANY,
                mapper=mock_mapper.return_value,
            )

    def test_static_methods(self):
        """Test the static methods of VQERunner."""
        with patch(
            'quantum_pipeline.runners.vqe_runner.BackendConfig.default_backend_config'
        ) as mock_default:
            mock_backend = Mock()
            mock_default.return_value = mock_backend

            default_backend = VQERunner.default_backend()

            mock_default.assert_called_once()
            assert default_backend == mock_backend


class TestStreamResultDeadLetter:
    """Streaming failures must be loud and recoverable, never silently swallowed."""

    @staticmethod
    def _runner():
        return VQERunner(filepath='x.json', basis_set='sto3g')

    def test_successful_send_returns_true_no_undelivered(self):
        runner = self._runner()
        runner._producer = Mock()  # send_result succeeds (no exception)
        assert runner._stream_result(Mock(), 0) is True
        assert runner._undelivered == []

    def test_failed_send_spools_to_disk_and_records(self, tmp_path, monkeypatch):
        """A transient send failure (producer exists) spools the result for replay."""
        monkeypatch.setattr(
            'quantum_pipeline.runners.vqe_runner.UNDELIVERED_DIR', tmp_path / 'undelivered'
        )
        runner = self._runner()
        producer = Mock()
        producer.send_result.side_effect = KafkaProducerError('broker down')
        producer.serializer.serialize.return_value = {'molecule_id': 3, 'energy': -1.0}
        runner._producer = producer

        assert runner._stream_result(Mock(), 3) is False
        assert runner._undelivered == [3]

        spooled = tmp_path / 'undelivered' / 'molecule_3_s1.0.json'
        assert spooled.exists()
        assert json.loads(spooled.read_text()) == {
            'molecule_id': 3,
            'energy': -1.0,
        }

    def test_failed_send_without_producer_still_spools(self, tmp_path, monkeypatch):
        """Broker down at init leaves no producer, but the result must still reach disk."""
        monkeypatch.setattr(
            'quantum_pipeline.runners.vqe_runner.UNDELIVERED_DIR', tmp_path / 'undelivered'
        )
        runner = self._runner()
        with (
            patch(
                'quantum_pipeline.runners.vqe_runner.VQEKafkaProducer',
                side_effect=KafkaProducerError('no brokers'),
            ),
            patch(
                'quantum_pipeline.runners.vqe_runner.VQEDecoratedResultInterface'
            ) as mock_interface,
        ):
            mock_interface.return_value.serialize.return_value = {'molecule_id': 0}
            assert runner._stream_result(Mock(), 0) is False

        assert runner._undelivered == [0]
        assert runner._producer is None
        spooled = tmp_path / 'undelivered' / 'molecule_0_s1.0.json'
        assert json.loads(spooled.read_text()) == {'molecule_id': 0}
