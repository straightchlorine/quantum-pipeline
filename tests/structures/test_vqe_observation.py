"""Tests for the logic on the result records: totals, defaults and performance deltas."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from quantum_pipeline.structures.vqe_observation import (
    ITERATION_KIND_EVALUATION,
    VQEDecoratedResult,
    VQEInitialData,
    VQEProcess,
    VQEResult,
)


@pytest.fixture
def sample_initial_data():
    """Minimal VQEInitialData for reuse across tests."""
    return VQEInitialData(
        backend='aer_simulator',
        num_qubits=4,
        hamiltonian=np.array([[1, 0], [0, -1]]),
        num_parameters=8,
        initial_parameters=np.zeros(8),
        noise_backend='undef',
        optimizer='COBYLA',
        ansatz=MagicMock(),
        ansatz_reps=3,
        default_shots=1024,
    )


def _result(initial_data, minimum, nuclear=None, core=None):
    return VQEResult(
        initial_data=initial_data,
        iteration_list=[],
        minimum=np.float64(minimum),
        optimal_parameters=np.array([0.0]),
        maxcv=None,
        minimization_time=np.float64(1.0),
        nuclear_repulsion_energy=None if nuclear is None else np.float64(nuclear),
        core_energy=None if core is None else np.float64(core),
    )


class TestTotalEnergy:
    @pytest.mark.parametrize(
        'electronic, expected_total',
        [
            # LiH/sto-3g frozen core at 1.5949 A: HF and exact, both electronic.
            (-1.0590742496, -7.8620269594),
            (-1.0792232810, -7.8821759908),
        ],
    )
    def test_total_energy_adds_both_constants(
        self, sample_initial_data, electronic, expected_total
    ):
        result = _result(sample_initial_data, electronic, 0.995380044366418, -7.798332754205486)

        assert float(result.total_energy) == pytest.approx(expected_total, abs=1e-9)

    def test_total_energy_without_a_frozen_core(self, sample_initial_data):
        result = _result(sample_initial_data, -1.85, 0.715)

        assert float(result.total_energy) == pytest.approx(-1.135, abs=1e-12)

    def test_energy_offset_is_zero_without_either_constant(self, sample_initial_data):
        result = _result(sample_initial_data, -1.85)

        assert result.energy_offset == 0.0
        assert result.total_energy == result.minimum

    def test_zero_core_energy_is_not_treated_as_absent(self, sample_initial_data):
        result = _result(sample_initial_data, -1.85, 0.715, 0.0)

        assert result.energy_offset == np.float64(0.715)
        assert result.core_energy is not None


class TestDefaults:
    """Records from before a field existed are read with its default."""

    def test_evaluation_row(self):
        row = VQEProcess(iteration=1, parameters=np.zeros(1), result=-1.0, std=0.0)

        assert row.iteration_kind == ITERATION_KIND_EVALUATION
        assert row.energy_delta is None
        assert row.parameter_delta_norm is None
        assert row.cumulative_min_energy is None
        assert row.wall_time is None
        assert row.grad_norm is None

    def test_result(self, sample_initial_data):
        first, second = _result(sample_initial_data, -1.0), _result(sample_initial_data, -1.0)

        assert first.core_energy is None
        assert first.stop_reason is None
        assert first.budget_hit is None
        assert first.optimizer_message is None
        assert first.minimum_evaluation is None

        # one list per result, not one shared by all
        first.step_list.append(MagicMock())
        assert second.step_list == []


class TestGetPerformanceDelta:
    @staticmethod
    def _delta(start, end):
        return VQEDecoratedResult(
            vqe_result=MagicMock(),
            molecule=MagicMock(),
            basis_set='sto-3g',
            hamiltonian_time=np.float64(0.5),
            mapping_time=np.float64(0.3),
            vqe_time=np.float64(1.0),
            total_time=np.float64(1.8),
            molecule_id=0,
            performance_start=start,
            performance_end=end,
        ).get_performance_delta()

    @pytest.mark.parametrize(('start', 'end'), [(None, None), ({'system': {}}, None)])
    def test_empty_without_both_snapshots(self, start, end):
        assert self._delta(start, end) == {}

    def test_difference_of_every_metric(self):
        gib = 1024**3
        start = {
            'container_type': 'docker',
            'system': {'cpu': {'percent': 10}, 'memory': {'used': 2 * gib}},
            'gpu': [
                {'utilization_gpu': 5},
                {'utilization_gpu': 10, 'utilization_memory': 20, 'power_draw': 50},
            ],
        }
        end = {
            'system': {'cpu': {'percent': 60}, 'memory': {'used': 5 * gib}},
            # the first card reports nothing at the end, so it is left out
            'gpu': [{}, {'utilization_gpu': 80, 'utilization_memory': 60, 'power_draw': 150}],
        }

        assert self._delta(start, end) == {
            'cpu_usage_delta': 50,
            'memory_usage_delta': 3 * gib,
            'memory_usage_delta_gb': 3.0,
            'gpu_deltas': [
                {
                    'utilization_gpu_delta': 70,
                    'utilization_memory_delta': 40,
                    'power_draw_delta': 100,
                    'gpu_index': 1,
                }
            ],
            'vqe_total_time': 1.8,
            'container_type': 'docker',
        }

    def test_missing_metrics_are_left_out(self):
        assert self._delta({'system': {}}, {'system': {}}) == {
            'vqe_total_time': 1.8,
            'container_type': 'unknown',
        }

    @pytest.mark.parametrize('swapped', [False, True])
    def test_metric_in_one_snapshot_only_is_left_out(self, swapped):
        full = {
            'system': {'cpu': {'percent': 10}, 'memory': {'used': 1}},
            'gpu': [{'utilization_gpu': 5}],
        }
        snapshots = [full, {'system': {}, 'gpu': []}]

        delta = self._delta(*(reversed(snapshots) if swapped else snapshots))

        assert delta == {'vqe_total_time': 1.8, 'container_type': 'unknown'}

    def test_malformed_snapshot_gives_an_error_entry(self):
        delta = self._delta({'system': None}, {'system': {}})

        assert set(delta) == {'error'}
