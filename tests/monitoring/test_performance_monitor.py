"""Tests for the PerformanceMonitor module."""

import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from quantum_pipeline.monitoring.performance_monitor import (
    PerformanceMonitor,
    build_vqe_exposition,
    collect_performance_snapshot,
    derive_vqe_ratios,
    get_performance_monitor,
    init_performance_monitoring,
    is_monitoring_enabled,
)


@pytest.fixture
def temp_metrics_dir():
    """Create a temporary directory for metrics."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def clean_global_monitor():
    """Reset global monitor before and after tests."""
    from quantum_pipeline.monitoring import performance_monitor

    original_monitor = performance_monitor._global_monitor
    performance_monitor._global_monitor = None
    yield
    performance_monitor._global_monitor = original_monitor


class TestPerformanceMonitorInitialization:
    """Test PerformanceMonitor initialization with various configurations."""

    def test_initialization_disabled_by_default(self, temp_metrics_dir):
        """Test that monitoring is disabled by default."""
        monitor = PerformanceMonitor(metrics_dir=temp_metrics_dir)
        assert monitor.enabled is False
        assert monitor.is_enabled() is False

    def test_initialization_enabled_via_constructor(self, temp_metrics_dir):
        """Test enabling monitoring via constructor parameter."""
        monitor = PerformanceMonitor(
            enabled=True,
            collection_interval=30,
            pushgateway_url='http://test:9091',
            export_format=['json', 'prometheus'],
            metrics_dir=temp_metrics_dir,
        )
        assert monitor.enabled is True
        assert monitor.collection_interval == 30
        assert monitor.pushgateway_url == 'http://test:9091'
        assert monitor.export_format == ['json', 'prometheus']

    def test_initialization_enabled_via_env_vars(self, temp_metrics_dir, monkeypatch):
        """Test enabling monitoring via environment variables."""
        monkeypatch.setenv('MONITORING_ENABLED', 'true')
        monkeypatch.setenv('MONITORING_INTERVAL', '45')
        monkeypatch.setenv('PUSHGATEWAY_URL', 'http://env:9091')
        monkeypatch.setenv('MONITORING_EXPORT_FORMAT', 'json,prometheus')

        monitor = PerformanceMonitor(metrics_dir=temp_metrics_dir)

        assert monitor.enabled is True
        assert monitor.collection_interval == 45
        assert monitor.pushgateway_url == 'http://env:9091'
        assert monitor.export_format == ['json', 'prometheus']

    def test_config_priority_constructor_over_env(self, temp_metrics_dir, monkeypatch):
        """Test that constructor parameters override environment variables."""
        monkeypatch.setenv('MONITORING_ENABLED', 'false')
        monkeypatch.setenv('MONITORING_INTERVAL', '45')

        monitor = PerformanceMonitor(
            enabled=True, collection_interval=10, metrics_dir=temp_metrics_dir
        )

        assert monitor.enabled is True  # Constructor overrides env
        assert monitor.collection_interval == 10  # Constructor overrides env

    def test_metrics_directory_creation(self, temp_metrics_dir):
        """Test that metrics directory is created when monitoring is enabled."""
        metrics_path = temp_metrics_dir / 'test_metrics'
        assert not metrics_path.exists()

        PerformanceMonitor(enabled=True, metrics_dir=metrics_path)

        assert metrics_path.exists()
        assert metrics_path.is_dir()

    def test_container_type_detection(self, temp_metrics_dir, monkeypatch):
        """Test that container type is detected from environment."""
        monkeypatch.setenv('CONTAINER_TYPE', 'GPU_GTX1060_6GB')

        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)

        assert monitor.container_type == 'GPU_GTX1060_6GB'


class TestMetricsCollection:
    """Test metrics collection functionality."""

    def test_collect_metrics_snapshot_when_disabled(self, temp_metrics_dir):
        """Test that snapshot returns empty dict when monitoring is disabled."""
        monitor = PerformanceMonitor(enabled=False, metrics_dir=temp_metrics_dir)
        snapshot = monitor.collect_metrics_snapshot()
        assert snapshot == {}

    def test_collect_metrics_snapshot_structure(self, temp_metrics_dir):
        """Test the structure of collected metrics snapshot."""
        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)
        snapshot = monitor.collect_metrics_snapshot()

        assert 'timestamp' in snapshot
        assert 'container_type' in snapshot
        assert 'experiment_context' in snapshot
        assert 'system' in snapshot
        assert 'container' in snapshot

        system = snapshot['system']
        assert 'cpu' in system
        assert 'memory' in system
        assert 'disk_io' in system
        assert 'network_io' in system

        cpu = system['cpu']
        assert 'percent' in cpu
        assert 'count' in cpu
        assert 'load_avg_1m' in cpu

        memory = system['memory']
        assert 'total' in memory
        assert 'used' in memory
        assert 'available' in memory
        assert 'percent' in memory

    def test_set_experiment_context(self, temp_metrics_dir):
        """Test setting experiment context for metrics correlation."""
        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)

        monitor.set_experiment_context(
            molecule_id=5, molecule_symbols='H2O', basis_set='sto3g', optimizer='COBYLA'
        )

        assert monitor.experiment_context['molecule_id'] == 5
        assert monitor.experiment_context['molecule_symbols'] == 'H2O'
        assert monitor.experiment_context['basis_set'] == 'sto3g'
        assert monitor.experiment_context['optimizer'] == 'COBYLA'

    def test_experiment_context_in_snapshot(self, temp_metrics_dir):
        """Test that experiment context is included in snapshot."""
        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)

        monitor.set_experiment_context(molecule_id=0, molecule_symbols='H2')

        snapshot = monitor.collect_metrics_snapshot()

        assert snapshot['experiment_context']['molecule_id'] == 0
        assert snapshot['experiment_context']['molecule_symbols'] == 'H2'

    def test_container_metrics_skip_subprocess_without_docker(self, temp_metrics_dir):
        """Test that a missing docker binary short-circuits before spawning a process."""
        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)

        with (
            patch(
                'quantum_pipeline.monitoring.performance_monitor.shutil.which', return_value=None
            ),
            patch('quantum_pipeline.monitoring.performance_monitor.subprocess.run') as mock_run,
        ):
            container = monitor._collect_container_metrics()

        assert not mock_run.called
        assert container['docker_stats_available'] is False
        assert 'container_name' in container


class TestPrometheusExport:
    """Test Prometheus export functionality."""

    def test_build_vqe_exposition_format(self, temp_metrics_dir):
        """Test conversion of VQE data to Prometheus format."""
        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)

        vqe_data = {
            'container_type': 'CPU_TEST',
            'molecule_id': 0,
            'molecule_symbols': 'H2',
            'basis_set': 'sto3g',
            'optimizer': 'COBYLA',
            'backend_type': 'CPU',
            'total_time': 45.23,
            'hamiltonian_time': 10.5,
            'mapping_time': 2.3,
            'vqe_time': 32.43,
            'minimum_energy': -1.1744,
            'iterations_count': 150,
            'steps_count': 40,
            'nfev': 150,
            'nit': 40,
            'budget_hit': 1,
            'stop_reason': 'MAX_STEPS_REACHED',
            'optimal_parameters_count': 4,
            'reference_energy': -1.17447901,
            'energy_error_hartree': 0.00007901,
            'hf_deviation_score': 99.2,
        }

        prometheus_output = build_vqe_exposition(vqe_data, monitor.container_type)

        # Verify it's a non-empty string
        assert isinstance(prometheus_output, str)
        assert len(prometheus_output) > 0

        # Verify key metrics are present
        assert 'qp_vqe_total_time' in prometheus_output
        assert 'qp_vqe_minimum_energy' in prometheus_output
        assert 'qp_vqe_hf_deviation_score' in prometheus_output
        assert 'qp_vqe_iterations_count' in prometheus_output

        # Step and stop-state metrics: numbers become samples, the message is a label
        assert 'qp_vqe_steps_count{' in prometheus_output
        assert 'qp_vqe_nfev{' in prometheus_output
        assert 'qp_vqe_nit{' in prometheus_output
        assert any(
            line.startswith('qp_vqe_budget_hit{') and line.endswith(' 1')
            for line in prometheus_output.splitlines()
        )
        assert 'stop_reason="MAX_STEPS_REACHED"' in prometheus_output
        assert 'qp_vqe_stop_reason' not in prometheus_output

        # Verify labels are present
        assert 'container_type="CPU_TEST"' in prometheus_output
        assert 'molecule_symbols="H2"' in prometheus_output
        assert 'basis_set="sto3g"' in prometheus_output
        assert 'optimizer="COBYLA"' in prometheus_output

        # Verify calculated efficiency metrics
        assert 'qp_vqe_iterations_per_second' in prometheus_output
        assert 'qp_vqe_time_per_iteration' in prometheus_output
        assert 'qp_vqe_efficiency' in prometheus_output

    def test_prometheus_export_with_missing_data(self, temp_metrics_dir):
        """Test Prometheus export handles missing optional data gracefully."""
        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)

        vqe_data = {
            'container_type': 'CPU',
            'molecule_id': 0,
            'total_time': 45.23,
            'minimum_energy': -1.1744,
        }

        # Should not raise an exception
        prometheus_output = build_vqe_exposition(vqe_data, monitor.container_type)
        assert isinstance(prometheus_output, str)

    def test_electronic_and_core_energies_exported(self):
        vqe_data = {
            'minimum_energy': -9.65,
            'electronic_minimum_energy': -1.85,
            'core_energy': -7.8,
        }

        output = build_vqe_exposition(vqe_data, 'CPU')

        assert 'qp_vqe_electronic_minimum_energy' in output
        assert 'qp_vqe_core_energy' in output

    def test_none_core_energy_emits_no_sample(self):
        output = build_vqe_exposition({'minimum_energy': -1.135, 'core_energy': None}, 'CPU')

        assert 'qp_vqe_core_energy' not in output

    @patch('requests.post')
    def test_export_vqe_metrics_to_pushgateway(self, mock_post, temp_metrics_dir):
        """Test exporting VQE metrics to Prometheus PushGateway."""
        mock_post.return_value.status_code = 200

        monitor = PerformanceMonitor(
            enabled=True, pushgateway_url='http://test:9091', metrics_dir=temp_metrics_dir
        )

        vqe_data = {
            'container_type': 'CPU',
            'molecule_id': 0,
            'molecule_symbols': 'H2',
            'total_time': 45.23,
            'minimum_energy': -1.1744,
        }

        monitor.export_vqe_metrics_immediate(vqe_data)

        # Verify POST was called
        assert mock_post.called
        call_args = mock_post.call_args

        # Verify URL
        assert 'http://test:9091/metrics/job/' in call_args[0][0]

        # Verify headers
        assert call_args[1]['headers']['Content-Type'] == 'text/plain'

    @pytest.mark.parametrize(
        ('scale', 'group'),
        [(1.0, '/molecule/H2/optimizer/COBYLA'), (1.25, '/optimizer/COBYLA/geometry_scale/1.25')],
    )
    @patch('requests.post')
    def test_only_scaled_runs_get_a_group_of_their_own(
        self, mock_post, scale, group, temp_metrics_dir
    ):
        mock_post.return_value.status_code = 200
        monitor = PerformanceMonitor(
            enabled=True, pushgateway_url='http://test:9091', metrics_dir=temp_metrics_dir
        )

        monitor.export_vqe_metrics_immediate(
            {
                'molecule_symbols': 'H2',
                'optimizer': 'COBYLA',
                'total_time': 1.0,
                'geometry_scale': scale,
            }
        )

        url = mock_post.call_args[0][0]
        body = mock_post.call_args[1]['data']
        assert url.endswith(group)
        assert f'geometry_scale="{scale}"' in body

    @patch('requests.post')
    def test_export_vqe_metrics_json_format_skips_pushgateway(self, mock_post, temp_metrics_dir):
        """Test VQE metrics are not pushed when the export format excludes prometheus."""
        monitor = PerformanceMonitor(
            enabled=True,
            pushgateway_url='http://test:9091',
            metrics_dir=temp_metrics_dir,
            export_format=['json'],
        )

        monitor.export_vqe_metrics_immediate({'total_time': 45.23, 'molecule_symbols': 'H2'})

        assert not mock_post.called

    @patch('requests.post')
    def test_export_vqe_metrics_disabled_monitoring(self, mock_post, temp_metrics_dir):
        """Test that VQE metrics are not exported when monitoring is disabled."""
        monitor = PerformanceMonitor(enabled=False, metrics_dir=temp_metrics_dir)

        vqe_data = {'total_time': 45.23}
        monitor.export_vqe_metrics_immediate(vqe_data)

        # Verify POST was NOT called
        assert not mock_post.called


class TestDerivedVQERatios:
    """Ratios must be omitted rather than published with a wrong value."""

    def test_ratios_computed_from_complete_data(self):
        ratios = derive_vqe_ratios(
            {
                'vqe_time': 32.0,
                'total_time': 40.0,
                'iterations_count': 160,
                'hamiltonian_time': 6.0,
                'mapping_time': 2.0,
            }
        )

        assert ratios['iterations_per_second'] == pytest.approx(5.0)
        assert ratios['time_per_iteration'] == pytest.approx(0.2)
        assert ratios['overhead_ratio'] == pytest.approx(0.25)
        assert ratios['efficiency'] == pytest.approx(0.8)
        assert ratios['setup_ratio'] == pytest.approx(0.2)

    def test_setup_ratio_omitted_when_total_time_missing(self):
        """Previously emitted a bogus 0 instead of skipping the sample."""
        ratios = derive_vqe_ratios(
            {'vqe_time': 32.0, 'hamiltonian_time': 6.0, 'mapping_time': 2.0}
        )

        assert 'setup_ratio' not in ratios

    def test_zero_vqe_time_does_not_produce_ratios(self):
        """A fast-path run with vqe_time == 0 must not divide by zero."""
        ratios = derive_vqe_ratios({'vqe_time': 0.0, 'total_time': 5.0, 'iterations_count': 10})

        assert 'iterations_per_second' not in ratios
        assert 'time_per_iteration' not in ratios
        assert 'overhead_ratio' not in ratios
        assert 'efficiency' not in ratios

    def test_zero_valued_metrics_are_still_published(self):
        """A genuine 0.0 timing is data, not a missing value."""
        exposition = build_vqe_exposition({'vqe_time': 0.0, 'molecule_symbols': 'H2'}, 'CPU')

        assert 'qp_vqe_vqe_time' in exposition

    def test_label_values_are_escaped(self):
        exposition = build_vqe_exposition({'optimizer': 'a"b\\c', 'total_time': 1.0}, 'CPU')

        assert r'optimizer="a\"b\\c"' in exposition


class TestJSONExport:
    """Test JSON export functionality."""

    def test_json_export_system_only(self, temp_metrics_dir):
        """System-only export lands in a single system_metrics_*.jsonl file."""
        monitor = PerformanceMonitor(
            enabled=True, export_format=['json'], metrics_dir=temp_metrics_dir
        )

        metrics = {
            'timestamp': '2025-01-01T00:00:00',
            'container_type': 'test',
            'system': {'cpu': {'percent': 50.0}},
            'container': {},
        }

        monitor.export_system_json(metrics)

        json_files = list(temp_metrics_dir.glob('system_metrics_*.jsonl'))
        assert len(json_files) > 0

    def test_json_export_appends_one_line_per_tick(self, temp_metrics_dir):
        """Test that repeated exports append lines to a single file."""
        monitor = PerformanceMonitor(
            enabled=True, export_format=['json'], metrics_dir=temp_metrics_dir
        )

        metrics = {
            'timestamp': '2025-01-01T00:00:00',
            'container_type': 'test',
            'system': {'cpu': {'percent': 50.0}},
            'container': {},
        }

        monitor.export_system_json(metrics)
        monitor.export_system_json(metrics)

        json_files = list(temp_metrics_dir.glob('system_metrics_*.jsonl'))
        assert len(json_files) == 1
        lines = json_files[0].read_text().splitlines()
        assert len(lines) == 2
        assert all(json.loads(line) == metrics for line in lines)


class TestMonitoringThread:
    """Test background monitoring thread functionality."""

    def test_start_monitoring_thread(self, temp_metrics_dir):
        """Test starting the monitoring thread."""
        monitor = PerformanceMonitor(
            enabled=True, collection_interval=1, metrics_dir=temp_metrics_dir
        )

        monitor.start_monitoring()

        # Verify thread started
        assert monitor.monitoring_thread is not None
        assert monitor.monitoring_thread.is_alive()

        # Clean up
        monitor.stop_monitoring()

    def test_stop_monitoring(self, temp_metrics_dir):
        """Test stopping the monitoring thread."""
        monitor = PerformanceMonitor(
            enabled=True, collection_interval=1, metrics_dir=temp_metrics_dir
        )

        monitor.start_monitoring()
        assert monitor.monitoring_thread.is_alive()

        monitor.stop_monitoring()
        monitor.monitoring_thread.join(timeout=1.0)

        # Verify thread stopped
        assert not monitor.monitoring_thread.is_alive()

    def test_monitoring_thread_not_started_when_disabled(self, temp_metrics_dir):
        """Test that monitoring thread is not started when monitoring is disabled."""
        monitor = PerformanceMonitor(enabled=False, metrics_dir=temp_metrics_dir)

        monitor.start_monitoring()

        # Thread should not be created
        assert monitor.monitoring_thread is None

    def test_context_manager_starts_and_stops_thread(self, temp_metrics_dir):
        """Test that context manager properly starts and stops monitoring."""
        monitor = PerformanceMonitor(
            enabled=True, collection_interval=1, metrics_dir=temp_metrics_dir
        )

        with monitor:
            assert monitor.monitoring_thread is not None
            assert monitor.monitoring_thread.is_alive()

        # After context exit, thread should be stopped
        monitor.monitoring_thread.join(timeout=1.0)
        assert not monitor.monitoring_thread.is_alive()


class TestGlobalMonitorFunctions:
    """Test global convenience functions."""

    def test_get_performance_monitor_singleton(self, clean_global_monitor):
        """Test that get_performance_monitor returns a singleton."""
        monitor1 = get_performance_monitor()
        monitor2 = get_performance_monitor()

        assert monitor1 is monitor2

    def test_init_performance_monitoring(self, clean_global_monitor, temp_metrics_dir):
        """Test initializing performance monitoring globally."""
        monitor = init_performance_monitoring(
            enabled=True, collection_interval=30, metrics_dir=temp_metrics_dir
        )

        assert monitor.enabled is True
        assert monitor.collection_interval == 30

        # Verify it's the global instance
        global_monitor = get_performance_monitor()
        assert global_monitor is monitor

    def test_is_monitoring_enabled_function(self, clean_global_monitor, temp_metrics_dir):
        """Test is_monitoring_enabled convenience function."""
        init_performance_monitoring(enabled=True, metrics_dir=temp_metrics_dir)

        assert is_monitoring_enabled() is True

    def test_collect_performance_snapshot_function(self, clean_global_monitor, temp_metrics_dir):
        """Test collect_performance_snapshot convenience function."""
        init_performance_monitoring(enabled=True, metrics_dir=temp_metrics_dir)

        snapshot = collect_performance_snapshot()

        assert snapshot is not None
        assert 'timestamp' in snapshot


class TestConfigurationEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_env_var_collection_interval(self, temp_metrics_dir, monkeypatch, caplog):
        """Test handling of invalid collection interval from env var."""
        monkeypatch.setenv('MONITORING_INTERVAL', 'not_a_number')

        monitor = PerformanceMonitor(metrics_dir=temp_metrics_dir)

        # Should fall back to settings default
        from quantum_pipeline.configs import settings

        assert monitor.collection_interval == settings.MONITORING_INTERVAL

    def test_export_format_both_expands_to_list(self, temp_metrics_dir):
        """Test that 'both' export format is expanded correctly."""
        monitor = PerformanceMonitor(
            enabled=True, export_format=['both'], metrics_dir=temp_metrics_dir
        )

        # When checking for formats, 'both' should work
        assert 'both' in monitor.export_format

    @patch('requests.post')
    def test_pushgateway_connection_failure_handling(self, mock_post, temp_metrics_dir):
        """Test handling of PushGateway connection failure."""
        mock_post.side_effect = Exception('Connection refused')

        monitor = PerformanceMonitor(
            enabled=True, pushgateway_url='http://unreachable:9091', metrics_dir=temp_metrics_dir
        )

        vqe_data = {'total_time': 45.23}

        # Should not raise exception
        monitor.export_vqe_metrics_immediate(vqe_data)

    def test_metrics_collection_failure_handling(self, temp_metrics_dir):
        """Test handling of metrics collection failure."""
        monitor = PerformanceMonitor(enabled=True, metrics_dir=temp_metrics_dir)

        with patch('psutil.cpu_percent', side_effect=Exception('Mock error')):
            snapshot = monitor.collect_metrics_snapshot()

            # Should return snapshot with error in system metrics instead of raising
            assert 'system' in snapshot
            assert 'error' in snapshot['system']


@pytest.mark.slow
class TestPerformanceMonitorIntegration:
    """Integration tests for complete monitoring workflows."""

    @patch('requests.post')
    def test_complete_vqe_monitoring_workflow(self, mock_post, temp_metrics_dir):
        """Test complete workflow: context → collect → export."""
        mock_post.return_value.status_code = 200

        monitor = PerformanceMonitor(
            enabled=True,
            collection_interval=30,
            pushgateway_url='http://test:9091',
            export_format=['json', 'prometheus'],
            metrics_dir=temp_metrics_dir,
        )

        # Step 1: Set experiment context
        monitor.set_experiment_context(
            molecule_id=0,
            molecule_symbols='H2',
            basis_set='sto3g',
            optimizer='COBYLA',
            backend_type='CPU',
        )

        # Step 2: Collect before snapshot
        snapshot_before = monitor.collect_metrics_snapshot()
        assert snapshot_before is not None

        # Step 3: Simulate VQE execution
        time.sleep(0.1)

        # Step 4: Collect after snapshot
        snapshot_after = monitor.collect_metrics_snapshot()
        assert snapshot_after is not None

        # Step 5: Export VQE metrics
        vqe_data = {
            'container_type': 'CPU',
            'molecule_id': 0,
            'molecule_symbols': 'H2',
            'basis_set': 'sto3g',
            'optimizer': 'COBYLA',
            'backend_type': 'CPU',
            'total_time': 45.23,
            'vqe_time': 32.43,
            'minimum_energy': -1.1744,
            'iterations_count': 150,
        }

        monitor.export_vqe_metrics_immediate(vqe_data)

        # Verify POST was called
        assert mock_post.called

    def test_monitoring_with_context_manager(self, temp_metrics_dir):
        """Test using monitoring with context manager pattern."""
        monitor = PerformanceMonitor(
            enabled=True,
            collection_interval=1,
            export_format=['json'],
            metrics_dir=temp_metrics_dir,
        )

        with monitor:
            monitor.set_experiment_context(molecule_id=0)

            snapshot = monitor.collect_metrics_snapshot()
            assert snapshot is not None

            # Give thread time to collect at least one metric
            time.sleep(0.3)

        # After context exit, check that system metrics were collected
        system_json_files = list(temp_metrics_dir.glob('system_metrics_*.jsonl'))
        assert len(system_json_files) >= 1
