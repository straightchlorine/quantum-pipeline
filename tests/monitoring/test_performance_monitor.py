"""Monitoring: settings, snapshots, the text sent to Prometheus, and the background thread."""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from quantum_pipeline.configs import settings
from quantum_pipeline.monitoring import performance_monitor
from quantum_pipeline.monitoring.performance_monitor import (
    VQE_METRIC_NAMES,
    PerformanceMonitor,
    build_system_exposition,
    build_vqe_exposition,
    derive_vqe_ratios,
    get_performance_monitor,
    init_performance_monitoring,
)

SYSTEM = {
    'cpu': {'percent': 12.5, 'load_avg_1m': 0.5},
    'memory': {'percent': 25.0, 'used': 4096},
}


@pytest.fixture
def make_monitor(tmp_path):
    def make(**overrides):
        kwargs = {
            'enabled': True,
            'collection_interval': 3600,
            'pushgateway_url': 'http://push:9091',
            'export_format': ['json', 'prometheus'],
            'metrics_dir': tmp_path / 'metrics',
        }
        monitor = PerformanceMonitor(**{**kwargs, **overrides})
        monitor.container_type = 'GPU1'
        return monitor

    return make


@pytest.fixture
def post():
    with patch('quantum_pipeline.monitoring.performance_monitor.requests.post') as post:
        post.return_value = SimpleNamespace(status_code=200, text='')
        yield post


@pytest.fixture
def host():
    """Fixed readings, and no one-second wait for the CPU percentage."""
    with (
        patch.object(performance_monitor, 'psutil') as psutil,
        patch.object(performance_monitor.os, 'getloadavg', return_value=(0.5, 0.6, 0.7)),
        patch.object(performance_monitor.shutil, 'which', return_value=None),
    ):
        psutil.cpu_percent.return_value = 12.5
        psutil.cpu_count.return_value = 8
        psutil.virtual_memory.return_value = SimpleNamespace(
            total=16384, used=4096, available=12288, percent=25.0
        )
        psutil.swap_memory.return_value = SimpleNamespace(total=100, used=10, percent=10.0)
        psutil.disk_io_counters.return_value = SimpleNamespace(
            read_bytes=1, write_bytes=2, read_count=3, write_count=4
        )
        psutil.net_io_counters.return_value = None  # not available on every platform
        yield psutil


class TestSettings:
    ENV = (
        ('MONITORING_INTERVAL', '45'),
        ('PUSHGATEWAY_URL', 'http://env:9091'),
        ('MONITORING_EXPORT_FORMAT', 'json,prometheus'),
    )

    def test_folder_is_created_once_and_used_again(self, make_monitor, tmp_path):
        folder = tmp_path / 'gen' / 'metrics'
        for _ in range(2):
            make_monitor(metrics_dir=folder)

        assert folder.is_dir()

    def test_off_by_default_and_then_nothing_is_created(self, tmp_path):
        monitor = PerformanceMonitor(metrics_dir=tmp_path / 'metrics')

        assert monitor.is_enabled() is False
        assert not (tmp_path / 'metrics').exists()

    @pytest.mark.parametrize(
        ('raw', 'enabled'), [('true', True), ('1', True), ('ON', True), ('false', False)]
    )
    def test_environment_switches_it_on(self, tmp_path, monkeypatch, raw, enabled):
        monkeypatch.setenv('MONITORING_ENABLED', raw)

        assert PerformanceMonitor(metrics_dir=tmp_path).is_enabled() is enabled

    def test_environment_beats_the_settings_file(self, tmp_path, monkeypatch):
        for name, value in self.ENV:
            monkeypatch.setenv(name, value)

        monitor = PerformanceMonitor(metrics_dir=tmp_path)

        assert monitor.collection_interval == 45
        assert monitor.pushgateway_url == 'http://env:9091'
        assert monitor.export_format == ['json', 'prometheus']

    def test_arguments_beat_the_environment(self, tmp_path, monkeypatch):
        for name, value in (*self.ENV, ('MONITORING_ENABLED', 'true')):
            monkeypatch.setenv(name, value)

        monitor = PerformanceMonitor(False, 10, 'http://arg:9091', ['json'], tmp_path)

        assert monitor.is_enabled() is False
        assert (monitor.collection_interval, monitor.pushgateway_url) == (10, 'http://arg:9091')
        assert monitor.export_format == ['json']

    def test_unreadable_value_falls_back_with_a_warning(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv('MONITORING_INTERVAL', 'often')

        monitor = PerformanceMonitor(metrics_dir=tmp_path)

        assert monitor.collection_interval == settings.MONITORING_INTERVAL
        assert 'Invalid environment variable MONITORING_INTERVAL=often' in caplog.text


class TestSnapshot:
    def test_everything_a_snapshot_holds(self, make_monitor, host, monkeypatch):
        monkeypatch.setenv('HOSTNAME', 'abc')
        monitor = make_monitor()
        monitor.set_experiment_context(molecule_id=0, optimizer='COBYLA')
        monitor.set_experiment_context(optimizer='SLSQP')

        snapshot = monitor.collect_metrics_snapshot()

        assert snapshot.pop('timestamp').endswith('+00:00')
        assert snapshot == {
            'container_type': 'GPU1',
            'experiment_context': {'molecule_id': 0, 'optimizer': 'SLSQP'},
            'system': {
                'cpu': {
                    'percent': 12.5,
                    'count': 8,
                    'load_avg_1m': 0.5,
                    'load_avg_5m': 0.6,
                    'load_avg_15m': 0.7,
                },
                'memory': {'total': 16384, 'used': 4096, 'available': 12288, 'percent': 25.0},
                'swap': {'total': 100, 'used': 10, 'percent': 10.0},
                'disk_io': {'read_bytes': 1, 'write_bytes': 2, 'read_count': 3, 'write_count': 4},
                'network_io': dict.fromkeys(
                    ('bytes_sent', 'bytes_recv', 'packets_sent', 'packets_recv'), 0
                ),
            },
            'container': {'container_name': 'abc', 'docker_stats_available': False},
        }
        # it is stored with the result, so it has to survive JSON
        json.dumps(snapshot)

    def test_the_real_host_can_be_read(self, make_monitor):
        system = make_monitor()._collect_system_metrics()

        assert 0 <= system['cpu']['percent'] <= 100 * system['cpu']['count']
        assert 0 < system['memory']['used'] < system['memory']['total']

    def test_context_of_a_snapshot_does_not_change_later(self, make_monitor, host):
        monitor = make_monitor()
        monitor.set_experiment_context(molecule_id=0)
        snapshot = monitor.collect_metrics_snapshot()

        monitor.set_experiment_context(molecule_id=1)

        assert snapshot['experiment_context'] == {'molecule_id': 0}

    def test_nothing_is_collected_while_disabled(self, make_monitor, host):
        monitor = make_monitor(enabled=False)
        monitor.set_experiment_context(molecule_id=0)

        assert monitor.collect_metrics_snapshot() == {}
        assert monitor.experiment_context == {}
        host.cpu_percent.assert_not_called()

    def test_missing_load_average_is_zero(self, make_monitor, host):
        with patch.object(performance_monitor.os, 'getloadavg', side_effect=OSError):
            system = make_monitor()._collect_system_metrics()

        assert system['cpu']['load_avg_1m'] == 0.0

    def test_failure_becomes_part_of_the_snapshot(self, make_monitor, host):
        """Monitoring must never end a run."""
        host.cpu_percent.side_effect = RuntimeError('no /proc')

        assert make_monitor().collect_metrics_snapshot()['system'] == {'error': 'no /proc'}


class TestContainerStats:
    TABLE = (
        'CONTAINER\tCPU %\tMEM USAGE / LIMIT\tNET I/O\tBLOCK I/O\n'
        'other\t1%\t1MiB / 2GiB\t1B / 2B\t3B / 4B\n'
        'abc\t50.1%\t100MiB / 2GiB\t5kB / 6kB\t7MB / 8MB\n'
    )

    @pytest.fixture
    def stats(self, make_monitor, monkeypatch):
        """Read the container's row out of what `docker stats` answered."""
        monkeypatch.setenv('HOSTNAME', 'abc')

        def read(**answer):
            with (
                patch.object(performance_monitor.shutil, 'which', return_value='/usr/bin/docker'),
                patch.object(performance_monitor.subprocess, 'run', **answer) as run,
            ):
                container = make_monitor()._collect_container_metrics()
            assert run.call_args.args[0][:3] == ['/usr/bin/docker', 'stats', '--no-stream']
            return container

        return read

    def test_own_row_is_picked(self, stats):
        assert stats(return_value=SimpleNamespace(returncode=0, stdout=self.TABLE)) == {
            'container_name': 'abc',
            'docker_stats_available': True,
            'cpu_percent': '50.1%',
            'memory_usage': '100MiB / 2GiB',
            'net_io': '5kB / 6kB',
            'block_io': '7MB / 8MB',
        }

    @pytest.mark.parametrize(
        ('code', 'output'), [(1, TABLE), (0, 'other\t1%\t1\t2\t3\n'), (0, 'abc\t50.1%\n')]
    )
    def test_no_usable_row(self, stats, code, output):
        container = stats(return_value=SimpleNamespace(returncode=code, stdout=output))

        assert container == {'container_name': 'abc', 'docker_stats_available': False}

    def test_docker_that_does_not_answer(self, stats):
        assert stats(side_effect=TimeoutError('10 s'))['error'] == '10 s'


class TestVQEText:
    def test_labels_metrics_and_ratios(self):
        text = build_vqe_exposition(
            {
                'container_type': 'cpu',
                'molecule_id': 3,
                'molecule_symbols': 'H2O',
                'optimizer': 'a"b\\c\nd',
                'geometry_scale': 1.25,
                'vqe_time': 32.0,
                'minimum_energy': -75.0,
                'budget_hit': 1,
                'core_energy': 0.0,
                'reference_energy': None,
                'nit': True,  # a flag is not a number
                'unknown_metric': 5,
            },
            'default',
        )

        labels = (
            'container_type="cpu",molecule_id="3",molecule_symbols="H2O",basis_set="unknown",'
            'optimizer="a\\"b\\\\c\\nd",backend_type="unknown",stop_reason="unknown",'
            'geometry_scale="1.25"'
        )
        assert text == (
            f'qp_vqe_vqe_time{{{labels}}} 32.0\n'
            f'qp_vqe_minimum_energy{{{labels}}} -75.0\n'
            f'qp_vqe_core_energy{{{labels}}} 0.0\n'
            f'qp_vqe_budget_hit{{{labels}}} 1\n'
        )

    def test_container_type_of_the_monitor_is_the_fallback(self):
        assert 'container_type="GPU1"' in build_vqe_exposition({'vqe_time': 1.0}, 'GPU1')

    def test_every_known_metric_is_exported(self):
        text = build_vqe_exposition(dict.fromkeys(VQE_METRIC_NAMES, 1.0), 'cpu')

        assert all(f'\nqp_vqe_{name}{{' in f'\n{text}' for name in VQE_METRIC_NAMES)
        assert '\nqp_vqe_efficiency{' in text

    def test_ratios(self):
        assert derive_vqe_ratios(
            {
                'vqe_time': 32.0,
                'total_time': 40.0,
                'iterations_count': 160,
                'hamiltonian_time': 5.0,
                'mapping_time': 1.0,
            }
        ) == {
            'iterations_per_second': 5.0,
            'time_per_iteration': 0.2,
            'overhead_ratio': 0.25,
            'efficiency': 0.8,
            'setup_ratio': 0.15,
        }

    @pytest.mark.parametrize(
        ('data', 'known'),
        [
            # a very short run can measure 0 s: leave the ratio out instead of dividing by it
            ({'vqe_time': 0.0, 'total_time': 5.0, 'iterations_count': 10}, set()),
            ({'vqe_time': 1.0, 'iterations_count': 0}, set()),
            ({'vqe_time': 1.0, 'total_time': 0.0}, set()),
            ({'vqe_time': 1.0, 'hamiltonian_time': 6.0, 'mapping_time': 2.0}, set()),
            ({'total_time': 5.0, 'hamiltonian_time': 6.0}, set()),
            ({'total_time': 5.0, 'mapping_time': 6.0}, set()),
            ({'total_time': 5.0, 'hamiltonian_time': 1, 'mapping_time': 1}, {'setup_ratio'}),
        ],
    )
    def test_ratios_with_a_missing_part_are_left_out(self, data, known):
        assert derive_vqe_ratios(data).keys() == known


def test_system_text():
    assert build_system_exposition(SYSTEM, 'cpu', 7.5) == (
        'qp_sys_cpu_percent{container_type="cpu"} 12.5\n'
        'qp_sys_cpu_load_1m{container_type="cpu"} 0.5\n'
        'qp_sys_memory_percent{container_type="cpu"} 25.0\n'
        'qp_sys_memory_used_bytes{container_type="cpu"} 4096\n'
        'qp_sys_uptime_seconds{container_type="cpu"} 7.5\n'
    )
    assert build_system_exposition({}, 'cpu', 0.0) == (
        'qp_sys_uptime_seconds{container_type="cpu"} 0.0\n'
    )


class TestPush:
    RUN: dict = {'molecule_symbols': 'H2', 'optimizer': 'COBYLA', 'vqe_time': 1.0}  # noqa: RUF012

    @pytest.mark.parametrize(
        ('scale', 'extra'),
        [
            ({}, ''),
            ({'geometry_scale': 1.0}, ''),
            ({'geometry_scale': 1.25}, '/geometry_scale/1.25'),
        ],
    )
    def test_address_and_text(self, make_monitor, post, scale, extra):
        """The PushGateway keeps one set of values per address: a scaled run must not replace
        the unscaled one, and an unscaled run must replace its values from before 3.2.0."""
        run = {**self.RUN, **scale}

        make_monitor().export_vqe_metrics_immediate(run)

        post.assert_called_once_with(
            'http://push:9091/metrics/job/qp-vqe/container_type/GPU1/molecule/H2/optimizer/COBYLA'
            + extra,
            data=build_vqe_exposition(run, 'GPU1'),
            headers={'Content-Type': 'text/plain'},
            timeout=10,
        )

    @pytest.mark.parametrize(
        ('overrides', 'run', 'sent'),
        [
            ({'export_format': ['both']}, RUN, True),
            ({'export_format': ['json']}, RUN, False),
            ({'enabled': False}, RUN, False),
            ({'pushgateway_url': ''}, RUN, False),
            ({}, {'molecule_symbols': 'H2'}, False),  # no number in it
        ],
    )
    def test_when_a_run_is_pushed(self, make_monitor, post, overrides, run, sent):
        make_monitor(**overrides).export_vqe_metrics_immediate(run)

        assert post.called is sent

    def test_refused_or_unreachable_is_only_logged(self, make_monitor, post, caplog):
        """The results of a long run must not be lost over a metric."""
        monitor = make_monitor()

        post.return_value = SimpleNamespace(status_code=400, text='bad line')
        monitor.export_vqe_metrics_immediate(self.RUN)
        assert 'status 400' in caplog.text
        assert 'bad line' in caplog.text

        post.side_effect = ConnectionError('refused')
        monitor.export_vqe_metrics_immediate(self.RUN)
        assert 'Failed to export VQE metrics' in caplog.text

    def test_system_metrics_have_their_own_job(self, make_monitor, post):
        monitor = make_monitor()
        monitor._start_time = time.time() - 100

        monitor.export_system_prometheus({'system': SYSTEM})

        assert post.call_args.args == ('http://push:9091/metrics/job/qp-sys-gpu1',)
        *_, uptime = post.call_args.kwargs['data'].split()
        assert 100 <= float(uptime) < 160

        make_monitor(pushgateway_url='').export_system_prometheus({'system': SYSTEM})
        post.assert_called_once()


class TestBackgroundLoop:
    @staticmethod
    def _loop(monitor, *snapshots):
        """Run the loop here, not in a thread; it ends after the last snapshot."""
        monitor.collection_interval = 0
        pending = list(snapshots)

        def collect():
            snapshot = pending.pop(0)
            if not pending:
                monitor._stop_event.set()
            if isinstance(snapshot, Exception):
                raise snapshot
            return snapshot

        with patch.object(monitor, 'collect_metrics_snapshot', side_effect=collect):
            monitor._monitoring_loop()

    def test_each_tick_is_written_and_pushed(self, make_monitor, post, tmp_path):
        first, second = ({'system': SYSTEM, 'tick': i} for i in (1, 2))

        self._loop(make_monitor(), first, second)

        lines = (tmp_path / 'metrics' / 'system_metrics_gpu1.jsonl').read_text().splitlines()
        assert [json.loads(line) for line in lines] == [first, second]
        assert post.call_count == 2

    @pytest.mark.parametrize(
        ('formats', 'written', 'pushed'),
        [
            (['json'], True, False),
            (['prometheus'], False, True),
            (['both'], True, True),
            ([], False, False),
        ],
    )
    def test_only_the_chosen_formats(self, make_monitor, post, tmp_path, formats, written, pushed):
        self._loop(make_monitor(export_format=formats), {'system': SYSTEM})

        assert bool(list((tmp_path / 'metrics').iterdir())) is written
        assert post.called is pushed

    def test_failed_ticks_are_skipped_and_the_loop_goes_on(self, make_monitor, post, tmp_path):
        good = {'system': SYSTEM}

        self._loop(
            make_monitor(),
            {'error': 'x'},
            {'system': {'error': 'x'}},
            RuntimeError('unexpected'),
            good,
        )

        path = tmp_path / 'metrics' / 'system_metrics_gpu1.jsonl'
        assert [json.loads(line) for line in path.read_text().splitlines()] == [good]

    def test_unwritable_file_does_not_stop_the_push(self, make_monitor, post, caplog):
        monitor = make_monitor()
        monitor.metrics_dir = monitor.metrics_dir / 'missing'

        self._loop(monitor, {'system': SYSTEM})

        assert 'Failed to export system JSON metrics' in caplog.text
        post.assert_called_once()


class TestThread:
    @pytest.fixture
    def ticks(self, make_monitor):
        """A monitor whose snapshots only announce themselves."""
        monitor, ticked = make_monitor(), threading.Event()
        with patch.object(
            monitor, 'collect_metrics_snapshot', side_effect=lambda: ticked.set() or {'error': ''}
        ):
            yield monitor, ticked

    def test_runs_inside_the_block_and_stops_without_waiting_for_the_interval(self, ticks):
        monitor, ticked = ticks
        started = time.monotonic()

        with monitor:
            assert ticked.wait(10)
            thread = monitor.monitoring_thread
            monitor.start_monitoring()  # a second start keeps the running thread
            assert monitor.monitoring_thread is thread

        assert not thread.is_alive()
        assert time.monotonic() - started < 60  # the interval is an hour

    def test_can_be_started_again(self, ticks):
        monitor, ticked = ticks
        with monitor:
            assert ticked.wait(10)
        ticked.clear()

        with monitor:
            assert ticked.wait(10)

    def test_disabled_monitor_starts_no_thread(self, make_monitor):
        with make_monitor(enabled=False) as monitor:
            monitor.start_monitoring()
            assert monitor.monitoring_thread is None

    def test_stopping_without_a_thread_does_nothing(self, make_monitor):
        make_monitor().stop_monitoring()

    def test_waits_for_a_slow_snapshot(self, make_monitor):
        """Cut off after the interval, it could still write its file while the process exits."""
        monitor = make_monitor(collection_interval=5)

        with patch('quantum_pipeline.monitoring.performance_monitor.threading.Thread') as thread:
            monitor.start_monitoring()
            monitor.stop_monitoring()

        assert thread.return_value.join.call_args.kwargs['timeout'] > 5
        assert thread.call_args.kwargs['daemon'] is False


class TestGlobalMonitor:
    @pytest.fixture(autouse=True)
    def none_yet(self, monkeypatch):
        monkeypatch.setattr(performance_monitor, '_global_monitor', None)

    def test_one_monitor_is_shared(self, caplog):
        monitor = get_performance_monitor()

        assert get_performance_monitor(enabled=True) is monitor
        assert "ignoring arguments: ['enabled']" in caplog.text

    def test_initialising_replaces_it(self, tmp_path):
        before = get_performance_monitor()

        after = init_performance_monitoring(enabled=True, metrics_dir=tmp_path)

        assert get_performance_monitor() is after is not before
        assert after.is_enabled() is True
