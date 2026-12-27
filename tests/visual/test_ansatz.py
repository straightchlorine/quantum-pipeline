"""Tests for the ansatz drawings."""

from unittest.mock import patch

from qiskit.circuit.library import efficient_su2
from qiskit.visualization import circuit_drawer

from quantum_pipeline.configs import settings
from quantum_pipeline.visual.ansatz import AnsatzViewer


def test_circuit_and_decomposed_circuit_are_drawn(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'ANSATZ_PLOT_DIR', tmp_path / 'plain')
    monkeypatch.setattr(settings, 'ANSATZ_DECOMPOSED_PLOT_DIR', tmp_path / 'decomposed')
    ansatz = efficient_su2(2, reps=1)

    with patch('quantum_pipeline.visual.ansatz.circuit_drawer', wraps=circuit_drawer) as draw:
        AnsatzViewer(ansatz, ['H', 'H']).save_circuit()

    plain, decomposed = draw.call_args_list
    assert plain.args[0] is ansatz
    assert decomposed.args[0] == ansatz.decompose()
    assert plain.kwargs['filename'].startswith(str(tmp_path / 'plain'))
    assert decomposed.kwargs['filename'].startswith(str(tmp_path / 'decomposed'))
    assert len(list(tmp_path.glob('*/*.png'))) == 2


def test_failed_drawing_does_not_stop_the_other_one(tmp_path, monkeypatch, caplog):
    """A drawing is an extra: a run must not end because of it."""
    monkeypatch.setattr(settings, 'ANSATZ_PLOT_DIR', tmp_path)
    monkeypatch.setattr(settings, 'ANSATZ_DECOMPOSED_PLOT_DIR', tmp_path)

    with patch(
        'quantum_pipeline.visual.ansatz.circuit_drawer', side_effect=[RuntimeError('boom'), None]
    ) as draw:
        AnsatzViewer(efficient_su2(2, reps=1), ['H', 'H']).save_circuit()

    assert draw.call_count == 2
    assert 'Unable to save ansatz: boom' in caplog.text
