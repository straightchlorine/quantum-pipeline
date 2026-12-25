"""One run from the command line to the Kafka message. Only the network is replaced."""

import json
from unittest.mock import patch

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector

from quantum_pipeline.cli import main
from quantum_pipeline.stream.serialization.interfaces.vqe import VQEDecoratedResultInterface

KAFKA = 'quantum_pipeline.stream.kafka_interface'
H2 = {
    'symbols': ['H', 'H'],
    'coords': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]],
    'multiplicity': 1,
    'charge': 0,
}


def test_message_describes_the_run_it_came_from(registry, monkeypatch, tmp_path):
    (tmp_path / 'h2.json').write_text(json.dumps([H2]))
    command = (
        'quantum-pipeline --file h2.json --basis sto3g --optimizer L-BFGS-B --max-steps 2 '
        '--ansatz-reps 1 --init-strategy random --seed 7 --geometry-scale 1.5 '
        '--kafka --topic results'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('sys.argv', command.split())

    with (
        patch(f'{KAFKA}.KafkaProducer') as client,
        patch(f'{KAFKA}.SchemaRegistry', return_value=registry),
    ):
        main()

    client.return_value.send.assert_called_once()
    topic, message = client.return_value.send.call_args.args
    result = VQEDecoratedResultInterface(registry).from_avro_bytes(message)
    run, initial = result.vqe_result, result.vqe_result.initial_data

    assert topic == 'results'
    assert (result.basis_set, result.geometry_scale) == ('sto3g', 1.5)
    assert np.linalg.norm(np.diff(result.molecule.coords, axis=0)) == pytest.approx(0.7 * 1.5)
    assert (initial.optimizer, initial.ansatz_reps) == ('L-BFGS-B', 1)
    assert (initial.init_strategy, initial.seed) == ('random', 7)
    assert run.nit == 2
    assert run.nfev == len(run.iteration_list)

    # the energy belongs to the circuit, the parameters and the Hamiltonian next to it
    state = Statevector(initial.ansatz.assign_parameters(run.optimal_parameters))
    energy = state.expectation_value(SparsePauliOp.from_list(initial.hamiltonian.tolist())).real
    assert run.minimum == pytest.approx(energy, abs=1e-9)
    assert run.minimum == min(row.result for row in run.iteration_list)
    np.testing.assert_array_equal(run.iteration_list[0].parameters, initial.initial_parameters)
