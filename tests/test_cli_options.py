"""Every command-line option in a real H2 run, checked against the exact energy.

Each run goes through `main()` with the arguments a user would type; only IBM's service is
replaced, by its offline copy. The exact energy comes from PySCF, which never sees our code.
`test_every_option_is_tested` fails when an option, or one of its values, has no case.
"""

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path

import pytest
from pyscf import fci, gto, scf
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_ibm_runtime import QiskitRuntimeService

from quantum_pipeline.cli import main
from quantum_pipeline.configs.parsing.argparser import QuantumPipelineArgParser
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.solvers.vqe_solver import VQESolver

BOND = 0.7414
# masses, name, charge and units are left out: they are optional
MOLECULES = [
    {'symbols': ['He'], 'coords': [[0, 0, 0]]},
    {'symbols': ['H', 'H'], 'coords': [[0, 0, 0], [0, 0, BOND]]},
]

# From this start point every gradient optimiser reaches the exact energy.
START = '--molecule-index 1 --ansatz ExcitationPreserving --ansatz-reps 2 --seed 1 '
SMALL = '--molecule-index 1 --ansatz ExcitationPreserving --ansatz-reps 1 --seed 1 '

# (arguments, how far above the exact energy the result may lie, in Ha)
CHEMICAL_ACCURACY = 1.6e-3
CORRELATION = 0.0206  # the Hartree-Fock energy of H2 lies this far up
RUNS = [
    # gradient optimisers on the analytic path
    *[
        (START + f'--optimizer {name}', 1e-6)
        for name in ('L-BFGS-B', 'BFGS', 'CG', 'TNC', 'SLSQP', 'Newton-CG', 'trust-constr')
    ],
    # optimisers without a gradient; Powell needs thousands of evaluations to finish
    (SMALL + '--optimizer COBYLA --max-steps 300', CHEMICAL_ACCURACY),
    (SMALL + '--optimizer Nelder-Mead --max-steps 200', 2 * CORRELATION),
    (SMALL + '--optimizer Powell --max-evaluations 300', 2 * CORRELATION),
    # start points and circuits
    ('--molecule-index 1 --ansatz EfficientSU2 --ansatz-reps 3 --seed 4', 1e-6),
    ('--molecule-index 1 --ansatz RealAmplitudes --ansatz-reps 3 --seed 3', 1e-6),
    (START + '--init-strategy random', 1e-6),
    (SMALL + '--init-strategy hf', CORRELATION),
    # the molecule
    (START + '--freeze-core', 1e-6),
    (START + '--no-freeze-core', 1e-6),
    (START + '--geometry-scale 1.5', 1e-6),
    (START + '--basis sto3g', 1e-6),
    # tight enough to fail with the energy of a smaller basis
    (SMALL + '--basis 6-31g --init-strategy hf --max-steps 1', 0.03),
    (SMALL + '--basis cc-pvdz --init-strategy hf --max-evaluations 1', 0.045),
    # budgets
    (START + '--max-steps 100', 1e-6),
    (START + '--max-iterations 100', 1e-6),
    (START + '--max-evaluations 100', 1e-6),
    (START + '--convergence --threshold 1e-9', 1e-6),
    # simulators
    (START + '--exact', 1e-6),
    *[
        (START + f'--no-analytic --simulation-method {name} --max-steps 40', 1e-6)
        for name in ('automatic', 'statevector', 'density_matrix', 'matrix_product_state')
    ],
    *[
        (START + f'--no-analytic --optimization-level {level} --max-steps 40', 1e-6)
        for level in range(4)
    ],
    (SMALL + '--optimizer COBYLA --shots 2000 --max-evaluations 40', 0.1),
    (
        SMALL
        + '--init-strategy hf --optimizer COBYLA --shots 2000 --noise fake_jakarta --max-evaluations 5',
        0.3,
    ),
    # logging and files
    *[(START + f'--log-level {name}', 1e-6) for name in ('DEBUG', 'INFO', 'WARNING', 'ERROR')],
    (START + '--report', 1e-6),
]

# option -> the field of the result that has to repeat its value
RECORDED = {
    '--optimizer': 'optimizer',
    '--ansatz': 'ansatz_name',
    '--ansatz-reps': 'ansatz_reps',
    '--seed': 'seed',
    '--init-strategy': 'init_strategy',
    '--shots': 'default_shots',
    '--noise': 'noise_backend',
}

# Options that change nothing in the simulation, and options that need hardware or a server.
# The named test file has to mention the option.
CONFIGURATION = 'tests/configs/parsing/test_configuration_manager.py'
PARSER = 'tests/configs/parsing/test_argparser.py'
TESTED_ELSEWHERE = {
    '--help': PARSER,
    '--file': __file__,
    '--dump': __file__,
    '--load': __file__,
    '--kafka': 'tests/test_full_run.py',
    '--topic': 'tests/test_full_run.py',
    '--sasl-kerberos-service-name': PARSER,
    '--sasl-kerberos-domain-name': PARSER,
    **dict.fromkeys(
        [
            '--servers',
            '--retries',
            '--retry-delay',
            '--internal-retries',
            '--acks',
            '--timeout',
            '--ssl',
            '--disable-ssl-check-hostname',
            '--sasl-ssl',
            '--ssl-password',
            '--ssl-dir',
            '--ssl-cafile',
            '--ssl-certfile',
            '--ssl-keyfile',
            '--ssl-crlfile',
            '--ssl-ciphers',
            '--sasl-mechanism',
            '--sasl-plain-username',
            '--sasl-plain-password',
            '--enable-performance-monitoring',
            '--performance-interval',
            '--performance-pushgateway',
            '--performance-export-format',
            '--ibm',
            '--min-qubits',
            '--gpu',
        ],
        CONFIGURATION,
    ),
}
# needs a GPU; runs in `gpu-qp matrix`
HOST_ONLY = {('--simulation-method', 'tensor_network')}
# accepted, but nothing reads it
WITHOUT_EFFECT = {'--output-dir'}


@pytest.fixture
def command(tmp_path, monkeypatch):
    """Run the program in an empty folder and return what the solver found."""
    (tmp_path / 'molecules.json').write_text(json.dumps(MOLECULES))
    monkeypatch.chdir(tmp_path)
    offline = QiskitRuntimeService(channel='local')
    monkeypatch.setattr(VQESolver, '_get_service', lambda self: offline)

    outputs = []
    run_vqe = VQERunner.run_vqe

    def recorded(self, *args):
        outputs.append(run_vqe(self, *args))
        return outputs[-1]

    monkeypatch.setattr(VQERunner, 'run_vqe', recorded)

    def run(arguments):
        monkeypatch.setattr('sys.argv', ['quantum-pipeline', *arguments.split()])
        main()
        (output,) = outputs
        outputs.clear()
        return output.result

    return run


def _option(arguments, name, default):
    found = re.search(rf'{name} (\S+)', arguments)
    return found.group(1) if found else default


def _analytic(arguments):
    """Gradient optimisers run on the statevector path unless an option rules it out."""
    return not re.search(r'COBYLA|Nelder-Mead|Powell|--no-analytic|--shots|cc-pvdz', arguments)


def _exact_energy(basis, scale):
    molecule = gto.M(atom=f'H 0 0 0; H 0 0 {BOND * scale}', basis=basis, verbose=0)
    return fci.FCI(scf.RHF(molecule).run()).kernel()[0]


@pytest.mark.filterwarnings('ignore:Properties of fake_nighthawk')
@pytest.mark.parametrize(
    ('arguments', 'tolerance'), RUNS, ids=[re.sub(r'^.*--seed \d+ ?', '', a) or a for a, _ in RUNS]
)
def test_run_reaches_the_exact_energy(command, arguments, tolerance):
    result = command('--file molecules.json ' + arguments)

    exact = _exact_energy(
        _option(arguments, '--basis', 'sto3g'), float(_option(arguments, '--geometry-scale', 1))
    )
    sampled = '--shots' in arguments
    # no state has less energy than the exact one; sampled values scatter around the true one
    assert result.total_energy > exact - (0.05 if sampled else 1e-9)
    assert result.total_energy < exact + tolerance

    # the reported energy belongs to the reported parameters
    if '--noise' not in arguments and result.initial_data.ansatz.num_qubits <= 8:
        state = Statevector(
            result.initial_data.ansatz.assign_parameters(result.optimal_parameters)
        )
        operator = SparsePauliOp.from_list(list(result.initial_data.hamiltonian))
        assert result.minimum == pytest.approx(
            state.expectation_value(operator).real, abs=0.05 if sampled else 1e-9
        )

    recorded = {
        o: str(getattr(result.initial_data, f))
        for o, f in RECORDED.items()
        if o + ' ' in arguments
    }
    assert recorded == {option: _option(arguments, option, None) for option in recorded}
    method = _option(arguments, '--simulation-method', '').replace('automatic', '')
    assert method in result.initial_data.backend
    assert ('aer' in result.initial_data.backend) == (not _analytic(arguments))

    steps = _option(arguments, '--max-(?:steps|iterations)', None)
    evaluations = _option(arguments, '--max-evaluations', None)
    # for COBYLA the limit counts evaluations
    taken = len(result.iteration_list) if 'COBYLA' in arguments else result.nit
    assert steps is None or taken <= int(steps)
    assert evaluations is None or len(result.iteration_list) <= int(evaluations)


def test_loaded_configuration_repeats_the_dumped_run(command):
    first = command('--file molecules.json --dump --max-steps 5 ' + START)
    (saved,) = Path('run_configs').glob('*.json')

    second = command(f'--file molecules.json --load {saved}')

    assert [row.result for row in second.iteration_list] == [
        row.result for row in first.iteration_list
    ]


def test_every_option_is_tested():
    covered = [arguments.split() for arguments, _ in RUNS]
    used = {word for words in covered for word in words}
    pairs = {pair for words in covered for pair in pairwise(words)}
    root = Path(__file__).parents[1]

    missing = []
    for action in QuantumPipelineArgParser().parser._actions:
        for option in (o for o in action.option_strings if o.startswith('--')):
            if option in WITHOUT_EFFECT:
                assert 'no effect' in action.help
            elif option in TESTED_ELSEWHERE:
                if option not in (root / TESTED_ELSEWHERE[option]).read_text():
                    missing.append(option)
            elif option not in used:
                missing.append(option)
            elif action.choices and not isinstance(action, argparse.BooleanOptionalAction):
                missing += {(option, str(value)) for value in action.choices} - pairs - HOST_ONLY

    assert missing == []
