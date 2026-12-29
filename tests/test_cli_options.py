"""Every command-line option in a real H2 run, checked against the exact energy.

Each run goes through `main()` with the arguments a user would type; only IBM's service is
replaced, by its offline copy. The exact energy comes from PySCF, which never sees our code.
`test_every_option_is_tested` fails when an option, or one of its values, has no case.

A run must fail when the program ignores the option it is about. Options set to their default have
nothing to show, so they share one run.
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
    {'symbols': ['Li', 'H'], 'coords': [[0, 0, 0], [0, 0, 1.5949]]},
]

# From this start point every gradient optimiser reaches the exact energy.
START = (
    '--molecule-index 1 --ansatz ExcitationPreserving --ansatz-reps 2 '
    '--init-strategy hf --init-sigma 0.5 --seed 1 '
)
SMALL = START.replace('--ansatz-reps 2', '--ansatz-reps 1')
# next to the Hartree-Fock state, for runs too short to go far
NEAR = SMALL.replace('--init-sigma 0.5', '--init-sigma 0.01')

# (arguments, how far above the exact energy the result may lie, in Ha)
CHEMICAL_ACCURACY = 1.6e-3
CORRELATION = 0.0206  # the Hartree-Fock energy of H2 lies this far up
RUNS = [
    # gradient optimisers on the analytic path
    (
        '--molecule-index 1 --ansatz ExcitationPreserving --ansatz-reps 2 --seed 1 '
        '--optimizer L-BFGS-B --init-strategy random --basis sto3g --no-freeze-core '
        '--max-evaluations 30000',
        1e-6,
    ),
    *[
        (START + f'--optimizer {name}', 1e-6)
        for name in ('BFGS', 'CG', 'TNC', 'SLSQP', 'trust-constr')
    ],
    # with scipy's own second derivative this start point ends 125 mHa too high
    (START.replace('--seed 1', '--seed 2') + '--optimizer Newton-CG', 1e-6),
    # optimisers without a gradient; Powell needs thousands of evaluations to finish
    (SMALL + '--optimizer COBYLA --max-steps 300', CHEMICAL_ACCURACY),
    (SMALL + '--optimizer Nelder-Mead --max-steps 200', 2 * CORRELATION),
    (SMALL + '--optimizer Powell --max-evaluations 300', 2 * CORRELATION),
    # circuits and start points
    ('--molecule-index 1 --ansatz EfficientSU2 --ansatz-reps 3 --seed 4', 1e-6),
    ('--molecule-index 1 --ansatz RealAmplitudes --ansatz-reps 3 --seed 3', 1e-6),
    # the molecule; the bounds are tight enough to fail with the energy of a smaller basis
    (START + '--geometry-scale 1.5', 1e-6),
    (NEAR + '--basis 6-31g --max-steps 1', 0.03),
    (NEAR + '--basis cc-pvdz --max-evaluations 1', 0.045),
    # simulators
    *[
        (
            START + f'--no-analytic --simulation-method {method} --optimization-level {level} '
            '--max-steps 40',
            1e-6,
        )
        for level, method in enumerate(
            ('automatic', 'statevector', 'density_matrix', 'matrix_product_state')
        )
    ],
    (SMALL + '--optimizer COBYLA --shots 2000 --max-evaluations 40', 0.1),
    (
        NEAR + '--optimizer COBYLA --shots 2000 --noise fake_jakarta --max-evaluations 5',
        0.3,
    ),
]

# arguments -> steps and evaluations of the run
LIMITS = {
    '--max-steps 3': (3, 5),
    '--max-iterations 3': (3, 5),
    '--max-evaluations 4': (2, 4),
}
FROZEN = (
    '--molecule-index 2 --freeze-core --init-strategy hf --init-sigma 0.01 '
    '--ansatz ExcitationPreserving --ansatz-reps 1 --max-steps 1'
)
COARSE = START + '--convergence --threshold 1e-2'
REPORT = START + '--report --max-steps 1'
DUMP = START + '--dump --max-steps 5'
EXACT = SMALL + '--optimizer COBYLA --shots 100 --exact --max-evaluations 1'
LEVELS = [SMALL + f'--no-analytic --max-evaluations 1 --optimization-level {n}' for n in range(4)]
COMMANDS = [
    *(arguments for arguments, _ in RUNS),
    *LIMITS,
    FROZEN,
    COARSE,
    REPORT,
    DUMP,
    EXACT,
    *LEVELS,
]

# option -> the field of the result that has to repeat its value
RECORDED = {
    '--optimizer': 'optimizer',
    '--ansatz': 'ansatz_name',
    '--ansatz-reps': 'ansatz_reps',
    '--seed': 'seed',
    '--init-strategy': 'init_strategy',
    '--init-sigma': 'init_sigma',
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
    '--load': __file__,
    '--log-level': PARSER,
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


@pytest.mark.parametrize(('arguments', 'expected'), LIMITS.items())
def test_limit_ends_the_run(command, arguments, expected):
    result = command('--file molecules.json ' + START + arguments)

    assert (result.nit, len(result.iteration_list)) == expected
    assert result.budget_hit


def test_a_coarse_threshold_stops_early(command):
    """With the default threshold this start point needs more than 20 steps."""
    result = command('--file molecules.json ' + COARSE)

    assert result.stop_reason == 'CONVERGED'
    assert result.nit < 5


def test_freeze_core_leaves_the_core_out(command):
    result = command('--file molecules.json ' + FROZEN)

    # 12 qubits and no core energy without the option
    assert result.initial_data.num_qubits == 10
    assert result.core_energy == pytest.approx(-7.7983328, abs=1e-6)


def test_excitation_preserving_starts_at_hartree_fock_without_a_choice(command):
    arguments = '--molecule-index 1 --ansatz ExcitationPreserving --max-steps 1'
    used = command('--file molecules.json ' + arguments).initial_data

    assert (used.init_strategy, used.init_sigma) == ('hf', 0.1)


def test_exact_wins_over_shots(command):
    assert command('--file molecules.json ' + EXACT).initial_data.default_shots is None


def test_a_higher_optimization_level_gives_a_smaller_circuit(command):
    sizes = [
        command('--file molecules.json ' + level).initial_data.ansatz.size() for level in LEVELS
    ]

    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] > sizes[3]


def test_report_is_written(command):
    command('--file molecules.json ' + REPORT)

    (report,) = Path('gen').rglob('*.pdf')
    assert report.read_bytes().startswith(b'%PDF')


def test_loaded_configuration_repeats_the_dumped_run(command):
    first = command('--file molecules.json ' + DUMP)
    (saved,) = Path('run_configs').glob('*.json')

    second = command(f'--file molecules.json --load {saved}')

    assert [row.result for row in second.iteration_list] == [
        row.result for row in first.iteration_list
    ]


def test_every_option_is_tested():
    covered = [arguments.split() for arguments in COMMANDS]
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
