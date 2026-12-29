"""Frozen core and the energy convention, against real PySCF and the real solver."""

from pathlib import Path

import pytest
from pyscf import gto, mcscf, scf
from qiskit.quantum_info import Statevector

from quantum_pipeline.circuits.initial_states import build_hf_initial_state
from quantum_pipeline.drivers.molecule_loader import load_molecule
from quantum_pipeline.mappers.jordan_winger_mapper import JordanWignerMapper
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.structures.molecule import MoleculeInfo
from tests.molecules import H2

THESIS_MOLECULES = Path(__file__).parents[2] / 'data' / 'molecules.thesis.json'


def _runner(freeze_core, **kwargs):
    return VQERunner(filepath='unused.json', basis_set='sto3g', freeze_core=freeze_core, **kwargs)


@pytest.mark.parametrize(
    'symbols, coords, charge, full_q, frozen_q, core',
    [
        (['H', 'H'], [(0.0, 0.0, 0.0), (0.0, 0.0, 0.7414)], 0, 4, 4, 0.0),
        (
            ['H', 'H', 'H'],
            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.87), (0.0, 0.7534, 0.435)],
            1,
            6,
            6,
            0.0,
        ),
        (['Li', 'H'], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.5949)], 0, 12, 10, -7.798332754),
    ],
)
def test_frozen_core_qubit_count_and_offset(symbols, coords, charge, full_q, frozen_q, core):
    """H2 and H3+ have no core orbital, so freezing leaves the count alone."""
    molecule = MoleculeInfo(symbols=symbols, coords=coords, charge=charge, multiplicity=1)
    mapper = JordanWignerMapper()

    op_full, hf_full = _runner(False).provide_hamiltonian(molecule)
    assert mapper.map(op_full).num_qubits == full_q
    assert hf_full.core_energy is None

    op_frozen, hf_frozen = _runner(True).provide_hamiltonian(molecule)
    assert mapper.map(op_frozen).num_qubits == frozen_q
    # 0.0 for H2 and H3+ is an offset that was computed, not a core that was not frozen.
    assert hf_frozen.core_energy is not None
    assert hf_frozen.core_energy == pytest.approx(core, abs=1e-8)

    # Electronic HF on the active space plus both constants is PySCF's total HF energy.
    e_hf_electronic = (
        Statevector(build_hf_initial_state(hf_frozen))
        .expectation_value(mapper.map(op_frozen))
        .real
    )
    assert hf_frozen.nuclear_repulsion_energy is not None
    assert hf_frozen.reference_energy is not None
    assert e_hf_electronic + hf_frozen.nuclear_repulsion_energy + hf_frozen.core_energy == (
        pytest.approx(hf_frozen.reference_energy, abs=1e-9)
    )


@pytest.mark.parametrize(
    'index, full_q, frozen_q',
    [(3, 14, 12), (4, 14, 12), pytest.param(5, 16, 14, marks=pytest.mark.slow)],
    ids=['BeH2', 'H2O', 'NH3'],
)
def test_active_space_qubit_tier(index, full_q, frozen_q):
    molecule = load_molecule(str(THESIS_MOLECULES))[index]
    mapper = JordanWignerMapper()

    assert mapper.map(_runner(False).provide_hamiltonian(molecule)[0]).num_qubits == full_q
    assert mapper.map(_runner(True).provide_hamiltonian(molecule)[0]).num_qubits == frozen_q


def test_two_unpaired_electrons_stay_unpaired():
    """Freezing both 1s orbitals of triplet O2 takes two electrons of each spin."""
    oxygen = MoleculeInfo(['O', 'O'], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.2075]], multiplicity=3)

    _, hf_data = _runner(True).provide_hamiltonian(oxygen)

    assert (hf_data.num_particles, hf_data.num_spatial_orbitals) == ((7, 5), 8)


def test_h2_energies_identical_with_and_without_freeze_core():
    mapper = JordanWignerMapper()
    op_full = mapper.map(_runner(False).provide_hamiltonian(H2)[0])
    op_frozen = mapper.map(_runner(True).provide_hamiltonian(H2)[0])

    diff = (op_full - op_frozen).simplify()

    # simplify keeps one all-identity term when everything cancels
    assert diff.num_qubits == 4
    assert len(diff) == 1
    assert diff.coeffs[0] == 0


def test_trajectory_tail_label_input_and_minimum_agree():
    """One energy convention, checked on a real trajectory."""
    runner = _runner(
        True,
        # The constructor defaults are COBYLA and 1024 shots; both are named for exactness.
        optimizer='L-BFGS-B',
        ansatz_type='EfficientSU2',
        ansatz_reps=3,
        default_shots=None,
        seed=4,
        max_steps=300,
        max_evaluations=20_000,
    )

    result = runner.run_vqe(H2, runner.backend_config).result

    # Pins this seed's trajectory; the invariant is minimum <= min(step energies).
    assert float(result.minimum) <= min(float(p.result) for p in result.step_list) + 1e-12
    assert float(result.minimum) == pytest.approx(
        min(float(p.result) for p in result.step_list), abs=1e-12
    )
    assert float(result.total_energy) == pytest.approx(
        float(result.minimum) + float(result.nuclear_repulsion_energy), abs=1e-12
    )
    # H2 has no core orbital: the offset is nuclear repulsion plus an explicit 0.0.
    assert result.core_energy == 0.0
    assert float(result.total_energy) == pytest.approx(-1.1372702, abs=1e-6)


@pytest.mark.slow
def test_lih_frozen_core_run_is_within_chemical_accuracy_of_fci():
    """A reported LiH total lands within 1.6 mHa above its frozen-core FCI reference."""
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto3g', verbose=0)
    casci = mcscf.CASCI(scf.RHF(mol).run(), 5, 2)
    casci.frozen = 1
    fci_total = casci.kernel()[0]
    lih = MoleculeInfo(
        symbols=['Li', 'H'], coords=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.6)], charge=0, multiplicity=1
    )
    runner = _runner(
        True,
        optimizer='L-BFGS-B',
        ansatz_type='ExcitationPreserving',
        ansatz_reps=1,
        default_shots=None,
        # One repetition keeps the run short, but most starts then stop 20 mHa above, at HF:
        # 6 of 10 seeds with this push, all 10 with the default one.
        init_strategy='hf',
        init_sigma=0.5,
        seed=1000,
        max_steps=120,
        max_evaluations=20_000,
    )

    result = runner.run_vqe(lih, runner.backend_config).result

    assert result.core_energy == pytest.approx(-7.796219568777, abs=1e-8)
    assert float(result.total_energy) >= fci_total - 1e-9
    assert float(result.total_energy) - fci_total < 1.6e-3
