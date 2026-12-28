"""Compute the reference energies of every molecule and geometry scale in a molecule file.

Run from the repository root; the printed table is shorter than the rows of --output:
    python scripts/screen_molecules.py [--file data/molecules.grid.json] [--basis sto3g]
        [--output screen.json]

One row per molecule and scale, core orbitals frozen, energies in Ha:
- hf_energy, mp2_energy, exact_energy: totals; correlation_energy: Hartree-Fock minus exact
- neighbour_gap: the lowest energy with one electron more or less, minus the exact energy.
  Negative: a circuit that does not keep the number of electrons, such as EfficientSU2, can end
  below the exact energy of this molecule. Empty when one of the two cannot be computed.
- error: why the row has no energies, for example Hartree-Fock that does not converge
"""

import argparse
import json
from pathlib import Path

from quantum_pipeline.drivers.geometry import scale_geometry
from quantum_pipeline.drivers.hartree_fock import exact_energy
from quantum_pipeline.drivers.molecule_loader import load_molecule, load_molecule_names
from quantum_pipeline.runners.vqe_runner import VQERunner
from quantum_pipeline.structures.molecule import MoleculeInfo


def screen(name: str, molecule: MoleculeInfo, scale: float, basis: str) -> dict:
    row = {'name': name, 'geometry_scale': scale}
    runner = VQERunner('unused', basis, freeze_core=True, geometry_scale=scale)
    try:
        integrals, hf_data = runner.provide_hamiltonian(scale_geometry(molecule, scale))
    except (ValueError, RuntimeError) as e:
        return {**row, 'error': str(e)}

    electrons = sum(hf_data.num_particles)
    exact = exact_energy(integrals, electrons)
    if exact is None:
        return {**row, 'error': 'too large for an exact energy, or it did not converge'}

    # at least one electron, and at most two per orbital
    possible = [n for n in (electrons - 1, electrons + 1) if 0 < n <= 2 * len(integrals.one_body)]
    neighbours = [exact_energy(integrals, n) for n in possible]
    # the lower one is not known when one of them is missing
    gap = None if not neighbours or None in neighbours else min(neighbours) - exact
    total = exact + hf_data.nuclear_repulsion_energy + hf_data.core_energy

    return {
        **row,
        'qubits': 2 * hf_data.num_spatial_orbitals,
        'electrons': electrons,
        'hf_energy': hf_data.reference_energy,
        'mp2_energy': hf_data.mp2_energy,
        'exact_energy': total,
        'correlation_energy': hf_data.reference_energy - total,
        'neighbour_gap': gap,
        'error': None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--file', default='data/molecules.grid.json')
    parser.add_argument('--basis', default='sto3g')
    parser.add_argument('--output', type=Path, help='write the rows as JSON')
    args = parser.parse_args()

    # `scales` is a field of the grid file only
    entries = json.loads(Path(args.file).read_text())
    rows = [
        screen(name, molecule, scale, args.basis)
        for name, molecule, entry in zip(
            load_molecule_names(args.file), load_molecule(args.file), entries, strict=True
        )
        for scale in entry.get('scales', [1.0])
    ]

    print(
        f'{"molecule":9}{"scale":>6}{"qubits":>7}{"exact":>13}{"correlation":>12}{"neighbour":>11}'
    )
    for row in rows:
        start = f'{row["name"]:9}{row["geometry_scale"]:6.2f}'
        if row['error']:
            print(f'{start}  {row["error"]}')
            continue

        gap = 'none' if row['neighbour_gap'] is None else f'{row["neighbour_gap"]:+.4f}'
        print(
            f'{start}{row["qubits"]:7}{row["exact_energy"]:13.6f}'
            f'{row["correlation_energy"]:12.6f}{gap:>11}'
        )

    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + '\n')
        print(f'{len(rows)} rows written to {args.output}')


if __name__ == '__main__':
    main()
