---
title: "Basic Usage: CLI Syntax and Workflows"
description: "CLI syntax and common workflows for Quantum Pipeline: config files, ansatz and initialization choices, simulation options, output layout and log levels."
---

# Basic Usage

## CLI syntax

```bash
quantum-pipeline [OPTIONS]

# or equivalently:
python -m quantum_pipeline [OPTIONS]
```

Only `--file` is required. All other flags have defaults defined in
[`defaults.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/defaults.py).

```bash
quantum-pipeline --file data/molecules.json
```

Without `--shots` a run is exact: expectation values come from the statevector, with no
sampling. `--exact` is therefore optional (see [Configuration](../usage/configuration.md#-exact)).

To process a single molecule by its 0-based index:

```bash
quantum-pipeline --file data/molecules.json --molecule-index 0
```

## Common workflows

=== "Quick test"
    ```bash
    quantum-pipeline \
        --file data/molecules.json \
        --max-steps 10
    ```

=== "Full run with report"
    ```bash
    quantum-pipeline \
        --file data/molecules.json \
        --basis cc-pvdz \
        --max-steps 200 \
        --optimizer L-BFGS-B \
        --report
    ```

=== "GPU-accelerated"
    ```bash
    quantum-pipeline \
        --file data/molecules.json \
        --gpu \
        --simulation-method statevector \
        --max-steps 150
    ```

=== "With Kafka streaming"
    ```bash
    quantum-pipeline \
        --file data/molecules.json \
        --kafka \
        --max-steps 100
    ```

    If the broker is unreachable, the run exits with code 1 after spooling the results to `gen/undelivered/`.

## Configuration files

`--dump` saves the current CLI configuration. It writes a JSON file to
`run_configs/` with a name built from the molecule file, basis set, optimizer,
backend, and date (for example `molecules-cc-pvdz-L-BFGS-B-local-20260613.json`).
The run then continues as normal; `--dump` does not skip the simulation. The example
picks the first molecule (H2): in `cc-pvdz` the other molecules in `data/molecules.json`
need far more qubits than a statevector simulation can hold (see [Basis Sets](../scientific/basis-sets.md)):

```bash
quantum-pipeline \
    --file data/molecules.json \
    --molecule-index 0 \
    --basis cc-pvdz \
    --max-steps 200 \
    --optimizer L-BFGS-B \
    --dump
```

`--load` points the run at a saved configuration file:

```bash
quantum-pipeline --file data/molecules.json --load run_configs/my_config.json
```

The loaded values are applied and win over every CLI flag, including `--exact`,
so a flag on the command line cannot override what the file says.
A config dumped from a run with sampled shots stores those shots, so reloading it
with a gradient optimizer exits with code 2 (usage plus one error line).
Dump from a run without `--shots`, which is exact.

The dumped JSON mirrors the CLI arguments. For the field names, see
[`defaults.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/defaults.py).

## Ansatz and initialization

Three ansatz types are supported: `EfficientSU2` (default), `RealAmplitudes`, and `ExcitationPreserving`.

```bash
quantum-pipeline --file data/molecules.json --ansatz RealAmplitudes
```

The entanglement pattern is fixed per ansatz and is not a command-line option.

Two initialization strategies are available, `--init-strategy random` (the
default) and `--init-strategy hf`, but what they do depends on the ansatz:


| Ansatz | Parameters start at | Effect of `--init-strategy hf` |
|--------|---------------------|--------------------------------|
| `EfficientSU2` | Uniform [0, 2pi) | Runs a pre-optimization that finds parameters reproducing the Hartree-Fock state. At 2 repetitions an optimizer can stall there, see below |
| `RealAmplitudes` | Uniform [0, 2pi) | Runs the same pre-optimization |
| `ExcitationPreserving` | A small jitter off zero, applied on top of the Hartree-Fock determinant the circuit always starts from | Narrows the jitter (standard deviation 0.01 instead of 0.5); the Hartree-Fock reference is built into the circuit either way |


With `hf` at the default 2 repetitions, a gradient optimizer can stop at the Hartree-Fock energy; see [Hartree-Fock initialization](../scientific/vqe-algorithm.md#hartree-fock-initialization).

For `EfficientSU2` and `RealAmplitudes`, `hf` falls back to random, with a
warning, only when no Hartree-Fock data is available. What the strategies did in
the runs so far is described under
[`--init-strategy`](../usage/configuration.md#-init-strategy).

`ExcitationPreserving` needs Hartree-Fock data to build its initial state; the
CLI always supplies that from the PySCF driver, so only a programmatic run that
omits it can fail. See
[Ansatz Construction](../scientific/vqe-algorithm.md#ansatz-construction) for
why each ansatz starts where it does.

## Simulation methods

The `--simulation-method` flag selects the Aer simulator backend:

| Method | Description |
|--------|-------------|
| `statevector` | Dense statevector simulation (default) |
| `automatic` | Aer selects the best method based on circuit and noise model |
| `density_matrix` | Dense density matrix, for noisy circuits |
| `matrix_product_state` | Tensor-network MPS, lower memory for large circuits |
| `tensor_network` | GPU-only, needs a cuQuantum build of Aer |

`tensor_network` requires the `--gpu` flag.

## Output structure

Results are saved under the `gen/` directory. The `--output-dir` flag is accepted but currently has no effect; output always goes to `gen/`.

```
gen/
  graphs/
    molecule_plots/
    operator_plots/
    complex_operator_plots/
    energy_plots/
    ansatz/
    ansatz_decomposed/
  performance_metrics/
  *.pdf
```

PDF reports are generated when `--report` is passed. See an
[example report](https://qp-docs.codextechnologies.org/mkdocs/quantum_report.pdf).
The `ansatz/` and `ansatz_decomposed/` directories contain circuit diagrams that
often are too large to fit into the PDF, especially for larger molecules.
See [ansatz](https://qp-docs.codextechnologies.org/mkdocs/ansatz_H_H.png) and
[decomposed ansatz](https://qp-docs.codextechnologies.org/mkdocs/ansatz_decomposed_H_H.png)
for H2.

## Log levels

Control verbosity with `--log-level`:

```bash
# Minimal output
quantum-pipeline --file data/molecules.json --log-level ERROR

# Default
quantum-pipeline --file data/molecules.json --log-level INFO

# Verbose
quantum-pipeline --file data/molecules.json --log-level DEBUG
```

## Performance monitoring

Enable system resource tracking during simulation:

```bash
quantum-pipeline \
    --file data/molecules.json \
    --enable-performance-monitoring \
    --performance-interval 30 \
    --performance-pushgateway http://localhost:9091 \
    --performance-export-format both
```

Or via environment variables:

```bash
export MONITORING_ENABLED=true
export PUSHGATEWAY_URL=http://localhost:9091
export MONITORING_INTERVAL=10
export MONITORING_EXPORT_FORMAT=both
quantum-pipeline --file data/molecules.json
```

See [Monitoring](../monitoring/index.md) for more.

## Recipes - basic parameter combinations

**Fast prototyping**

```bash
quantum-pipeline \
    --file data/molecules.json \
    --basis sto3g \
    --max-steps 50 \
    --optimizer COBYLA
```

**Balanced**

```bash
quantum-pipeline \
    --file data/molecules.json \
    --basis sto3g \
    --max-steps 150 \
    --optimizer L-BFGS-B \
    --ansatz-reps 2
```

**High accuracy**

```bash
quantum-pipeline \
    --file data/molecules.json \
    --basis cc-pvdz \
    --convergence \
    --threshold 1e-8 \
    --optimizer L-BFGS-B \
    --init-strategy hf \
    --ansatz-reps 5
```

## Python API

The pipeline can also be used programmatically. The [`VQERunner`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/runners/vqe_runner.py)
class accepts parameters similar to the CLI:

```python
from quantum_pipeline.runners.vqe_runner import VQERunner

runner = VQERunner(
    filepath='data/molecules.json',
    basis_set='sto3g',
    max_steps=300,
    optimizer='L-BFGS-B',
    default_shots=None,  # exact expectation values, needed by L-BFGS-B
    init_strategy='hf',
    seed=42,
)
runner.run()

# Results are stored per molecule
for result in runner.run_results:
    print(f'{result.basis_set}: {result.vqe_result.total_energy:.6f} Ha')
    print(f'  Exact: {result.exact_energy}')  # None when the molecule is too large
    print(f'  Outcome: {result.outcome_class}')  # None when it is invalid or not known
    print(f'  Evaluations: {len(result.vqe_result.iteration_list)}')
    print(f'  Steps: {result.vqe_result.nit}')
    print(f'  Stop reason: {result.vqe_result.stop_reason}')
    print(f'  Total time: {result.total_time:.2f}s')
```

The constructor defaults differ from the CLI: when you omit them it uses the
`COBYLA` optimizer (CLI default is `L-BFGS-B`) and `ansatz_reps=3` (CLI default is
2). The constructor samples 1024 shots by default (`default_shots=1024`), and a
gradient optimizer such as `L-BFGS-B` refuses sampled shots. `default_shots=None` gives
exact expectation values, which is what the CLI does when you leave out `--shots`.
`max_evaluations` defaults to `None`, no evaluation ceiling, while the CLI's
`--max-evaluations` defaults to 30000.

Pass these explicitly to reproduce a CLI run. For the full constructor signature,
see the [source](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/runners/vqe_runner.py).

## Next steps

- [Configuration Reference](../usage/configuration.md) - all available parameters
- [Optimizer Guide](../usage/optimizers.md) - choosing the right optimizer
- [Simulation Methods](../usage/simulation-methods.md) - backend details
- [Examples](../usage/examples.md) - more use cases
