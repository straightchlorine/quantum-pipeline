---
title: "Configuration Reference: CLI Flags"
description: "Reference for the quantum-pipeline CLI flags: simulation, VQE, backend, output, monitoring and Kafka options, with defaults and how CLI flags override them."
---

# Configuration Reference

Complete reference for all CLI flags accepted by `quantum-pipeline`.

## Configuration Layers

Highest priority first:

| Layer | Source | Purpose |
|-------|--------|---------|
| Config file | File passed with `--load` | Overrides the CLI flags |
| CLI arguments | Flags passed to `quantum-pipeline` | Runtime overrides |
| Defaults | [`defaults.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/defaults.py) | Built-in fallback values |

A config file passed with `--load` is read and validated, and its values then
override the CLI flags, including [`--exact`](#-exact) (see the `--load` flag below).

Static settings (supported optimizers, basis sets, simulation methods, output
directories) live in
[`settings.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/settings.py)
and are not meant to be changed at runtime.

Parsed arguments are assembled into typed dataclasses
([`BackendConfig`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/module/backend.py),
[`ProducerConfig`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/module/producer.py),
[`SecurityConfig`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/module/security.py))
by
[`ConfigurationManager`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/parsing/configuration_manager.py).

!!! note "Environment Variables"
    Some environment variables are supported for performance monitoring
    (`MONITORING_*`) and Docker deployments (`CONTAINER_TYPE`, `KAFKA_SERVERS`),
    but they do not participate in the three-layer hierarchy.

## Quick Reference

| Category | Flag | Type | Default | Description |
|----------|------|------|---------|-------------|
| Required | `--file` / `-f` | path | - | Molecule data file (JSON) |
| Input | `--molecule-index` | int | `None` | Process single molecule by 0-based index |
| Simulation | `--basis` / `-b` | choice | `sto3g` | Basis set (`sto3g`, `6-31g`, `cc-pvdz`) |
| Simulation | `--ansatz` | choice | `EfficientSU2` | Ansatz type (`EfficientSU2`, `RealAmplitudes`, `ExcitationPreserving`) |
| Simulation | `--ansatz-reps` / `-ar` | int | `2` | Ansatz circuit repetitions |
| Simulation | `--ibm` | flag | `false` | Use IBM Quantum backend (disables local Aer) |
| Simulation | `--min-qubits` | int | `None` | Minimum qubit count (IBM only) |
| Simulation | `--freeze-core` | flag | `false` | Leave out the core electrons, for fewer qubits |
| Simulation | `--geometry-scale` | float | `1.0` | Multiply every distance between the atoms (0.1 to 10.0) |
| VQE | `--max-steps` | int | `300` | Maximum optimiser steps; ignored under `--convergence` |
| VQE | `--max-iterations` | int | none | Deprecated alias of `--max-steps`; cannot be combined with it |
| VQE | `--max-evaluations` | int | `30000` | Ceiling on energy evaluations, independent of `--max-steps`; also the bound under `--convergence` |
| VQE | `--convergence` | flag | `false` | Enable convergence-based stopping |
| VQE | `--threshold` | float | `1e-6` | Convergence threshold (Hartree) |
| VQE | `--optimizer` | choice | `L-BFGS-B` | Optimization algorithm |
| VQE | `--init-strategy` | choice | `hf` for `ExcitationPreserving`, else `random` | Where the angles start; `hf` with `EfficientSU2` stalls at 2 repetitions, so use `--ansatz-reps 3`, see [below](#-init-strategy) |
| VQE | `--init-sigma` | float | `0.1` with `hf` | Width of the random push from the Hartree-Fock start, see [below](#-init-sigma) |
| VQE | `--seed` | int | `None` | Random seed for reproducibility |
| Output | `--output-dir` | path | `./gen` | Output directory; currently has no effect, output goes to `gen/` |
| Output | `--log-level` | choice | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| Backend | `--shots` | int | none (exact) | Sample with this many shots (must be positive); without it the run is exact |
| Backend | `--exact` | flag | `false` | Exact expectation values; already the default without `--shots`, overrides `--shots` |
| Backend | `--no-analytic` | flag | `false` | Keep the Aer exact path where the analytic path would apply; for benchmarking |
| Backend | `--optimization-level` | int | `3` | Circuit optimization level (0-3) |
| Features | `--report` | flag | `false` | Generate PDF report |
| Features | `--dump` | flag | `false` | Save config to JSON |
| Features | `--load` | path | - | Load config from JSON |
| Features | `--gpu` | flag | `false` | Enable GPU acceleration |
| Features | `--simulation-method` | choice | `statevector` | Aer simulation method |
| Features | `--noise` | string | `None` | Noise model backend name |
| Monitoring | `--enable-performance-monitoring` | flag | `false` | Enable resource monitoring |
| Monitoring | `--performance-interval` | int | `30` | Metrics collection interval (seconds) |
| Monitoring | `--performance-pushgateway` | string | `None` | Prometheus PushGateway URL |
| Monitoring | `--performance-export-format` | choice | `both` | Export format (`json`, `prometheus`, `both`) |
| Kafka | `--kafka` | flag | `false` | Enable Kafka streaming |
| Kafka | `--servers` | string | `localhost:9092` | Bootstrap servers |
| Kafka | `--topic` | string | `experiment.vqe` | Topic name |
| Kafka | `--retries` | int | `3` | Send retry attempts |
| Kafka | `--retry-delay` | int | `2` | Retry delay (seconds) |
| Kafka | `--internal-retries` | int | `0` | Kafka-internal retries (risk of duplicates) |
| Kafka | `--acks` | choice | `all` | Ack level (`0`, `1`, `all`) |
| Kafka | `--timeout` | int | `10` | Request timeout (seconds) |
| Security | `--ssl` | flag | `false` | Enable SSL/TLS for Kafka |
| Security | `--disable-ssl-check-hostname` | flag | `false` | Disable hostname verification (testing only) |
| Security | `--sasl-ssl` | flag | `false` | Enable SASL_SSL |
| Security | `--ssl-password` | string | `None` | SSL private key password |
| Security | `--ssl-dir` | path | `./secrets/` | SSL certificates directory |
| Security | `--ssl-cafile` | path | `None` | CA certificate file |
| Security | `--ssl-certfile` | path | `None` | Client certificate file |
| Security | `--ssl-keyfile` | path | `None` | Client private key file |
| Security | `--ssl-crlfile` | path | `None` | Certificate revocation list |
| Security | `--ssl-ciphers` | string | `None` | SSL cipher suite |
| Security | `--sasl-mechanism` | choice | - | SASL method (`PLAIN`, `GSSAPI`, `SCRAM-SHA-256`, `SCRAM-SHA-512`) |
| Security | `--sasl-plain-username` | string | `None` | SASL username |
| Security | `--sasl-plain-password` | string | `None` | SASL password |
| Security | `--sasl-kerberos-service-name` | string | `kafka` | Kerberos service name |
| Security | `--sasl-kerberos-domain-name` | string | `None` | Kerberos domain |

## Simulation Flags

### `--file` / `-f` (required)

Path to the molecule data file in JSON format. The file must contain an array
of molecule objects with `symbols`, `coords`, `multiplicity`, `charge`, `units`,
and `masses` fields.

```bash
quantum-pipeline --file data/molecules.json
```

### `--molecule-index`

Process only the molecule at this 0-based index. Without this flag, all
molecules in the file are processed sequentially. The streamed result carries
the molecule's position in the file as its `molecule_id`, so a run with
`--molecule-index 3` is recorded as molecule 3. The value must be a non-negative
integer; an index past the end of the file exits with code 2 and a message that
gives the valid range for that file.

```bash
quantum-pipeline -f data/molecules.json --molecule-index 1
```

### `--basis` / `-b`

Basis set for quantum chemistry calculations.

| Basis Set | Accuracy | Speed | Qubits (H\(_2\)O) |
|-----------|----------|-------|---------------|
| `sto3g` | Low | Very fast | 14 |
| `6-31g` | Medium | Medium | 26 |
| `cc-pvdz` | High | Slow | 48 |

### `--ansatz`

Ansatz circuit type for the parameterized quantum circuit. The entanglement
pattern is fixed per ansatz and is not configurable.

| Ansatz | Rotations | Entangling layer | Notes |
|--------|-----------|------------------|-------|
| `EfficientSU2` (default) | RY and RZ | CNOTs, reverse-linear | General-purpose; supports `--init-strategy hf`; at 2 repetitions `hf` can stall at the Hartree-Fock energy, see [`--init-strategy`](#-init-strategy) |
| `RealAmplitudes` | RY only | CNOTs, reverse-linear | Half the parameters of `EfficientSU2`; reaches only states with real amplitudes; supports `--init-strategy hf` |
| `ExcitationPreserving` | RZ | XX+YY rotations, all-to-all | Preserves particle number; starts with `--init-strategy hf` unless you choose `random` |

See [Ansatz Construction](../scientific/vqe-algorithm.md#ansatz-construction)
for parameter counts and the reasoning behind each configuration.

### `--ansatz-reps` / `-ar`

Number of repetitions for the ansatz circuit. More reps means more parameters
and a more expressive circuit, but longer optimization. Default: `2`.

### `--ibm`

Switch from local Aer simulator to IBM Quantum backend. Requires the
`IBM_RUNTIME_CHANNEL`, `IBM_RUNTIME_INSTANCE` and `IBM_RUNTIME_TOKEN` environment
variables; the channel is `ibm_quantum`, `ibm_cloud` or `local`, and the run stops
with an error if any variable is missing or the channel is another value.
GPU acceleration applies only to the local Aer backend, so `--gpu` has no
effect with `--ibm`.

Hardware cannot be exact, so `--ibm` without `--shots` samples 1024 shots. Pair it
with a gradient-free optimizer such as `COBYLA`, because a gradient optimizer,
including the default `L-BFGS-B`, refuses sampled shots.

### `--min-qubits`

Minimum qubit count for IBM backend selection. Only valid with `--ibm`.

### `--freeze-core`

Leaves the core electrons out of the simulation: the innermost electrons of every
atom heavier than helium. Off by default.

Each orbital frozen this way saves two qubits. LiH then needs 10 instead of 12 at
STO-3G, BeH\(_2\) and H\(_2\)O 12 instead of 14, and NH\(_3\) 14 instead of 16.
H\(_2\) has no core electrons, so the flag changes nothing there.

The frozen electrons still count in the energy. The pipeline computes their part
once and adds it to the total, so totals with and without the flag can be compared.
The exact total ends up less than 0.4 mHa higher for LiH, BeH\(_2\), H\(_2\)O and
NH\(_3\). This was computed with PySCF at STO-3G, for the geometries in
`data/molecules.thesis.json`.

- **Total energy** - the log, the PDF report, the `qp_vqe_minimum_energy` metric and
  the `total_energy` column of the `vqe_results` table.
- **Electronic energy** - the total without the nuclear repulsion and the frozen
  core. The evaluation and step rows hold it, and so does the `minimum_energy` column
  of `vqe_results`.

### `--geometry-scale`

Multiplies every distance between the atoms by one factor before the Hamiltonian is
computed. The default is 1.0, the geometry in the data file. With 1.25 every bond is
25 % longer, and the angles stay the same.

```bash
quantum-pipeline -f data/molecules.grid.json --freeze-core --geometry-scale 1.25
```

A stretched molecule is harder for Hartree-Fock. The
[correlation energy](../scientific/vqe-algorithm.md#ansatz-construction), the part it
misses, grows with the factor for every molecule in that file. For H\(_2\)O it is
50 mHa at 1.0 and 150 mHa at 1.5, computed with PySCF at STO-3G with a frozen core.

Factors from 0.1 to 10.0 are accepted, but not every one gives a result. When
Hartree-Fock does not converge, that molecule fails with an error and the run goes on
with the next one. At STO-3G this happens at 3.0 for HF and OH\(^-\), and on some machines for BH.

## VQE Flags

### `--max-steps`

Maximum number of optimiser steps. Default: `300`. Steps and evaluations are
defined in [Analytic Gradient Path](../scientific/analytic-gradient.md). This
limit does not depend on how many evaluations a step takes.

The run ends at the step limit or at [`--max-evaluations`](#-max-evaluations),
whichever it reaches first. The step limit is the same for every molecule, so a
run that stops at, say, a tenth of the budget means the same thing for H\(_2\)
and for a larger molecule.

A run that ends on the last allowed step is recorded as a budget hit, meaning a
limit ended it, unless SciPy reports convergence (see
[What a Run Records](#what-a-run-records)). Under a
step limit the pipeline also pins most optimisers' convergence tolerances, and
COBYLA and TNC do not count steps the way the others do; see
[What the Flags Do](optimizers.md#what-the-flags-do). Use
[`--convergence`](#-convergence-and-threshold) to stop on a threshold instead;
`--max-steps` is then ignored and a warning is logged.

### `--max-iterations`

Deprecated alias of `--max-steps`. It logs a warning and sets the step limit to
the value given. Replace it with `--max-steps`; the number keeps its meaning as
a count of optimiser steps. Giving both flags exits with code 2.

It does not limit evaluations; those are bounded by
[`--max-evaluations`](#-max-evaluations). It has no default of its own, so a run
without any step flag takes `300` steps. A saved configuration file is treated
differently from the flag; see [`--load`](#-load).

### `--max-evaluations`

Ceiling on energy evaluations. Default: `30000`. It is independent of
`--max-steps` and applies to every optimiser.

A step can cost several evaluations. A gradient optimiser on the Aer path
(`--gpu`, `--noise`, `--no-analytic` or more than 16 qubits) spends one per
parameter plus one on each gradient, so the ceiling can end a run before the step
limit does. See
[Two Ways to Get a Gradient](../scientific/analytic-gradient.md#two-ways-to-get-a-gradient).

Under [`--convergence`](#-convergence-and-threshold) it is the pipeline's own
bound on the run. A convergence run has no step limit, so without the ceiling
only SciPy's own step cap would bound it, and the result could be too large to
stream.

When the ceiling is reached the run stops, returns the best energy seen so far,
logs that the limit was reached, and is recorded with success set to false.

Each evaluation is one recorded row, so the ceiling also bounds the size of the
streamed record; see
[Kafka record size](../deployment/docker-compose.md#kafka-record-size).

### What a Run Records

Every result carries the following alongside the energy:

- **Evaluations and steps.** A run keeps one row per evaluation and one row per
  step. Step rows carry the cumulative wall time and, on
  the analytic path, the gradient norm. A step row's energy and standard
  deviation are those of the evaluation at the step's parameters. `nfev` is the
  number of evaluations the run made, which is the number of evaluation rows.
  `nit` is the number of steps recorded, which is the number of step rows
  without the row for the starting point. Both mean the same for every
  optimiser and however the run ends. SciPy's own counts differ for some
  optimisers (`Newton-CG` leaves the two evaluations per second derivative out of
  `nfev`, `trust-constr` and `Nelder-Mead` count the starting point as an
  iteration, `COBYLA` reports no `nit`), so the log gives them once at `INFO` when they differ from the stored
  counts, and they are not stored.
- **Stop reason.** One of five values the pipeline decides from its own counters
  and SciPy's success flag, never from SciPy's wording:
  `CONVERGED` when the optimiser's own test passed, even on the last allowed
  step; `MAX_STEPS_REACHED` when the step limit was reached without convergence;
  `MAX_EVALUATIONS_REACHED` when the evaluation limit was reached, by the
  pipeline's count or by the optimiser's own cap; `CALLBACK_STOP` when a step
  callback stopped the run; and `OPTIMIZER_STOPPED` when the optimiser reported
  failure with no limit reached, for example a loss of precision. When both limits
  are spent, the step limit is named. A result built outside the solver can carry
  no stop reason, which the Prometheus label shows as `unknown`. The log gives the
  stop reason and the optimiser message at `DEBUG` (see [`--log-level`](#-log-level)).
- **Optimiser message.** SciPy's own text, verbatim, for anyone who wants the
  optimiser's wording. It is absent when SciPy never returned (the evaluation
  ceiling, or the step limit of `TNC`, which the package enforces). It is listed
  in the report, but it is not a Prometheus label, because its wording
  depends on the optimiser and the SciPy version.
- **Success.** SciPy's own verdict, except that it is false whenever the package
  ended the run itself: by a callback stop, by the evaluation ceiling or by the
  step limit it enforces for `TNC`.
- **Budget hit.** True exactly when the stop reason is one of the two limits.
- **Minimum.** The lowest energy of any evaluation, with the number of that
  evaluation (`minimum_evaluation`, counted from 1; the first one on a tie).
  After an evaluation limit it can belong to a step that was never finished, so
  no step row has to reach it.
- **Final state.** After the run the pipeline computes the state of the circuit at
  the reported parameters, without sampling or noise: its energy and its number of
  electrons. When the number is not the one of the molecule, the log warns you,
  because the energy then belongs to the molecule with another charge (see
  [Failure Modes](../scientific/vqe-algorithm.md#failure-modes)). Works up to 20 qubits.
- **Outcome.** The energy of that state, judged by the exact and the Hartree-Fock
  energy. The first row that fits counts; 1.6 mHa is chemical accuracy:

    | Outcome | The final state is |
    |---|---|
    | invalid | more than 0.001 mHa below the exact energy, so it is not a state of this molecule |
    | `success` | at most 1.6 mHa above the exact energy |
    | `hf_trap` | within 1.6 mHa of Hartree-Fock |
    | `above_hf` | above Hartree-Fock |
    | `partial` | between the two |

    The log adds the share of the correlation energy the run recovered: 0 % at
    Hartree-Fock, 100 % at the exact energy. There is no outcome when the molecule
    is too large for an exact energy, or above 20 qubits. In Python an invalid run has
    no `outcome_class`, and `variational_violation` is true. The
    [benchmark](../scientific/benchmarking.md#molecules-and-reference-energies)
    sorted its runs into four classes of its own, with other limits.

The PDF report (`--report`) lists Evaluations, Steps, `nfev`, `nit`, Stop reason,
Optimizer message, the evaluation the minimum came from and Budget hit. The
Prometheus metrics gain step, evaluation and budget values; see
[Performance Metrics](../monitoring/performance-metrics.md). The Kafka record
does not carry the step rows, the stop reason, the optimiser message, the
minimum's evaluation number, the budget flag, the final state, the outcome or
`init_sigma`.

### `--convergence` and `--threshold`

Enable convergence-based stopping. When `--convergence` is set, the optimiser
runs until its own stopping test is met at `--threshold` (default `1e-6`). What
that test measures depends on the optimiser: for `L-BFGS-B` it is the relative
change in the energy and the largest gradient component. See
[What the Flags Do](optimizers.md#what-the-flags-do).

| Threshold | Precision | Typical use |
|-----------|-----------|-------------|
| `1.6e-3` | Chemical accuracy (~1 kcal/mol) | Quick prototyping |
| `1e-6` | 1 microHartree | Standard runs |
| `1e-8` | 10 nanoHartree | High-precision research |

!!! note "Interaction with --max-steps"
    `--convergence` and the step limit are mutually exclusive. With
    `--convergence` the default of `--max-steps` does not apply, and a
    `--max-steps` you pass is ignored with a warning. The run stops when the
    optimiser's test passes at the threshold, or at its
    [SciPy cap](optimizers.md#the-ten-optimisers) or
    [`--max-evaluations`](#-max-evaluations), whichever comes first.

### `--optimizer`

Optimisation algorithm. The pipeline offers 10 optimisers: four have a config
class of their own and six share a generic one. See [Optimizers](optimizers.md)
for the list and the options each one gets.

Seven of them use a gradient: `L-BFGS-B` (the default), `SLSQP`, `BFGS`, `CG`,
`TNC`, `Newton-CG` and `trust-constr`. They need exact expectation values, which
any run without `--shots` provides. With `--shots N` they are refused before any
computation starts: the pipeline prints the usage and one error line and exits
with code 2. `Newton-CG` is stricter: it needs the analytic path of [`--exact`](#-exact), so it
also needs a local run without `--noise` or `--gpu`, with at most 16 qubits.

### `--init-strategy`

| Strategy | Start of every angle | Default for |
|----------|----------------------|-------------|
| `random` | Uniform in [0, 2pi) | `EfficientSU2`, `RealAmplitudes` |
| `hf` | At the Hartree-Fock state, plus a small random push | `ExcitationPreserving` |

`hf` puts the circuit exactly in the Hartree-Fock state and then moves every angle
a little; [`--init-sigma`](#-init-sigma) says how much. The result records both as
`init_strategy` and `init_sigma`.

In the October 2026 benchmark the `hf` start rarely reached the exact energy at
STO-3G and cost more wall time than it saved; see
[Benchmarking](../scientific/benchmarking.md#hartree-fock-start-at-sto-3g). At 20
qubits neither start reached it; see
[Benchmarking at 20 Qubits](../scientific/benchmarking-20-qubits.md#time-and-the-cost-of-the-pre-optimisation).

That benchmark used an earlier version, which searched for the start.

With `hf` at the default 2 repetitions `EfficientSU2` and `RealAmplitudes` can stop at the Hartree-Fock energy; for H\(_2\) at STO-3G all 10 seeds tried did, with L-BFGS-B and the default `--init-sigma`. Use `--ansatz-reps 3`; see [Hartree-Fock initialization](../scientific/vqe-algorithm.md#hartree-fock-initialization).

### `--init-sigma`

Width of the random push that `--init-strategy hf` adds to every angle: the
standard deviation of a normal distribution, in radians. Default: 0.1. Larger
values start further away from Hartree-Fock. With 0 the run starts exactly there,
and a gradient optimiser usually stays.

Which width is best depends on the molecule. With `ExcitationPreserving` and
L-BFGS-B, 59 of 76 BH runs reached the exact energy to 1.6 mHa with 0.1, and 1 of
76 with 0.5 (3 repetitions, up to 300 steps, two bond lengths). For H\(_2\) with
the same circuit at the default 2 repetitions, 0.5 reached it for 10 of 10 seeds
and 0.1 for 9 of 10.

A negative value, or `--init-sigma` with a `random` start, exits with code 2.

### `--seed`

Random seed for reproducible parameter initialization; on the analytic path the same seed
gives the same run bit for bit, in any process on one machine with the same library versions
and the same number of cores: a container limited to fewer cores differs in the last digits.
Must be a non-negative integer; a negative value exits with code 2. Default: `None` (random).
Without this flag a `random` start is different every time, while `--init-strategy hf`
uses seed 0, so its push is the same every time.

## Backend Flags

### `--shots`

Number of measurement samples per circuit execution. Must be a positive
integer. Default: none, which means the run is exact (see
[`--exact`](#-exact)). Pass `--shots N` to sample instead. With `--ibm` the
default is `1024`, because hardware cannot be exact.

Sampled shots work only with a gradient-free optimizer such as `COBYLA`. With a
gradient optimizer, including the default `L-BFGS-B`, the pipeline prints the
usage and one error line and exits with code 2. Drop `--shots` to run exact, or
add [`--exact`](#-exact), which overrides `--shots`.

### `--exact`

A run without `--shots` is exact: expectation values are computed from the
statevector, with no sampling and no shot noise. On the analytic path (below) a
[seed](#-seed) also fixes the run; on the Aer path identical reruns ended up
to about 3.5e-4 Ha apart in the benchmark (see
[Reproducibility](../scientific/benchmarking.md#reproducibility)). `--exact` only
matters to override `--shots`. Finite differences over a
sampled energy only measure noise, so a gradient optimizer needs an exact run, and
the default `L-BFGS-B` works out of the box. Combining sampled shots with a
gradient optimizer exits with code 2 (usage plus one error line).

An exact run uses the analytic path when it is local, noiseless, without `--gpu`,
has at most 16 qubits and uses a gradient optimizer. The statevector is simulated
directly and the energy and its exact gradient come out of one pass, which
replaces the many extra evaluations that finite differences need. Energies agree
with the Aer exact path to about 1e-13 Ha; see
[Time to convergence](../scientific/benchmarking.md#time-to-convergence)
for timings. Every other exact run, including any with a gradient-free optimizer,
takes the Aer exact path, which estimates gradients by finite differences. An
exact noisy run (a `--noise` run without `--shots`) also needs
`--simulation-method density_matrix`.

### `--no-analytic`

Keeps the Aer exact path even when the analytic path described under
[`--exact`](#-exact) would apply. The run is still exact and gives the same
energies, to about 1e-13 Ha, but gradients come from finite differences, so it
takes many more evaluations.

Use it to benchmark the Aer exact CPU lane that the analytic path replaces.
It has no effect on runs that were not eligible for the analytic path.

Newton-CG needs the analytic path, so it refuses to run with `--no-analytic` and exits with code 2.

### `--optimization-level`

Qiskit transpilation optimization level. Higher levels produce shorter circuits
at the cost of transpile time. Default: `3`.

| Level | Description |
|-------|-------------|
| `0` | No optimization |
| `1` | Light optimization |
| `2` | Medium optimization |
| `3` | Heavy optimization (recommended) |

The [analytic path](#-exact) builds no backend and does not transpile, so
neither this flag nor [`--simulation-method`](#-simulation-method) applies
there. A run that takes the analytic path with a value other than the default
logs one warning saying so; `--no-analytic` runs the Aer path, which uses both.

### `--gpu`

Enable GPU acceleration. Works with `statevector`, `density_matrix`,
and `tensor_network` simulation methods. GPU options (device, cuStateVec,
memory limits) are configured in
[`defaults.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/defaults.py).

### `--simulation-method`

Aer backend simulation method. Default: `statevector`. See
[Simulation Methods](simulation-methods.md) for the full comparison.

| Method | GPU | Memory | Accuracy |
|--------|-----|--------|----------|
| `automatic` | Partial | Varies | Varies |
| `statevector` | Yes | High | Exact |
| `density_matrix` | Yes | Very high | Exact |
| `matrix_product_state` | No | Low | Approximate |
| `tensor_network` | Yes (required; needs a cuQuantum build) | Medium | Exact |

### `--noise`

Name of a noise model backend (e.g., `ibmq_manila`). A noisy run needs either
`--shots N` or `--simulation-method density_matrix`; an exact noisy run (no
`--shots`) on any other method exits with code 2. Noise also rules out the
analytic path.

## Output Flags

### `--output-dir`

Directory for output files, graphs, and reports. Default: `./gen`. Accepted but
currently has no effect; output goes to `gen/`.

### `--log-level`

Logging verbosity. Choices: `DEBUG`, `INFO`, `WARNING`, `ERROR`. Default: `INFO`.
The level applies to every log line of the pipeline from the moment the flag is
parsed, including the deprecation warning for `--max-iterations`, which `ERROR` hides.

### `--report`

Generate a PDF report with molecular structure visualizations, Hamiltonian
coefficients, energy convergence plots, and final results. Output goes to
`gen/`. See an
[example report](https://qp-docs.codextechnologies.org/mkdocs/quantum_report.pdf).
Ansatz circuit diagrams are saved separately in `gen/graphs/` because they are
often too large for the PDF
([example](https://qp-docs.codextechnologies.org/mkdocs/ansatz_H_H.png),
[decomposed](https://qp-docs.codextechnologies.org/mkdocs/ansatz_decomposed_H_H.png)).

### `--dump`

Save the current configuration to a JSON file in `run_configs/`. The filename
follows the pattern `{file stem}-{basis}-{optimizer}-{local|api}-{YYYYMMDD}.json`
(for example `molecules-cc-pvdz-L-BFGS-B-local-20250615.json`). Cannot be used
with `--load`. The run then continues as normal; `--dump` does not skip the simulation.

The file holds the limits the run uses: `max_steps` (the default when no step flag
was given, and the value of `--max-iterations` when that was), `max_evaluations`,
and no `max_iterations` key. Under `--convergence` it holds `max_steps` as null,
because the step limit is ignored there. Loading the file reproduces the run.

### `--load`

Read and validate a previously saved configuration file, then apply it. The
loaded values win over every CLI flag, so a flag such as `--exact` cannot
override what the file says. A config dumped from a run with sampled shots (for
example an older one, with `"shots": 1024`) stores them, so loading it with a
gradient optimizer exits with code 2 (usage plus one error line). Dump a config
from a run without `--shots`, or set `"shots": null` in the file by hand. `--file` is still required. Cannot be used with `--dump`.

A file that is not valid JSON, or is JSON but not a configuration written by `--dump`
(a molecule file, for example), exits with code 2 and a message naming the file.

A `max_iterations` key in the file is ignored and a warning is logged, because
the flag it came from is now a deprecated alias. Set `max_steps` in the file to
choose the step limit. Files saved by earlier versions keep working otherwise.

```bash
quantum-pipeline --file data/molecules.json --exact --load run_configs/molecules-cc-pvdz-L-BFGS-B-local-20250615.json
```

## Monitoring Flags

### `--enable-performance-monitoring`

Enable CPU, GPU, memory, and VQE-specific metrics collection.

### `--performance-interval`

Collection interval in seconds. Default: `30`.

### `--performance-pushgateway`

Prometheus PushGateway URL for metrics export.

### `--performance-export-format`

Export format: `json`, `prometheus`, or `both` (default).

With `--enable-performance-monitoring` these flags always supply a value:
`--performance-interval` (30) and `--performance-export-format` (`both`) use their
own defaults, so the `MONITORING_INTERVAL` and `MONITORING_EXPORT_FORMAT`
environment variables are ignored on this path. Only `PUSHGATEWAY_URL` still
applies, and only when `--performance-pushgateway` is not given. The environment
variables and the defaults in the table below apply when monitoring is switched on
with `MONITORING_ENABLED` instead.

Monitoring defaults are also defined in
[`settings.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/settings.py):

| Setting | Default |
|---------|---------|
| `MONITORING_ENABLED` | `False` |
| `PUSHGATEWAY_URL` | `http://localhost:9091` |
| `MONITORING_INTERVAL` | `10` seconds |
| `MONITORING_EXPORT_FORMAT` | `['prometheus']` |

## Kafka Flags

All Kafka flags require `--kafka` to be set. Without it, Kafka parameters are
rejected by the argument parser.

### `--kafka`

Enable streaming VQE results to Kafka. Results are serialized in Avro format
with automatic Schema Registry integration.

### `--servers`

Bootstrap servers. Default: `localhost:9092`. Comma-separated for multiple
brokers.

### `--topic`

Topic name. Default: `experiment.vqe`. Results publish to this literal topic
value. Experiment metadata (molecule, iterations, basis set, backend) travels in
the Avro payload and the producer log lines, not in the topic name.

### `--acks`

Acknowledgment level. Default: `all`.

| Level | Durability | Speed |
|-------|------------|-------|
| `0` | None | Fastest |
| `1` | Leader only | Fast |
| `all` | All replicas | Safest |

### `--retries`, `--retry-delay`, `--internal-retries`, `--timeout`

Retry and timeout settings. `--retries` and `--timeout` take a positive integer,
`--retry-delay` and `--internal-retries` a non-negative one; anything else exits with
code 2. `--internal-retries` controls Kafka's own retry
mechanism, which introduces risk of duplicate messages if set above `0`.

## Security Flags

Security flags require `--kafka` to be enabled.

### SSL/TLS

Enable with `--ssl`. Provide certificates in one of two ways:

- `--ssl-dir` pointing to a directory with `ca.crt`, `client.crt`, `client.key`
- Individual paths via `--ssl-cafile`, `--ssl-certfile`, `--ssl-keyfile`

These two approaches are mutually exclusive. `--ssl-crlfile` and
`--ssl-ciphers` are optional. `--ssl-password` provides the private key
password if encrypted.

`--disable-ssl-check-hostname` disables hostname verification. Testing only.

### SASL

Enable with `--sasl-ssl`. Requires `--sasl-mechanism`.

| Mechanism | Required flags |
|-----------|----------------|
| `PLAIN` | `--sasl-plain-username`, `--sasl-plain-password` |
| `SCRAM-SHA-256` | `--sasl-plain-username`, `--sasl-plain-password` |
| `SCRAM-SHA-512` | `--sasl-plain-username`, `--sasl-plain-password` |
| `GSSAPI` | `--sasl-kerberos-service-name`, optionally `--sasl-kerberos-domain-name` |

PLAIN/SCRAM credentials cannot be mixed with GSSAPI options.

## Validation Rules

The
[argument parser](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/quantum_pipeline/configs/parsing/argparser.py)
enforces these rules:

| Rule | Condition |
|------|-----------|
| `--dump` and `--load` are mutually exclusive | Cannot use together |
| `--min-qubits` requires `--ibm` | Local simulator ignores it |
| `--convergence` needs a `--threshold` | `--threshold` defaults to `1e-6`, so this always holds |
| `tensor_network` requires `--gpu` | CPU-only methods: statevector, automatic, etc. |
| Kafka params require `--kafka` | Changing servers/topic/acks without `--kafka` is an error |
| `--ssl` requires `--kafka` | SSL is for Kafka connections |
| `--sasl-mechanism` requires `--kafka` | SASL is for Kafka connections |
| `--ssl-dir` and individual SSL files are mutually exclusive | Choose one approach |
| Gradient optimizer with `--shots` | Refused; use a gradient-free optimizer or drop `--shots` |
| `Newton-CG` | Needs the analytic path: local, no `--noise`, no `--gpu`, at most 16 qubits |
| `--noise` | Needs `--shots N` or `--simulation-method density_matrix` |
| `--shots` | Must be a positive integer |

A violated rule prints the usage and one error line and exits with code 2.

## Environment Variables

```bash
# Performance monitoring
export MONITORING_ENABLED=true
export PUSHGATEWAY_URL=http://localhost:9091
export MONITORING_INTERVAL=10
export MONITORING_EXPORT_FORMAT=json,prometheus

# IBM Quantum
export IBM_RUNTIME_CHANNEL=ibm_quantum
export IBM_RUNTIME_TOKEN=your_token_here
export IBM_RUNTIME_INSTANCE=crn:v1:bluemix:public:quantum-computing:...
```

In Docker Compose deployments, `KAFKA_SERVERS` and `CONTAINER_TYPE`
are set by the compose file. See
[Docker Compose](../deployment/docker-compose.md).
