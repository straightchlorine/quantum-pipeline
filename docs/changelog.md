---
title: "Changelog and Release Notes by Version"
description: "Release notes for Quantum Pipeline from version 1.4.0 onward: breaking changes, Docker image changes, new features, fixes and maintenance, grouped by release."
---

# Changelog

Release notes for Quantum Pipeline, starting from version 1.4.0.

For earlier versions, see the [GitHub releases](https://github.com/straightchlorine/quantum-pipeline/releases).

---
## [3.5.1](https://github.com/straightchlorine/quantum-pipeline/releases/tag/3.5.1)

The package works as in 3.5.0. New in the repository:

- `scripts/run_grid.py` runs a whole grid of configurations and goes on where it stopped.
- `data/grid.json` is the grid of the author's master's thesis: 1,905 runs.
- `data/molecules.grid.json` also has H4 and H6, two chains of hydrogen atoms.

The docs on [`--seed`](usage/configuration.md#-seed) now say that the same run also needs the same
number of cores.

---
## [3.5.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/3.5.0)

`--init-strategy hf` now starts exactly at the Hartree-Fock state, at once, and you choose how far a
random push moves it away from there.

### New

- `--init-sigma` sets the width of the random push that `hf` adds to every angle, in radians. The
  default is 0.1. Results record it as `init_sigma`; it is not in the Kafka record. See
  [`--init-sigma`](usage/configuration.md#-init-sigma).

### Changed

These runs start somewhere else than in 3.4.0:

- `ExcitationPreserving` without `--init-strategy` starts with `hf` and a push of 0.1. Before, the push
  was 0.5 and the run was recorded as `random`. The old start is `--init-strategy hf --init-sigma 0.5`.
- `ExcitationPreserving` with `--init-strategy random` starts at random angles, like the other circuits.
- `ExcitationPreserving` with `--init-strategy hf` had a push of 0.01. Add `--init-sigma 0.01` for it.
- `hf` with `EfficientSU2` and `RealAmplitudes` no longer searches for its angles, which took hours at
  20 qubits. For H2 at STO-3G and the default 2 repetitions all 10 seeds tried now stop at the
  Hartree-Fock energy (before: 7 of 10); use `--ansatz-reps 3`.

A configuration saved with 3.4.0 holds `"init_strategy": "random"` when you had not chosen a start. With
`ExcitationPreserving` such a file now starts at random angles, and options on the command line do not
change that. For the old start, write `"init_strategy": "hf"` and `"init_sigma": 0.5` into the file.

In Python:

- `hf` without Hartree-Fock data is an error, and so is any other name than `random` or `hf`. Before,
  both started at random.
- `VQESolver.effective_init_strategy` is gone; `init_strategy` now always holds the start that was used.

`scripts/generate_ml_batch.py`: begin with a new state file, or old and new starts end up in one batch.

---
## [3.4.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/3.4.0)

A run now says what its result is worth: a success, stuck at Hartree-Fock, or not a state of your
molecule at all. That works up to 20 qubits. Commands stay as they were, and so do the energies a run
reaches, except with `Newton-CG`. The exact energy is lower for some molecules. Both are fixes,
see below.

### New

- After a run the pipeline works out the state the circuit ended in, without sampling or noise, and
  counts its electrons. If the number is wrong, the log warns you: the energy then belongs to your
  molecule with another charge. With `EfficientSU2` a run can give H3+ an extra electron or take one
  from OH-. Works up to 20 qubits.
- The log names the outcome of the run: `success`, `hf_trap`, `above_hf`, `partial` or invalid. See
  [What a Run Records](usage/configuration.md#what-a-run-records).
- With `--shots` or `--noise` the log also shows the energy of the final state without noise. The
  lowest sampled energy is often too low, so the outcome goes by the state.
- Results in Python have `state_energy`, `n_particles_expect`, `sector_drift`, `outcome_class`,
  `variational_violation` and `fcr`.
- `scripts/screen_molecules.py` lists the reference energies of every molecule and geometry scale in
  a file.

### Fixed

- The exact energy could belong to an excited state and be too high. For C2 at its normal bond length
  it was 50 mHa off (STO-3G); strongly stretched molecules had it too. A good result then looked
  better than exact. Up to 16 qubits it now comes from a full diagonalisation, which cannot miss the
  lowest state. That adds up to about 6 seconds to a run.
- `Newton-CG` could stop far from the minimum or waste hundreds of evaluations, depending on the
  start point and the processor. For H2 one start ended 125 mHa too high after 969 evaluations; it
  now reaches the exact energy in 107.

---
## [3.3.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/3.3.0)

Every run now says how far it is from the exact energy, and the pipeline no longer depends on
Qiskit Nature. Commands work as before; read the breaking changes if your own code imports the
package.

### Breaking changes

- **Python API.** `MoleculeInfo` comes from `quantum_pipeline.structures.molecule` and its `units`
  is a plain string. `VQERunner.provide_hamiltonian` returns integrals instead of a `FermionicOp`.
  `VQESolver` has no `mapper` argument.

### New

- The log shows the exact energy of the molecule in your basis set, and the difference to it after
  the run. Results in Python also carry `hf_energy`, `mp2_energy` and `exact_energy`, all as total
  energies. There is no exact energy when the molecule is too large; 20 qubits always work.

### Changed

- Qiskit Nature is gone, because it is about to be archived
  ([#139](https://github.com/straightchlorine/quantum-pipeline/issues/139)). PySCF gives the
  integrals and the pipeline maps them to qubits itself. The energies stay the same. The last digits
  can differ, so a run with the same seed may take a step more or less than in 3.2.0.
- Building the qubit Hamiltonian takes much less time: 0.02 s instead of 2.5 s for NH3 with
  `--freeze-core`.

### Fixed

- `--freeze-core` counts the electrons right for molecules with two or more unpaired electrons.
  Triplet O2 ran with 8 spin-up and 4 spin-down electrons instead of 7 and 5.
- `--report` works for molecules without `masses` in the file. The field is optional, but the report
  stopped with an error.
- `--report` closes the drawings of the ansatz. Before, every molecule of a batch left two of them in
  memory.

---
## [3.2.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/3.2.0)

Run the same molecule with longer or shorter bonds. The flag is off by default, and runs
without it stay as they were.

### New

- `--geometry-scale` multiplies every distance between the atoms by one factor; see
  [`--geometry-scale`](usage/configuration.md#-geometry-scale).
- `data/molecules.grid.json` holds 11 molecules at their equilibrium geometry, with the qubit count
  each one needs under `--freeze-core`.
- The Kafka record, the `vqe_results` table and both ML tables have a new `geometry_scale`. It is
  empty in older rows, which all ran at 1.0.
- The VQE metrics in Prometheus have a new `geometry_scale` label, and the dashboard shows it in the
  line names. The HF-Deviation alert only looks at runs at 1.0, because a stretched molecule scores
  lower even when the result is right.

### Fixed

- A molecule whose Hartree-Fock step does not converge now fails with an error. Before, the run went
  on from a wrong start without saying so.
- The Python consumer can read Kafka messages from older versions again. It failed on them as soon as
  a release had added a field.
- The Python consumer gives the ansatz its parameters in the right order. With more than ten of them,
  `optimal_parameters` went to the wrong gates and gave another energy. The messages were right, so
  old ones can be read again. See [Loading the ansatz](architecture/serialization.md#loading-the-ansatz)
  if you load the circuit yourself.
- The same experiment run from another molecule file no longer adds a second row to `vqe_results`,
  which stopped the ML job.
- `--ssl-cafile`, `--ssl-certfile` and `--ssl-keyfile` are read from the path you give, not from inside
  `--ssl-dir`.
- A configuration file without `ssl_check_hostname` keeps the host name check on.
- A configuration loaded with `--load` switches performance monitoring on if it was on in the saved
  run.
- The debug log of `--load` no longer shows the Kafka password.
- The PDF report starts a new page for a table that does not fit, wraps long values, and shows the
  right picture when two molecules have the same atoms. Pictures are centred on the page; the
  convergence plot ran over the left edge.
- `EnergyEstimator` counts `steps_since_improvement` as the Spark table does, and
  `completion_fracs=[]` no longer means the default fractions.

---
## [3.1.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/3.1.0)

Simulate a molecule without its core electrons, on fewer qubits. The flag is off by default, and
energies without it stay as they were.

### New

- `--freeze-core` leaves the core electrons out of the simulation and adds their energy to the
  total. LiH then needs 10 qubits instead of 12; see
  [`--freeze-core`](usage/configuration.md#-freeze-core).
- The PDF report shows the total energy next to the electronic one, which used to be the only one
  there. Prometheus has new metrics for the electronic energy, the nuclear repulsion and the frozen
  core.
- The Kafka record has a new `core_energy` field. The `vqe_results` table has new `core_energy` and
  `total_energy` columns, which stay empty for older rows.

### Fixed

- The processing DAG failed with "Cannot change column type" when exact runs came first and a
  `--shots` run later. New tables are fine. With older ones the DAG can now stop with "New rows do
  not fit"; then
  [rebuild the tables](reference/troubleshooting.md#rebuild-the-iceberg-tables).
- With the Kafka Connect sink, parameters and coordinates were stored in single precision. Rebuild
  the tables right after the upgrade, or the DAG stores the old runs a second time. The default
  sink, Redpanda Connect, was not affected.

---
## [3.0.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/3.0.0)

Optimiser steps and energy evaluations now have separate limits, and every result says
why the run stopped. Read the breaking changes before you upgrade.

### Breaking changes

- **`--max-iterations` now counts optimiser steps, not energy evaluations.** A step can cost
  many evaluations, so the same number can mean a much longer run. Use `--max-steps` instead.
  The old flag still works, with a warning, and will be removed in the next major release.
  COBYLA is the exception: its step limit still counts evaluations.
- **The default limit is 300 steps**, from Python too. It was 100 evaluations. The ceiling on evaluations,
  [`--max-evaluations`](usage/configuration.md#-max-evaluations), stays at 30000.
- **Saved configurations.** `max_iterations` in a `--load` file is ignored with a warning. Set
  `max_steps` in the file instead.
- **`nfev` and `nit`** are now the evaluations and steps the run made, for every optimiser. They
  were SciPy's own counts, so do not compare them with earlier runs. This includes the values in
  Kafka records.
- **Python API.** `VQERunner` arguments after `basis_set` and `VQESolver` arguments after
  `backend_config` are keyword-only. `VQESolver` takes `max_steps` instead of `max_iterations`;
  `VQERunner` still accepts the old name, with a warning.
- **ML stack.** Airflow moves from 3.1.8 to 3.4.1 and MLflow from 3.10.1 to 3.19.0. Both migrate
  their database on the first start and cannot go back, so back up the PostgreSQL volume, then
  start with `just up --build`. The `*_VERSION` settings in `.env` are gone; every image is now
  pinned in the compose files.

### New

- Each result records its steps, why it stopped and whether it hit a limit; see
  [What a Run Records](usage/configuration.md#what-a-run-records). The PDF report lists them.
  The Kafka record does not carry these new fields.
- Prometheus has new metrics for steps, evaluations and limits, and every VQE metric has a
  `stop_reason` label. Queries that join on all labels need updating; see
  [Performance Metrics](monitoring/performance-metrics.md).
- The log gives each energy on its own line. `--log-level DEBUG` shows why the run stopped.

### Changed

- Under a step limit SLSQP, Nelder-Mead, Powell and TNC no longer stop early on SciPy's default
  tolerances. They can run longer and end at the limit where they used to report convergence;
  see [What the Flags Do](usage/optimizers.md#what-the-flags-do).
- TNC under `--convergence` can use up to 30000 evaluations. Its cap was 500.
- On the analytic path the same `--seed` gives the same run bit for bit, on one machine with the
  same library versions.

### Fixed

- `--log-level` now applies to every log line. Some lines ignored it.
- `--retries` and `--retry-delay` are read as numbers. Before, passing `--retries` made every
  Kafka send fail, and `--retry-delay` broke the first retry.
- `--shots` runs with the default ansatz stopped with "Unexpected operand ry" when
  `qiskit-ibm-runtime` 0.52 or newer was installed. The package now asks for an older one.
- A bad `--molecule-index`, `--seed`, `--file` or `--load` now gives one error line and exit
  code 2, not a traceback.

### Security

- The locked dependencies and the CPU and GPU images are updated and carry no known vulnerability
  that has a fix. Three of them were in `orjson`, now replaced by its maintained fork `meteorjson`.
- The ML stack's images are updated and pinned by digest. Airflow 3.1.8 had 44 known
  vulnerabilities, 3.4.1 has none; what is left in that image comes mostly with Spark 4.0.2.
- The published images are built with current system packages every time, not with cached ones.

---
## [2.5.2](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.5.2)

Bug-fix release for IBM backend selection, noise models and reading VQE results back
from the stream. Reported by [@ArthurShy](https://github.com/ArthurShy) in issues
[#123](https://github.com/straightchlorine/quantum-pipeline/issues/123) to
[#126](https://github.com/straightchlorine/quantum-pipeline/issues/126).

### Fixes

`--min-qubits` with `--ibm` now limits the choice to backends with at least that many
qubits. Before, the value was ignored and any operational backend could be picked.

`--noise` now fetches the named backend from IBM Quantum and builds its noise model.
Before, every run with `--noise` stopped with "Failed to get the noise model".

VQE results read back from the stream keep their parameters as NumPy arrays, and a
molecule record with no coordinates no longer raises an error.

---
## [2.5.1](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.5.1)

Security patch release. Includes pinned dependencies and the Docker images.

### Breaking changes

The GPU image no longer takes a `CUDA_VERSION` build argument. Its CUDA 12.6.3 base
image is pinned by tag and digest in the GPU Dockerfile. To build against another CUDA
12 toolkit, change the tag and the digest on the base image line there and rebuild.
A `--build-arg CUDA_VERSION` passed to the build is now ignored.

### Docker images

The Spark 4.0.2 and CUDA 12.6.3 base images are now pinned by digest, like the CPU
and GPU runtime bases, so a rebuild uses the same base until the pin is updated.
The Airflow image is unchanged.

The CPU and GPU images install their locked dependencies and the Aer build tools with
hash checking; a package that differs from the recorded one fails the build. The
build backend pip fetches to build the project and conan's build tools are not
hash-checked yet.

### Maintenance

The hashed Docker requirements files, `docker/requirements.txt` and
`docker/aer-build-requirements.txt`, are now generated with PDM;
`just exports` regenerates them.

---
## [2.5.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.5.0)

### Breaking changes

`--convergence` runs now stop after 30000 energy evaluations, the default of the
new `--max-evaluations` flag. To let a convergence run go further, pass a larger
`--max-evaluations`.

The `R2_SYNC_SCHEDULE` Airflow Variable no longer exists. `r2_sync` now runs
after every successful `quantum_ml_feature_processing` run, which follows the
daily processing run.

If you do not sync to Cloudflare R2, keep `r2_sync` paused in the Airflow UI;
otherwise it fails every day at the rclone health check.

The Spark configuration is now generated from
[`compose/spark-defaults.conf.template`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/compose/spark-defaults.conf.template)
by `just setup`, and the tracked `compose/spark-defaults.conf` is gone. After
upgrading, run `just setup` once before `just up`. Without the generated file,
Docker mounts an empty directory in its place and Spark does not start.

### Evaluation ceiling

New flag `--max-evaluations` sets a hard ceiling on energy evaluations, default
30000; a run that reaches it returns the best energy seen so far. See
[`--max-evaluations`](usage/configuration.md#-max-evaluations).

### Kafka record size

A converged run streams one record of tens of MB, which the Kafka default of
1 MiB rejected. The producer now sends records up to 128 MiB and the compose
broker accepts them; see
[Kafka record size](deployment/docker-compose.md#kafka-record-size).

### Storage

`S3_ENDPOINT` in `.env` can now name an external S3 service. `just setup` checks
that it answers and creates the four buckets there; if it does not answer, setup
points `.env` back at the compose Garage and configures that instead. Redpanda
Connect and MLflow follow `S3_ENDPOINT` and `S3_REGION` and no longer depend on
the compose Garage.

A new one-shot `kafka-init` service creates the `_schemas` topic (with the
`compact` cleanup policy Schema Registry requires) and the results topic before
anything connects. The broker now keeps its data on the `kafka-data` volume.
Before, topics were lost whenever the broker container was recreated, so records
not yet consumed are lost when the broker is recreated during this upgrade.

### Benchmarking

New flag `--no-analytic` keeps the Aer exact path when the analytic statevector
path would otherwise apply. Results stay exact and the energies agree to about
1e-13 Ha, but gradients come from finite differences. It is meant for
benchmarking the lane that the analytic path replaces.

### Data

A run with `--molecule-index` now streams the molecule's position in the file as
its `molecule_id`. Before, the id was always 0 for a single selected molecule,
so runs of different molecules shared an id.

The `vqe_results` and `performance_metrics` Iceberg tables have a new
`container_type` column, read from the performance snapshot. It tells GPU lanes
apart, because both cards report the same Aer backend name. It is empty (NULL)
for runs without performance monitoring, and `unknown` when monitoring ran
without `CONTAINER_TYPE` set.

### Airflow

`quantum_ml_feature_processing` and `r2_sync` are now scheduled on assets that
the upstream DAG updates on success, instead of waiting on an
`ExternalTaskSensor`. The sensor matched on logical date, and a daily timedelta
schedule stamps each run with the exact time the scheduler created it, so two
independently scheduled DAGs never shared one. `quantum_feature_processing` now
runs on an `@daily` schedule and, like `quantum_ml_feature_processing`, allows
one run at a time because concurrent runs raced on the shared Spark jar cache.

The success email from `quantum_feature_processing` was removed together with
its callback.

### Dependencies

The lock moved up to qiskit 2.5.2, qiskit-nature 0.8.0, scipy 1.18.1, numpy 2.5.4 and
pyscf 2.14.0, the versions the images and CI were already resolving. Both Docker images
now install from `docker/requirements.txt`, a hashed export of the lock, instead of
resolving ranges at build time, so the lock, the images and CI agree.

### Python versions

The package is now tested on Python 3.10 to 3.14. The lock and the Docker images pin
the resolution for Python 3.12 and newer, which is also what the thesis numbers are
measured on. Python 3.10 and 3.11 are supported through the dependency ranges and
checked in CI. The ml extra needs Python 3.11 or newer because of scikit-learn.

### Fixes

Feature tables no longer gain a duplicate row on every processing run for rows
with an empty key column. The check for new records now compares keys null-safe,
so an empty key matches an existing empty key.

Appends to the feature tables accept the new rows in a different column order
than the table's.

Timestamps are now in UTC: the date in the `--dump` file name, the timestamp of
the performance snapshot, and the `processing_date` of the ML feature tables.

The first `just setup` on a fresh install no longer aborts when the Garage key
does not exist yet.

---

## [2.4.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.4.0)

### Breaking changes

Before 2.4.0, a run without `--shots` sampled 1024 shots unless you passed
`--exact`. From 2.4.0, a run without `--shots` is exact: expectation values are
computed from the statevector, with no shot sampling. To sample, pass `--shots N`.

The default optimizer, L-BFGS-B, needs gradients. With sampled energies the
gradient would come from comparing energies at nearby points, and the sampling
error is larger than those differences.
The gradient would be noise, so the optimizer now refuses sampled shots.
To replicate pre 2.4.0 behavoiur, add `--shots 1024` and switch to a
gradient-free optimizer such as `--optimizer COBYLA`.

Two cases differ. `--ibm` without `--shots` still samples 1024 shots, so it
needs a gradient-free optimizer for the same reason. `--noise` now needs either
`--shots N` or `--simulation-method density_matrix`.

These gradient optimizers refuse sampled shots with an error and exit
code 2: L-BFGS-B, BFGS, CG, TNC, SLSQP, Newton-CG and trust-constr. COBYLA and
the other gradient-free optimizers accept sampled shots, but they now sample
only when you pass `--shots`.

Without it they run exact like everything else. Separately, a file passed
with `--load` overrides the CLI flags, including whether the run is exact or
sampled, so if the loaded file says to sample (or to be exact), that wins
over what was typed.

`qiskit-algorithms>=0.4.0` is a new runtime dependency.

### Analytic-gradient fast path

There is a new fast path for exact runs with a gradient optimizer. The
"analytic" path computes energies and exact gradients (derivatives) directly
on the statevector, with no sampling. Before, these runs went through Aer (the
Qiskit simulator) and estimated gradients by finite differences.

Energies from the new path agree with Aer exact to about 1e-13 Ha
(chemical accuracy is about 1.6e-3 Ha, so the difference is negligible).

On the benchmark, one optimizer step (one energy and gradient update) is roughly
4x (H2) to 250x (NH3) faster than on Aer, from step times measured in
`scripts/benchmark_fast_path.py`.

The run log announces the path, and the backend saved in the run's output data
is `statevector_analytic`.

Problems above 16 qubits stay on the Aer exact path. The analytic gradient
builds a large matrix form of the Hamiltonian (the molecule's energy operator)
on every call, and a larger H2 setup with 20 qubits (cc-pVDZ basis set) ran out
of memory.

### Optimizers

Newton-CG and trust-constr are added, for ten supported optimizers in total.

Newton-CG only works on the analytic path (the exact-derivative fast path
described above). That means the run must be exact, local (not `--ibm`),
without noise, without GPU, and at most 16 qubits.

If those conditions are not met, Newton-CG says so and does not run.
trust-constr has no such restriction: when the analytic path is not available,
it falls back to finite differences.

### Hartree-Fock start and the stationary-point trap

With `--init-strategy hf` at the default 2 repetitions a gradient optimizer can stop at the Hartree-Fock energy; see [Hartree-Fock initialization](scientific/vqe-algorithm.md#hartree-fock-initialization).

### Benchmark script and tests

New script: `scripts/benchmark_fast_path.py` compares the analytic path against
Aer. It takes `--output` and `--molecules`, and it also runs outside a git
checkout. Its results are committed under `benchmarks/fast_path/`.

Because the default is now exact, the ML batch builder
(`scripts/generate_ml_batch.py`) and the smoke script
(`scripts/smoke_test_ml_pipeline.sh`) now pass `--exact` explicitly.

### Fixes

L-BFGS-B no longer passes the deprecated `disp` option.

Solver configuration errors now print the usage and the reason and exit with
code 2, instead of showing a traceback. This covers a gradient optimizer
combined with `--shots`, and Newton-CG used off the analytic path.

---

## [2.3.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.3.0)

### Breaking changes

`pyspark` is no longer a core dependency. It moved to the `dev` extra
(Spark job tests) and the `ml` extra (the data-processing notebook).

The Docker images no longer contain conda or pip, so images built `FROM` them
that install packages at build time need their own Python tooling.

### Docker images

The GPU image compiles Aer on the CUDA toolchain and ships it on plain Ubuntu
24.04 in a venv, without conda, cuDNN or the CUDA base.
883 MiB instead of 16 GiB, and cleared some security findings. It also runs on
GeForce cards, which the CUDA base's forward-compat `libcuda` broke.
A `CUDA_VERSION` build arg selects the toolkit. The CPU image moved to Debian
Trixie and drops git.
Both images run under any `--user`, ship without pip, and install their
dependencies in a layer of their own.
Published GPU image is now scanned weekly.
The GPU image is built for compute capabilities `6.1 7.0 8.0 9.0+PTX`, so the
published image runs on every NVIDIA GPU from Pascal on.

The example compose files in `examples/` run against the current images, with
`apache/kafka` and the schema registry `--kafka` needs, in plaintext, TLS and
SASL over TLS variants. `docker/scripts/ssl-gen.sh` now writes the credential
files `apache/kafka` expects.

---

## [2.2.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.2.0)

### Breaking changes

Existing Iceberg tables must be rebuilt from fresh data. The Spark jobs now
generate different experiment and child ids (see Data processing), so old and
new rows cannot be mixed.

The monitoring metric `qp_vqe_accuracy_score` is renamed to
`qp_vqe_hf_deviation_score`. Custom Grafana dashboards and alert rules that
reference the old name must be updated; the bundled ones already are.

`to_avro_bytes` now raises `KeyError` when the schema has no registry id,
instead of writing bytes without the Confluent header and logging a warning.
`VQERunner` takes `kafka_config` and `backend_config` objects in place of the
loose `kafka_*` and `backend_*` keyword arguments.

### Configuration and CLI

`--convergence` always overrides `--max-iterations`, with a warning when both
are given. Values from a `--load` file override the CLI values.
`KAFKA_SERVERS` is applied only with `--kafka`, `SCHEMA_REGISTRY_URL` is read
from the environment, and the security config reads the `ssl_*` keys.

A negative `--molecule-index` is rejected instead of silently selecting a
molecule from the end of the file.

`--optimizer` now lists only the eight optimizers that can run (L-BFGS-B,
COBYLA, SLSQP, Nelder-Mead, Powell, BFGS, CG, TNC); the others failed after the
molecule was loaded. `--simulation-method` no longer offers `stabilizer`,
`extended_stabilizer`, `unitary` and `superop`, which cannot run a
parameterized circuit. `--max-iterations` must be positive. `--ssl` uses the
individual `--ssl-*` files when the `--ssl-dir` directory does not exist
instead of failing with a traceback. `--dump` names the file `local` or `api`
the right way round.

### Simulation

The stored `init_strategy` is the one that actually ran; `hf` falls back to
random when Hartree-Fock data is missing. The `hf` initialization now also
works for `RealAmplitudes`, and `ExcitationPreserving` has an `hf` arm (small
jitter, 0.01) next to its `random` arm (0.5).

`--exact` now honours the configured backend: noise model, simulation method
and GPU. `--exact --noise` requires `--simulation-method density_matrix`.

One failing molecule no longer aborts the batch. The remaining molecules run,
and the run fails at the end with every failure reported. Reports are
generated once after the loop rather than once per molecule. Metrics derived
from the Hartree-Fock reference are now empty instead of 0 when no reference
exists.

### Data processing

The Spark jobs build `experiment_id` as a sha256 over an explicit field list,
so Avro and JSON inputs produce the same id. Child ids are positional
(`_iter_N`, `_init_N`, `_opt_N`, `_term_N`) rather than hash buckets, and
duplicates within a batch are removed. Appends merge schemas and skip rows
whose keys already exist.

The `exact_estimator` flag and `performance_start` timestamp are now carried
through to the tables, and `mean_param_change` is fixed. The ML feature job
checks each target table separately, so a crash between writes is repaired on
the next run.

### Monitoring

`--performance-export-format json` no longer pushes VQE metrics to the
PushGateway.

`qp_vqe_hf_deviation_score` is a 0-100 log-scaled deviation from the
Hartree-Fock reference. It is absent when the run has no reference. The
dashboard and the alert rule use the new name.

### ML package (experimental)

`quantum_pipeline/ml/` was rewritten for ongoing thesis work. It is
experimental, not part of the core simulation flow, and its API may change
without notice.

The package is split into `convergence` and `energy` subpackages with shared
schema, model registry (XGBoost, RandomForest, LogisticRegression, Ridge),
fitting and trajectory modules. The old `convergence_predictor`,
`energy_estimator` and circuit feature modules are removed, and the package
no longer re-exports the predictor, estimator or tracker.

### Maintenance

Type annotations were tightened, mypy passes and CI now runs it. The schema
registry client was rewritten. Docs, code comments and the README were
cleaned up.

---

## [2.1.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.1.0)

This version includes fixes for [issue #52](https://github.com/straightchlorine/quantum-pipeline/issues/52)
reported by [@avnerbensoussan](https://github.com/avnerbensoussan).

### ExcitationPreserving ansatz

The `ExcitationPreserving` ansatz now works instead of getting stuck near
the Hartree-Fock energy. It prepends the Hartree-Fock state as the
circuit's initial state.

Full entanglement is used and optimization starts from a small jitter off zero parameters.
The jitter matters because zero parameters sit exactly on the HF reference, a
stationary point where the optimizer stalls; noise lets it descend into the correlation
energy.

Full entanglement is required because adjacent-only gates can only
slide electrons between neighbouring orbitals (a Slater determinant in, a
Slater determinant out). It leaves the correlated states unreachable. With
these changes it reached chemical accuracy on H2 in quick checks and improved with more reps.

Error is now raised when Hartree-Fock data is not provided, rather than
silently producing a meaningless result.

### Reproducible seeding

A fixed `--seed` now reaches the Aer simulator (`seed_simulator`) and the
transpiler (`seed_transpiler`). Two runs with the same seed now produce
identical results.

### Exact statevector mode

A new `--exact` flag computes exact expectation values through the Aer
EstimatorV2 (`default_precision=0.0`) with no shot noise. It overrides
`--shots`.

### Minimum energy reporting

The reported minimum is now the best evaluated iteration: the energy and
the parameters come from the same step, rather than pairing the lowest
observed energy with whatever parameters happened to be stored alongside
it. This applies to every run, not only exact mode.

### Noise model fix

`--noise` now reaches the backend. The flag was previously dropped before
the backend configuration was built, so noisy runs silently ran noiseless
and were recorded as if they were not.

### Spark incremental processing

Incremental processing now derives a deterministic `experiment_id` from the
experiment's own fields instead of a fresh value on each run, so
re-processing no longer duplicates the dataset every day.

### Batch generation

The batch run key now includes the basis set.

Tiers differ by basis set while sharing molecule, optimizer, init strategy,
seed, and ansatz, so without the basis in the key a finished Tier 1 (sto3g)
run marked the higher-basis tiers as done and they were silently skipped.

### Kafka delivery

A failed Kafka send is no longer dropped silently. Undelivered results are
spooled to disk (`gen/undelivered/`) as JSON for manual re-submission and the
run exits non-zero, so a downed broker cannot discard computed output while
the job still reports success.

---

## [2.0.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/2.0.0)

Complete rewrite of the simulation module, DAGs, tests, and
infrastructure. Adds batch generation, multiple ansatze and optimizers,
a full observability stack, and a storage migration from MinIO to Garage.
Removes legacy code paths and simplifies metrics.

### Removals

- `quantum-pipeline.py` root script removed. The package is now invoked
  via `quantum_pipeline.cli:main` entry point.
- Chemical accuracy metric removed from simulation output and tests.
- Scientific literature references replaced with simpler PySCF-derived
  metrics (HF energy, nuclear repulsion) throughout the codebase.

### Batch generation

A batch system for generating ML training data across many configurations.
Four tiers sweep combinations of basis set, optimizer, init strategy, seed,
and ansatz. Three hardware lanes (two GPU, one CPU) run concurrently via
`ThreadPoolExecutor`, and state is persisted to `gen/ml_batch_state.json`
for idempotent resume. Progress metrics (`qp_batch_*`) are pushed to the
PushGateway per tier and lane.

### Multiple ansatze

The `--ansatz` flag selects between `EfficientSU2` (default),
`RealAmplitudes`, and `ExcitationPreserving`.

### Extended optimizer support

Eight optimizers are used in batch generation: L-BFGS-B, COBYLA, SLSQP,
Nelder-Mead, Powell, BFGS, CG, and TNC. Additional scipy optimizers
(Newton-CG, COBYQA, trust-constr, dogleg, trust-ncg, trust-exact,
trust-krylov) are available but less tested.

### Observability

`PerformanceMonitor` collects system and experiment metrics and exports
them to the Prometheus PushGateway. Monitoring environment variables
renamed from `QUANTUM_PERFORMANCE_*` to shorter names:
`MONITORING_ENABLED`, `MONITORING_INTERVAL`, `PUSHGATEWAY_URL`,
`MONITORING_EXPORT_FORMAT`. Metrics use the `qp_` prefix (`qp_vqe_*` for
experiment metrics, `qp_sys_*` for system metrics, `qp_batch_*` for batch
progress).

Grafana dashboards added for VQE experiment tracking, batch progress,
and system resource usage (`monitoring/grafana/dashboards/`).

Full exporter stack in the Docker Compose environment: statsd-exporter,
postgres-exporter, redis-exporter, nvidia-gpu-exporter, and Garage S3
metrics. Prometheus scrape configuration covers all exporters and the
PushGateway.

### Storage migration

MinIO replaced by Garage (`dxflrs/garage`) as the S3-compatible object
store. Environment variables: `S3_ENDPOINT` (default `http://garage:3901`),
`S3_REGION`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`. Feature tables are synced
to Cloudflare R2 via the R2 sync DAG.

### Docker

- GPU image updated to CUDA 12.6.3, builds qiskit-aer from source with
  cuQuantum. `CUDA_ARCH` build argument controls the target GPU
  architecture (default `8.6`).
- `DOCKER_GID` build argument for Airflow container to access the Docker
  socket (default `970`).

### Simulation module

`Runner`, `Solver`, and `Mapper` base classes now use proper ABCs.
Hardcoded constants (HF fidelity threshold, per-optimizer default
iterations) were moved to `configs/constants.py`.

The L-BFGS-B optimizer config had a workaround that set `ftol` and
`gtol` to `1e-15` when `max_iterations` was active, to prevent early
convergence. This was redundant - `compute_energy()` already enforces
the iteration limit by raising `MaxFunctionEvalsReachedError`. The hack
also prevented natural convergence, which is arguably worse for data
collection. Removed.

### DAGs

Configuration that was duplicated across 4 DAG files and 2 Spark scripts
(S3 paths, default args, Spark session setup) now lives in
`docker/airflow/common/`. Retries use exponential backoff. Spark tasks
have SLA targets. A dedicated batch generation DAG orchestrates ML data
collection runs, including container image builds. Airflow logic
simplified by removing overly complex scheduling and retry paths.

### Tests

Solver tests were spread across 8 files with overlapping coverage (4
files testing `VQESolver`, 3 testing optimizer config). Consolidated to
4 files. Deleted 6 tests that were testing `scipy.optimize.minimize`
behavior rather than project itself.

Added `pytest-xdist` for parallel test execution and `@pytest.mark.slow`
for a fast inner loop (`pytest -m "not slow"` runs in ~38s).

### Verification

Ran the refactored simulation across a range of configurations. All
combinations completed correctly on CPU (Aer statevector, seed 42,
EfficientSU2 2 reps unless noted). The table below is a partial sample;
more combinations are still being verified.

| Optimizer | Basis | Init | Iters | H\(_2\) (Ha) | HeH\(^+\) (Ha) | Notes |
|-----------|-------|------|-------|---------|-----------|-------|
| COBYLA | sto-3g | random | 30 | -1.555 | -4.004 | Completed naturally |
| L-BFGS-B | sto-3g | random | 30 | -0.895 | -3.283 | Hard limit |
| SLSQP | sto-3g | random | 50 | -1.111 | -3.562 | RealAmplitudes 3r |
| Nelder-Mead | sto-3g | random | 50 | -0.553 | -3.200 | |
| Powell | sto-3g | random | 30 | -0.005 | -0.011 | ExcitationPreserving |
| COBYLA | sto-3g | random | 235/221 | -1.785 | -4.338 | Convergence 1e-4 |
| COBYLA | sto-3g | hf | 50 | -1.836 | -4.267 | |
| BFGS | sto-3g | hf | 40 | -1.838 | -4.224 | |
| L-BFGS-B | sto-3g | hf | 30 | -1.838 | -4.218 | |
| L-BFGS-B | 6-31g | random | 1029/1372 | +2.101 | -0.956 | H\(_2\) stuck in local min |
| L-BFGS-B | 6-31g | hf | 50 | -1.857 | -4.294 | HF start, single run |

The last two rows are a good example of why initialization matters.
L-BFGS-B with random init on 6-31g spent 1029 iterations to arrive at a
positive energy for H\(_2\), a poor minimum. The same setup with HF init
reached -1.857 Ha in 50 iterations.

---

## [1.4.0](https://github.com/straightchlorine/quantum-pipeline/releases/tag/1.4.0)

### Hartree-Fock Initialization

The random parameter initialization used in prior versions (uniform
\([0, 2\pi)\)) was thought at the time to be a major contributor to poor
convergence. The October 2026 benchmark later found that runs from both starts
stop on the same plateau (see
[Why Runs Stop on the Plateau](scientific/benchmarking.md#why-runs-stop-on-the-plateau)).

Version 1.4.0 adds `--init-strategy hf`, which attempts to start VQE
from the classical Hartree-Fock solution instead.

Prepending a HartreeFock circuit to EfficientSU2 and setting all parameters to
zero - turned out not to work. The fixed CX entangling gates in EfficientSU2
are not parameterized and always act, regardless of rotation angles.

At zero parameters the rotation gates become identity, but the CX gates still
alter the HF state.

The current approach runs a short classical pre-optimization that finds
EfficientSU2 parameters which directly prepare the HF state through the
ansatz, by maximizing state fidelity via `Statevector` simulation. This
partially resolves the initialization problem - for H\(_2\) (reps=1,
16 parameters) the pre-optimization reliably achieves fidelity of 1.0,
while for H\(_2\)O (reps=2, 72 parameters) it reaches approximately 0.993.

Early results comparing v1.3.x (random init) against v1.4.0 (HF init)
under the same conditions (sto-3g, COBYLA, reps=2, statevector, GPU,
max 300 iterations):

**H\(_2\)** (4 qubits, 32 parameters, HF reference: -1.117 Ha):

| Version | Init | Best electronic | Total energy | Iterations | Time |
|---------|------|----------------|-------------|------------|------|
| v1.3.x | Random | -1.73 Ha | n/a | 300 | 23 s |
| v1.4.0 | HF | -1.837 Ha | -1.122 Ha | 187 | 15 s |

The random run oscillated around -1.68 to -1.73 Ha without settling, while
HF init converged in 187 iterations (below the 300 limit) and found energy
within 5 mHa of the HF reference. Pre-optimization fidelity: 1.000.

**H\(_2\)O** (12 qubits, 72 parameters, HF reference: -74.963 Ha):

| Version | Init | Best electronic | Total energy | Iterations | Time |
|---------|------|----------------|-------------|------------|------|
| v1.3.x | Random | ~-75.95 Ha | n/a | 300 | 965 s |
| v1.4.0 | HF | -84.209 Ha | -75.016 Ha | 300 | 660 s |

The random run showed large oscillations at the end (costs jumping between
-73 and -76 Ha between iterations), indicating the optimizer was struggling
with the landscape. The HF run produced a stable result 53 mHa below the
HF reference, capturing some correlation energy. Pre-optimization fidelity:
0.993.

!!! note
    v1.3.x did not account for nuclear repulsion energy, so total energy is
    not available for those runs. The electronic energies are not directly
    comparable between versions - the v1.4.0 total energy column is what
    should be compared against literature values.

These results are encouraging but there is a lot more work to be done -
particularly around scaling the pre-optimization to larger molecules and
higher ansatz reps, where fidelity drops and the approach becomes slower.
Alternative strategies such as ADAPT-VQE or layer-by-layer parameter
fitting have not been explored yet.

### Nuclear Repulsion Energy

VQE optimizes the electronic Hamiltonian, which does not include nuclear
repulsion energy. Previous versions reported only the raw VQE minimum,
making it difficult to compare results against literature values directly.

The pipeline now captures nuclear repulsion energy from PySCF and adds it
to the VQE result. `VQEResult` exposes a `total_energy` property
(electronic + nuclear repulsion), and both components are logged:

```
Best energy: -1.83805736 Ha
Total energy (electronic + nuclear repulsion): -1.12295302 Ha
  (nuclear repulsion: 0.71510434 Ha)
```

### Code Organization

- **`quantum_pipeline/circuits/` package** - `HFData` and
  `build_hf_initial_state` moved from `solvers/` into a dedicated module,
  since initial state construction is circuit-level work rather than solver
  logic.
- **Mapper wrapper** - `Mapper.get_qiskit_mapper()` provides access to
  the underlying qiskit-nature mapper, so that circuit construction does
  not depend on direct qiskit imports.

### Bug Fixes

- **Timer context manager** - accessing `Timer.elapsed` inside a `with`
  block before `__exit__` ran caused `ValueError` when
  `MaxFunctionEvalsReachedError` was raised. The exception is now handled
  after the timer block exits.
- **Convergence vs max-iterations** - the `--convergence` flag no longer
  conflicts with the default `max_iterations=100`. When convergence mode
  is enabled, `max_iterations` is cleared unless explicitly set.
- **Simulation method validation** - GPU-only methods now produce a clear
  error when `--gpu` is not enabled.
- **Ansatz reps parsing** - `--ansatz-reps` is correctly parsed as an
  integer.

### Known Limitations

The items below are either known to be incomplete or are being actively
worked on:

- **HF pre-optimization scaling** - for molecules with many qubits and
  high ansatz reps, the fidelity pre-optimization may not converge to a
  satisfactory starting state. This is a known weakness of the current
  approach.
- **EfficientSU2 ansatz** - the hardware-efficient ansatz still does not
  preserve particle number or spin symmetry. The anomalies documented in
  the thesis (e.g. HeH\(^+\) sub-FCI energy) remain possible.
