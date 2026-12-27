---
title: "Frequently Asked Questions (FAQ)"
description: "Answers to frequent questions about installing, running and deploying Quantum Pipeline, its data platform, monitoring, supported molecules and simulation speed."
---

# Frequently Asked Questions

Short answers to common questions, grouped by topic. Click a question to expand
it. Where another page owns the detail, the answer links to it.

## General

??? question "What is Quantum Pipeline?"
    Quantum Pipeline is a framework that runs the Variational Quantum Eigensolver
    (VQE) on molecules, using Qiskit and PySCF, to estimate their ground-state
    energy. It can also stream each finished result through Kafka into Spark,
    Airflow and Iceberg tables for analysis; that part is optional. Simulation
    runs on the CPU or, with the GPU image, on an NVIDIA GPU.

??? question "What is the Variational Quantum Eigensolver (VQE)?"
    VQE is a hybrid quantum-classical algorithm. It iteratively optimises a
    parameterised quantum circuit to find the ground-state energy of a molecule.
    See the [VQE Algorithm](../scientific/vqe-algorithm.md) page for how Quantum
    Pipeline implements it.

??? question "What molecules are supported?"
    Any molecule you describe in a JSON file with `symbols` and `coords`; charge,
    multiplicity and units are optional (see
    [Quick Start](../getting-started/quick-start.md#molecule-data)). The basis set
    must be `sto3g`, `6-31g` or `cc-pvdz`. `data/molecules.json` holds 9 molecules
    (H\(_2\), H\(_2\)O, He\(_2\), LiH, BeH, BH, CH\(_4\), NH\(_3\), N\(_2\)).
    `data/molecules.thesis.json` holds the eight of the thesis, with their qubit
    counts at `sto3g`: H\(_2\) 4, HeH\(^+\) 4, LiH 12, BeH\(_2\) 14,
    H\(_2\)O 14, NH\(_3\) 16, CO\(_2\) 30 and N\(_2\) 20. The counts for the
    other basis sets are in
    [Basis Sets](../scientific/basis-sets.md#qubits-per-molecule-and-basis-set).
    [`--freeze-core`](../usage/configuration.md#-freeze-core) lowers them for
    molecules with core electrons.

??? question "Can Quantum Pipeline connect to real quantum hardware?"
    Yes, through the `--ibm` flag, which selects an IBM Quantum backend with
    Qiskit IBM Runtime. It needs `IBM_RUNTIME_CHANNEL`, `IBM_RUNTIME_INSTANCE`
    and `IBM_RUNTIME_TOKEN` in the environment. Hardware cannot return exact
    values, so without `--shots` the run samples 1024 shots, which a gradient
    optimiser such as the default L-BFGS-B refuses: pair it with `COBYLA`. All
    benchmarks in these docs ran on simulators. See
    [`--ibm`](../usage/configuration.md#-ibm).

??? question "Who developed Quantum Pipeline and under what licence?"
    Piotr Krzysztof Lis developed it, as an engineering thesis project that is
    continued as a master's thesis project. It is open-source software under the
    MIT licence.

    [GitHub](https://github.com/straightchlorine/quantum-pipeline) &middot;
    [Codeberg](https://codeberg.org/piotrkrzysztof/quantum-pipeline)

    [GitHub](https://github.com/straightchlorine/quantum-pipeline) &middot;
    [Codeberg](https://codeberg.org/piotrkrzysztof/quantum-pipeline)

## Installation

??? question "Which Python version is required?"
    Python 3.10 to 3.14; the CI tests all five. Installing from source with PDM,
    and the Docker images, use Python 3.12 or newer; on 3.10 and 3.11 install with
    pip. See [Installation](../getting-started/installation.md#prerequisites).

??? question "Can I use Quantum Pipeline on Windows?"
    Linux is the only tested platform: the CI runs on Linux and the package
    declares POSIX/Linux. macOS and Windows with WSL2 are untested; CPU-only use
    may work. Native Windows is not supported.

??? question "How do I install GPU support?"
    Install an NVIDIA driver (525 or newer) and the NVIDIA Container Toolkit on the
    host, then run the GPU image (`straightchlorine/quantum-pipeline:gpu`, also on
    GHCR) with `--gpus all` and the `--gpu` flag. Since 2.3.0 the published image
    is built for Pascal (GTX 10xx) up to Hopper, and newer cards through PTX, so
    you do not need to rebuild it; cards newer than Hopper need driver 560 or
    newer. See
    [GPU Acceleration](../deployment/gpu-acceleration.md#prerequisites).

??? question "Can I install without Docker?"
    Yes. `pip install quantum-pipeline` installs the simulation module with its
    dependencies, and it runs VQE on the CPU of your machine. Docker and Docker
    Compose are needed only for the container images and the full platform; Kafka
    and the rest of the platform are optional. GPU runs use the GPU image.

## Usage

??? question "How do I choose the right optimizer?"
    The pipeline has ten: `L-BFGS-B` (the default), `COBYLA`, `SLSQP`,
    `Nelder-Mead`, `Powell`, `BFGS`, `CG`, `TNC`, `Newton-CG` and `trust-constr`.
    Seven use a gradient and need an exact run, so they are refused with
    `--shots` (exit code 2, see
    [Troubleshooting](troubleshooting.md#run-exits-with-code-2-and-one-error-line));
    `COBYLA`, `Nelder-Mead` and `Powell` need none. `Newton-CG` also
    needs the [analytic path](../usage/configuration.md#-exact). The benchmark
    used `L-BFGS-B` only; [Optimizers](../usage/optimizers.md) lists all ten
    and the options each one gets.

??? question "What basis set should I use?"
    `sto3g` is the default, needs the fewest qubits, and is the one basis set the
    benchmark ran for every molecule. `cc-pvdz` describes the molecule more finely
    but takes far more qubits (20 for H\(_2\)); in the benchmark it ran on
    H\(_2\) only, and no run there reached the exact energy. See
    [Basis Sets](../scientific/basis-sets.md).

??? question "Which ansatz should I use?"
    `--ansatz` takes `EfficientSU2` (the default and most-tested one),
    `RealAmplitudes` or `ExcitationPreserving`. `ExcitationPreserving` keeps the
    electron count fixed; the other two can end with the wrong number of
    electrons. `--ansatz-reps` (default 2)
    sets the circuit depth, and the entanglement pattern is fixed per ansatz. The
    gates and parameter counts are in
    [Ansatz Construction](../scientific/vqe-algorithm.md#ansatz-construction).

??? question "What initialization strategies are available?"
    `--init-strategy` takes `random` (the default), which starts every angle
    uniformly in [0, 2pi), or `hf`, which first searches classically for angles at
    which the ansatz prepares the Hartree-Fock state. The search runs for
    `EfficientSU2` and `RealAmplitudes` and falls back to random, with a warning,
    when no Hartree-Fock data is available; `ExcitationPreserving` always starts
    from the Hartree-Fock state, and `hf` only narrows its random nudge. Neither
    start reliably reaches the exact energy (see
    [Benchmarking](../scientific/benchmarking.md#converged-energies)), and `hf`
    with `EfficientSU2` can stall at the Hartree-Fock energy at the default 2
    repetitions (see
    [The Stall at 2 Repetitions](../scientific/vqe-algorithm.md#the-stall-at-2-repetitions)).
    Results differ from seed to seed, so compare strategies over several seeds.

??? question "Why do I get different results with the same --seed?"
    With `--seed` the starting angles, and the simulator and transpiler where the
    run uses them, are seeded, so a rerun starts from the same point. On the
    analytic path two such runs agree bit for bit, in any process on one machine with the
    same library versions. On the Aer path they can
    end slightly apart: in the benchmark, identical reruns ended up to about
    3.5e-4 Ha apart, and the CPU and GPU lanes differed by similar amounts (see
    [Reproducibility](../scientific/benchmarking.md#reproducibility)). Without
    `--seed` a random start differs on every run,
    while the `hf` search and `ExcitationPreserving` use a fixed seed of 0.

??? question "How do I run multiple simulations in parallel?"
    One command runs the molecules of a file one after another; `--molecule-index N`
    picks a single molecule, so you can start one process or container per
    molecule. For large sweeps the repository has
    [`scripts/generate_ml_batch.py`](https://codeberg.org/piotrkrzysztof/quantum-pipeline/src/branch/master/scripts/generate_ml_batch.py),
    which runs three lanes at once (two GPU, one CPU) and resumes where it stopped.
    The `vqe_batch_generation` Airflow DAG starts it with `{"tier": N}`, and each of
    the four tiers fixes a basis set, optimiser set, seed count and ansatz. It
    needs the Docker Compose stack; see
    [DAG 3](../data-platform/airflow-orchestration.md#dag-3-vqe_batch_generation).

??? question "How do I interpret the simulation output?"
    The log prints `Best energy`, which is the electronic energy only, and then
    `Total energy`, which adds the nuclear repulsion and, with `--freeze-core`, the
    frozen core. Compare the total with the Hartree-Fock reference and with
    literature values. The report gives both. The log also gives the number of energy
    evaluations and of optimiser steps, the Hamiltonian, mapping and VQE
    times, and, with `--convergence`, whether the optimiser converged. A worked
    example is in
    [Quick Start](../getting-started/quick-start.md#expected-output).

## Data Platform

??? question "Do I need Kafka to run simulations?"
    No. Without `--kafka` the run logs its results and, with `--report`, writes a
    PDF report and plots to `gen/`. `--kafka` streams each finished molecule to the
    broker.

??? question "Can I use the pipeline without Spark?"
    Yes. With `--kafka`, Redpanda Connect still writes every result to Garage
    (S3-compatible storage) as JSON, or as Avro with the Kafka Connect
    alternative. Spark is only needed to turn those files into the Iceberg feature
    tables. Any JSON or Avro reader can open the raw files; see
    [Serialization](../architecture/serialization.md#overview).

??? question "How do I access stored simulation data?"
    Raw results are in the `raw-results` bucket and the Iceberg feature tables are
    under `features/warehouse/quantum_features/`, both in Garage. Any S3 client can
    read them with `S3_ENDPOINT`, `S3_ACCESS_KEY` and `S3_SECRET_KEY` from `.env`,
    and Spark SQL queries the feature tables. See
    [Garage Integration](../data-platform/iceberg-storage.md#garage-integration).

??? question "What serialization format is used?"
    Avro on the wire between the producer and Kafka, with schemas in the Confluent
    Schema Registry. At rest it is JSON (Redpanda Connect, the default) or Avro
    (Kafka Connect). A field added to a result dataclass gets a nullable default in
    its Avro schema, so older and newer messages stay decodable; see
    [Serialization](../architecture/serialization.md#schema-evolution).

??? question "What happens if Kafka goes down during a simulation?"
    Each send is tried 3 times, 2 seconds apart (`--retries`, `--retry-delay`),
    and waits up to 10 seconds for all acknowledgements (`--timeout`, `--acks`).
    If the broker cannot be reached at all, the producer fails to start and the
    molecule fails at once. A molecule that could not be sent is written to
    `gen/undelivered/` as JSON, the run goes on with the next molecule, and it
    exits with code 1 at the end. Nothing sends those files again automatically;
    results Kafka already accepted reach Garage through Redpanda Connect. See
    [Kafka Streaming](../data-platform/kafka-streaming.md#producer-configuration).

## Monitoring

??? question "How do I enable monitoring?"
    Pass `--enable-performance-monitoring` or set `MONITORING_ENABLED=true`. The
    environment variables are `PUSHGATEWAY_URL` (default `http://localhost:9091`),
    `MONITORING_INTERVAL` (default 10 seconds), `MONITORING_EXPORT_FORMAT`
    (`prometheus`, `json` or `both`) and `CONTAINER_TYPE` (a label). With the flag,
    `--performance-interval` (30 seconds) and `--performance-export-format`
    (`both`) always apply, so those two environment variables are ignored; only
    `--performance-pushgateway` falls back to `PUSHGATEWAY_URL`. See
    [Collection Configuration](../monitoring/performance-metrics.md#collection-configuration).

??? question "What metrics are collected?"
    Metric names start with `qp_`: `qp_vqe_*` for each molecule (timings, energy,
    iterations, deviation from the Hartree-Fock energy), `qp_sys_*` for system
    resources (CPU, load, memory, uptime) and `qp_batch_*` for batch progress per
    tier and lane. GPU metrics come from the separate `nvidia-gpu-exporter`
    service. See [Performance Metrics](../monitoring/performance-metrics.md) for
    the full list.

## Deployment

??? question "Can I run Quantum Pipeline on a cloud provider?"
    Nothing in the Docker Compose stack is provider-specific, and a GPU run needs a
    GPU host (see
    [GPU Acceleration](../deployment/gpu-acceleration.md#prerequisites)). These docs do not cover a cloud
    deployment. The files under `terraform/` are an unfinished roadmap, not a
    working deployment.

??? question "How do I scale the processing layer?"
    The compose file runs one Spark worker, one Kafka broker and a one-partition
    `experiment.vqe` topic. Add Spark workers with `--scale spark-worker=N`, as
    described under [Scaling](../deployment/docker-compose.md#spark-workers).
    Extra brokers or a
    multi-node Garage are not part of the provided stack.

??? question "How do I back up my data?"
    Garage keeps its data in the Docker volumes `quantum-garage-data` and
    `quantum-garage-meta`; back those up with `docker volume` commands or use
    host-mounted volumes. The `r2_sync` DAG copies only the two ML feature tables
    to Cloudflare R2, and only once R2 credentials are set. Iceberg snapshots are
    stored in the same bucket, so they allow time-travel queries but are not a
    backup.

??? question "How do I update to a newer version?"
    For pip, run `pip install --upgrade quantum-pipeline`; for the images,
    `docker pull straightchlorine/quantum-pipeline:cpu` (or `:gpu`). The compose
    stack builds its Airflow, Spark and simulation images from the repository, so
    update the repository and rebuild them. Read the
    [changelog](../changelog.md) for breaking changes first.

## Performance

??? question "What speedup can I expect with GPU acceleration?"
    At 4 qubits the GPU is no faster than the CPU, and the gain per evaluation grows
    with the qubit count.
    `--gpu` also switches off the analytic gradient path. See
    [Is the GPU Faster?](../scientific/benchmarking.md#speed-per-evaluation) and
    [Analytic Gradient Path](../scientific/analytic-gradient.md#when-the-pipeline-uses-it).

??? question "How do I speed up optimization?"
    For an exact run of up to 16 qubits, leave `--gpu` off so the default
    L-BFGS-B takes the analytic path, which is far faster to converge than either
    Aer lane; above 16 qubits `--gpu` helps. `--convergence` with a looser `--threshold` (for example
    `1e-4`) stops sooner at the cost of precision. `--init-strategy hf` needs
    fewer evaluations but more wall time at STO-3G, because its pre-optimisation
    costs more than it saves (see
    [Benchmarking](../scientific/benchmarking.md#hartree-fock-start-at-sto-3g)).

??? question "Why are my energy values different from reference literature?"
    Common causes: comparing the electronic energy with a total energy; a literature value computed in another basis set, since
    the lowest energy VQE can reach is the FCI energy of your basis set (see the
    [reference table](../scientific/benchmarking.md#molecules-and-reference-energies));
    a run that stopped on the Hartree-Fock energy; and a wrong electron-number
    sector, where an energy below the exact value is a fault, not a success.
    Every run logs the exact energy of your basis set and the difference to it, unless the molecule
    is too large. Compare with those first, and see
    [Incorrect Energy Values](troubleshooting.md#incorrect-energy-values).

For issues not covered here, see the [Troubleshooting](troubleshooting.md) guide or
open an issue on [GitHub](https://github.com/straightchlorine/quantum-pipeline).
