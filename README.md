<p align="center">
  <img src="https://qp-docs.codextechnologies.org/mkdocs/banner.svg" alt="Quantum Pipeline" width="350">
</p>

<div align="center">

[Documentation](https://docs.qp.piotrkrzysztof.dev) &middot; [Quick Start](https://docs.qp.piotrkrzysztof.dev/getting-started/quick-start/) &middot; [Examples](https://docs.qp.piotrkrzysztof.dev/usage/examples/)

[![PyPI version](https://badge.fury.io/py/quantum-pipeline.svg)](https://pypi.org/project/quantum-pipeline/)
[![PyPI Total Downloads](https://static.pepy.tech/badge/quantum-pipeline)](https://pepy.tech/project/quantum-pipeline)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/quantum-pipeline)](https://pypi.org/project/quantum-pipeline/)
[![Docker Pulls](https://img.shields.io/docker/pulls/straightchlorine/quantum-pipeline.svg)](https://hub.docker.com/r/straightchlorine/quantum-pipeline)
[![ghcr.io](https://img.shields.io/badge/ghcr.io-cpu%20%7C%20gpu-blue?logo=github)](https://github.com/straightchlorine/quantum-pipeline/pkgs/container/quantum-pipeline)

Ground-state energies of molecules with the Variational Quantum Eigensolver - and the infrastructure
to keep every iteration it takes to get there.

</div>

<p align="center">
  <img src="https://raw.githubusercontent.com/straightchlorine/quantum-pipeline/master/docs/assets/hydrogen.png"
       alt="Terminal: quantum-pipeline runs VQE on the hydrogen molecule in STO-3G with 4 qubits and 32 parameters. It converges after 33 steps at a total energy of -1.137284 Ha, 20.525 mHa below the Hartree-Fock reference."
       width="800">
</p>

<p align="center"><sub>The hydrogen molecule, H₂, at 0.74 Å. The energy matches exact diagonalisation in the same basis.</sub></p>

## Architecture

```mermaid
graph LR
    M[molecules.json] --> HF

    subgraph sim["quantum-pipeline (pip install)"]
        HF[PySCF<br/>Hartree-Fock reference] --> VQE[VQE loop<br/>Qiskit ansatz, scipy optimizer<br/>Aer on CPU or GPU]
    end

    VQE --> Out[PDF report +<br/>convergence plots]

    subgraph platform["data platform (docker compose, optional)"]
        K[Kafka<br/>one Avro message per finished run] --> S[Spark jobs<br/>scheduled by Airflow] --> I[(Iceberg tables<br/>on Garage)]
        I --> ML["ML module<br/>predict convergence from the first K steps"]
    end

    VQE -->|result with all iterations| K
    VQE -->|metrics| G[Prometheus + Grafana]
```

Point `quantum-pipeline` at a JSON file of molecules and it runs VQE for each one. PySCF supplies the Hartree-Fock starting point, Qiskit builds the ansatz, a scipy optimizer drives it, and Aer simulates the circuit on CPU or on an NVIDIA GPU. A run ends with a PDF report and a convergence plot per molecule.

Everything to the right of the solver is optional. With Kafka on, the finished result of each molecule, with every iteration in it, leaves the solver as one Avro message, and Spark jobs scheduled by Airflow land those messages in Iceberg tables.

Prometheus metrics and a Grafana dashboard with alert rules watch the run. The ML module, which reads the tables to predict from the first iterations whether a run will converge, is in progress and not part of a normal run.

## What it does

- Runs VQE for every molecule in a JSON file, in `sto3g`, `6-31g` or `cc-pvdz`
- Simulates with Qiskit Aer on CPU, or on a GPU through the CUDA Thrust backend with the `:gpu` image ([Docker Hub](https://hub.docker.com/r/straightchlorine/quantum-pipeline/tags?name=gpu) &middot; [GHCR](https://github.com/straightchlorine/quantum-pipeline/pkgs/container/quantum-pipeline))
- Lets you pick the classical optimiser (L-BFGS-B, COBYLA, SLSQP, Nelder-Mead, Powell, BFGS, CG, TNC, Newton-CG, trust-constr), the ansatz depth, the step and evaluation limits and the convergence threshold
- Writes a PDF report and PNG convergence plots to `gen/`
- Streams each finished run, with all its evaluations, to Kafka as Avro, with a schema registry
- Turns the stream into Iceberg tables with Spark and Airflow
- Exports Prometheus metrics and ships a Grafana dashboard
- Work in progress: models that predict convergence and final energy from the first iterations of a run

## Quick Start

```bash
pip install quantum-pipeline
quantum-pipeline -f data/molecules.json -b sto3g --max-steps 100 --optimizer L-BFGS-B --report
```

Or with Docker:

```bash
docker pull straightchlorine/quantum-pipeline:cpu
docker run --rm straightchlorine/quantum-pipeline:cpu -f data/molecules.json -b sto3g --max-steps 100
```

Both images are on [Docker Hub](https://hub.docker.com/r/straightchlorine/quantum-pipeline/tags) as `straightchlorine/quantum-pipeline:cpu` and `:gpu`, and on [GHCR](https://github.com/straightchlorine/quantum-pipeline/pkgs/container/quantum-pipeline) as `ghcr.io/straightchlorine/quantum-pipeline` with the same tags.

The GPU image is built for compute capabilities 6.1, 7.0, 8.0 and 9.0 (plus PTX), so it targets NVIDIA GPUs with compute capability 6.1 or newer. To build for one GPU only, rebuild it with the `CUDA_ARCH` build argument - see the [GPU acceleration page](https://docs.qp.piotrkrzysztof.dev/deployment/gpu-acceleration/).

The [installation guide](https://docs.qp.piotrkrzysztof.dev/getting-started/installation/) covers GPU acceleration; the [deployment guide](https://docs.qp.piotrkrzysztof.dev/deployment/) brings up the full platform with `docker compose`.

## Documentation

Docs at <https://docs.qp.piotrkrzysztof.dev>. Build them locally with:

```bash
pdm install -G docs
pdm run mkdocs serve
```

Started as an engineering thesis, continued through a master's. Source on [GitHub](https://github.com/straightchlorine/quantum-pipeline), mirrored on [Codeberg](https://codeberg.org/piotrkrzysztof/quantum-pipeline).

## License

MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

To the only God, be honour and glory for ever and ever.

</div>
