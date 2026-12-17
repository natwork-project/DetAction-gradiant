# Detaction deployment
The whole deployment (testbed) can be found at ./deployment/README.md.

# DetAction Module for Jamming Detection in a 5G-like Architecture

[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)  
[![Flake8 Status](./reports/badges/flake8-badge.svg)](./reports/flake8/index.html)  
[![Imports: isort](https://img.shields.io/badge/%20imports-isort-%231674b1?style=flat&labelColor=ef8336)](https://pycqa.github.io/isort/)  
[![Linting: pylint](https://img.shields.io/badge/linting-pylint-yellowgreen)](https://github.com/pylint-dev/pylint)  
[![Tests Status](./reports/badges/junit-tests-badge.svg)](./reports/junit/html-test-report.html)  
![Tests Coverage](./reports/badges/cov-badge.svg)


## Version

The current version is **0.1.0**, following [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Whenever applicable, the project version should be updated in the following locations:

- This README file.
- The changelog.
- The `__init__.py` file inside `com_natwork_pr_01531_detaction`.
- The `pyproject.toml` file.

## Prerequisites

- [Docker](https://docs.docker.com/engine/install/ubuntu/)

## Repository Documentation

This repository contains the code for both the detection component (CNN) and the action component simulations (schedulers). It also includes code that performs inference using the trained model and produces results that can be consumed by the scheduler.

Although the implementation may need to be adapted when integrated into an xApp, the inference output structure will most likely remain the same.

## Installation

All the code is executed inside a Docker container containing the required dependencies. The container also connects to the MLflow server deployed in another container within Guybrush.

The Docker image is hosted on Harbor and is named:

```bash
harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps
```

### Important

The `.sh` files inside `scripts/run/` must be modified because they contain paths pointing to my Guybrush folder in the volume mappings (`-v`). This must be done for all the `.sh` files in that directory.

Additionally, the following directories must be created:

```bash
/Images
/scripts/results
```

This container is subsequently used by the scripts located inside `scripts/run/`. These scripts are organized into subdirectories according to their general purpose. Each `.sh` file specifies the Python script it executes.

As a first step, I recommend running:

```bash
./scripts/run/Utils/Mlflow/docker_test.sh --run-external
```

This checks the connection to the MLflow server and verifies that it is running correctly.

If you encounter problems or the server is unavailable, some of the people who have previously worked with it include Mutaz (mabueisheh@gradiant.org) and Aurora (apperez@gradiant.org), among others.

You should also check that the Docker network is correctly configured by running:

```bash
docker network ls
```

Look for `mlflow_default`, which must exist. Our `.sh` scripts connect to this network, as it was the network originally used by MLflow.

## Usage

### Configuration files

The main configuration files are `config.yaml` and `config_action.yaml`.

Most of the relevant parameters for dataset generation and CNN training are defined in:

```bash
/scripts/src/utils/config/config.yaml
```

Most scripts read their configuration from this file.

The simulation component also has its own configuration parameters, which are defined in:

```bash
/scripts/src/utils/config/config_action.yaml
```

### Running the scripts

Python scripts are executed inside the previously mentioned Docker container. The container mounts the project directory as a volume and runs the scripts with the required dependencies.

This approach isolates the project from the rest of Guybrush. However, navigating between code references in the IDE may be somewhat more cumbersome because the editor does not resolve them in the same way as it would in a local Python environment.

The scripts are executed through the collection of `.sh` files located in:

```bash
/scripts/run/
```

This directory is further organized into several subdirectories.

### Action

The `/Action` directory contains the scripts used to generate simulation results.

These include:
- gNB and UE topology visualizations.
- Comparisons between different schedulers: MAX-Throughput, Round-Robin and Proportional Fair.
- Scheduler performance analysis under scenarios involving jammed PRBs.

At this stage, all the results required for the simulation component have been generated, including scheduler comparisons and their behaviour under PRB jamming scenarios. They have also been uploaded to Confluence:

- https://intranet.gradiant.org/confluence/display/NATWORK/Simulaciones+del+scheduler+de+reAction
- https://intranet.gradiant.org/confluence/pages/viewpage.action?pageId=233785629

### Detection

The `/Detection` directory contains the code for dataset generation and CNN training.

To generate a new dataset using the parameters defined in `config.yaml`, run:

```bash
./scripts/run/Detection/docker_prepare_dataset_from_mongo.sh
```

To train the model and upload the results to MLflow, run:

```bash
./scripts/run/Detection/docker_train.sh
```

Under normal circumstances, generating a dataset with the parameters specified in `config.yaml` and subsequently training the model should work without errors.

After training, you can access MLflow remotely from your PC to review the training metrics, parameters and artifacts, including plots, the `config.yaml` file and model weights.

To do so, follow this guide:

https://intranet.gradiant.org/confluence/pages/viewpage.action?pageId=214744217

Start from **"Step 5. Remote connection from your PC"**.

Inside MLflow, you will find an experiment folder named after the NATWORK project. It contains the results uploaded during training. You can browse the different runs, sort them and inspect all the information and artifacts associated with each training run.

### reAction

The `/reAction` directory contains one particularly relevant script:

```bash
/scripts/run/reAction/infer_prb_jamming.sh
```

This script retrieves an example capture from the database and performs inference, returning the PRBs along with their jamming detection flags:

- `1`: Jamming detected.
- `0`: No jamming detected.

It also returns the associated jamming probabilities. These probabilities may ultimately not be needed, but they are available in case softer detection approaches are required, for example by combining them with another algorithm developed.

The results are printed to the terminal and then saved into a newly generated directory named `INFER_<date_and_time>` inside `/scripts/results`.

Three files are generated:

- **JSON metadata file:** Contains information about the inference execution.
- **CSV file:** Stores the information printed to the terminal in a more readable format.
- **NPY file:** Contains the actual array representing the mask of PRBs to be blocked. It is essentially a `uint8` array indicating which PRBs should be blocked.

### Utils

The `/Utils` directory contains miscellaneous scripts that were developed for different purposes during the project.

These include:
- Exploring the MongoDB database.
- Testing the MLflow connection, as described above.
- Cleaning up accumulated results.
- Accessing the Docker container for debugging and inspection.
- Converting file formats.
- Generating datasets for uploading to the NATWORK platform.

These scripts are mostly auxiliary utilities and are not essential to the main project workflow.

## License

Developed by Centro Tecnolóxico de Telecomunicacións de Galicia (GRADIANT) (c) 2026.

See the LICENSE file for further information.
