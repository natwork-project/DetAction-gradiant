# COM-NATWORK-PR-01531-DetAction README

Jamming DetAction module in 5G-like architecture, for NATWORK project.

[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Flake8 Status](./reports/badges/flake8-badge.svg)](./reports/flake8/index.html)
[![Imports: isort](https://img.shields.io/badge/%20imports-isort-%231674b1?style=flat&labelColor=ef8336)](https://pycqa.github.io/isort/)
[![Linting: pylint](https://img.shields.io/badge/linting-pylint-yellowgreen)](https://github.com/pylint-dev/pylint)
[![Tests Status](./reports/badges/junit-tests-badge.svg)](./reports/junit/html-test-report.html)
![Tests Coverage](./reports/badges/cov-badge.svg)

---

## Version

Current version is 0.1.0 and was set according to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Project's version should be updated, when applicable:

- In this very file.
- In the changelog.
- In the \_\_init\_\_.py file inside com_natwork_pr_01531_detaction
- In the pyproject.toml file.

## Prerequisites

- [Poetry](https://github.com/python-poetry/poetry)
- [Pyenv](https://github.com/pyenv/pyenv)

## Documentation

In order to generate documentation, simply run:

```bash
poetry run pdoc -o docs -d google com_natwork_pr_01531_detaction
```

## Documentacion del repo
Este repositorio incluye el código tanto para la parte de detección (CNN), como las simulaciones de la parte de action (schedulers), como un código que hace una inferencia usando el modelo entrenado y presenta resultados para que el scheduler lo pueda usar (aunque en una xapp igual hay que hacerlo de otra manera, pero seguramente con la misma estructura de salida de la inferencia).



## Installation and building

Todo el código se ejecuta levantando un contenedor y ejecutándolo ahí, donde están las dependencias y se conecta con el servidor de MLflow desplegado en otro contenedor de guybrush. Para ello ejecutar el comando:

```bash
./docker_build.sh 
```
Este contenedor se usa luego con los scripts que están dentro de scripts/run/. Están distribuidos por carpetas según su función a grandes rasgos, y en cada .sh se puede ver el fichero python al que se llama.
Como primera opción recomiendo ejecutar 
```bash
./scripts/run/Utils/Mlflow/docker_test.sh --run-external
``` 
para comprobar la conexión y estado del servidor de MLflow, si da problemas o está caído, gente que ha trabajado con él son Mutaz (mabueisheh@gradiant.org) y Aurora (apperez@gradiant.org) entre otros. También revisar que no sea problema de la red docker con docker network ls
```bash
docker network ls
```
y buscando mlflow_default, que tiene que existir (nuestros .sh se conectan a esa red, que era la que usaba MLflow)

## Uso
Hablar de config.yaml (y config_action.yaml).
Explicar los .sh para entrenamiento y su orden, y donde ver resultados en mlflow
Explicar los de action respecto a las páginas de confluence
Comentario en los de Utils

De las diferentes carpetas que hay en /run, la que tiene más importancia es posiblemente la de /Detection, ya que es la que tiene los .sh que más tiempo requieren
## License

Developed by Centro Tecnolóxico de Telecomunicacións de Galicia (GRADIANT) (c) 2025

See license file for more information.

## Authors

- [Jorge Pose Eiroa](jpose@gradiant.org)

## Maintainer

- [Jorge Pose Eiroa](jpose@gradiant.org)
