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

## Prerrequisitos

- [Docker](https://docs.docker.com/engine/install/ubuntu/)

## Documentacion del repo
Este repositorio incluye el código tanto para la parte de detección (CNN), como las simulaciones de la parte de action (schedulers), como un código que hace una inferencia usando el modelo entrenado y presenta resultados para que el scheduler lo pueda usar (aunque en una xapp igual hay que hacerlo de otra manera, pero seguramente con la misma estructura de salida de la inferencia).


## Instalación

Todo el código se ejecuta levantando un contenedor y ejecutándolo ahí, donde están las dependencias y se conecta con el servidor de MLflow desplegado en otro contenedor de guybrush. Dicho contenedor viene de harbor y se llama como: 
```bash
harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps
```

### Importante:
Retocar los .sh dentro de scripts/run/, porque tienen rutas a mi carpeta de guybrush en el volumen -v que copian. Esto hay que hacerlo para todos esos archivos .sh.
A mayores, crear dos carpetas:

``` bash
/Images
/scripts/results
```
Este contenedor se usa luego con los scripts que están dentro de scripts/run/. Están distribuidos por carpetas según su función a grandes rasgos, y en cada .sh se puede ver el fichero python al que se llama.
Como primera opción recomiendo ejecutar:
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
La mayoría de parámetros relevantes para la generación del dataset y el entrenamiento de la CNN se definen en
```bash
/scripts/src/utils/config/config.yaml
```
y casi todos los scripts leen dicho archivo. Para la parte de las simulaciones también hay parámetros en 
```bash
/scripts/src/utils/config/config_action.yaml
```
Los scripts de código python se ejecutan usando el contenedor docker previamente levantado, que copia el volumen y ejecuta con las dependencias. Esto hace que navegar entre referencias en el editor pueda ser algo más tedioso porque no las linkea igual, pero así está aislado del resto de guybrush.
Para ejecutarlos están el conjunto de archivos .sh dentro de 
```bash
/scripts/run/
```
que se divide a su vez en más carpetas.
La carpeta /Action tiene los scritps usados para la obtención de resultados de simulación, desde obtención de gráficas como la topología de gNB y UE, como comparativas de los diferentes schedulers (MAX-Throughput, Round-Robin y Proportional Fair). En principio se han sacado todos los resultados requeridos en la parte de simulación (tanto comparando los schedulers como su comportamiento en escenarios de PRBs jammeados) y se han volcado en Confluence: https://intranet.gradiant.org/confluence/display/NATWORK/Simulaciones+del+scheduler+de+reAction y https://intranet.gradiant.org/confluence/pages/viewpage.action?pageId=233785629

La carpeta /Detection es la que define la generación del dataset y el entrenamiento con el mismo. Si se quiere generar un dataset nuevo, con ciertas características configuradas config.yaml como se ha descrito antes, hay que ejecutar:
```bash
./scripts/run/Detection/docker_prepare_dataset_from_mongo.sh
```
y para realizar un entrenamiento y subirlo a MLflow se usa
```bash
./scripts/run/Detection/docker_train.sh
```
en principio si se genera un dataset con unos parámetros definidos en config.yaml y se entrena con el mismo, no debería haber ningún error. Al realizar un entrenamiento, para acceder a MLflow desde casa y revisar tanto las métricas, parámetros y artefactos (que incluyen plots, el config.yaml y los pesos), se puede seguir esta guía: https://intranet.gradiant.org/confluence/pages/viewpage.action?pageId=214744217, a partir del "Paso 5. Conexión remota desde tu PC". Dentro de MLflow, hay una carpeta de experimento con el nombre del proyecto de NATWORK, ahí se pueden ver volcados los resultados de los entrenamientos, ordenarlos, entrar para ver todo lo subido por entrenaminto, etc.

La carpeta de reAction tiene un script realmente relevante,
```bash
 /scripts/run/reAction/infer_prb_jamming.sh
```
 que coge una captura de ejemplo de las guardadas en la base de datos y devuelve los PRBs con sus flags de detección de jamming (1 es jamming, 0 no) y las probabilidades asociadas a que sea jamming (que finalmente creo que no van a tener utilidad pero por si se quería usar para detecciones más "blandas" combinándolo con otro algoritmo de CERTH/HES-SO), las imprime por terminal y al final las guarda en una serie de archivos dentro de una carpeta generada "INFER_fechayhora", dentro de /scripts/results, Hay un .json de metadatos, un .csv que guarda lo impreso por terminal para que sea legible, y un .npy que es realmente el array con la máscara que indica los PRBs a bloquear (un array de uint8 básicamente).

La carpeta de Utils tiene .sh que he ido utilizando para explorar en su momento la BDD de MongoDB, testear la conexión con MLflow como se explicó antes, y funcionalidades como limpiar resultados cuando se acumulan muchos, entrar en el contenedor de docker para revisar cosas, cambiar formatos de archivos, generar dataset para subir a la plataforma de NATWORK, etc. No deberían aportar demasiado utilizarlas, son cosas más residuales.


## License

Developed by Centro Tecnolóxico de Telecomunicacións de Galicia (GRADIANT) (c) 2025

See license file for more information.

## Authors

- [Jorge Pose Eiroa](jpose@gradiant.org)

## Maintainer

- [Jorge Pose Eiroa](jpose@gradiant.org)
