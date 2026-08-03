# Diagnósticos y reproducción de la validación de laboratorio

Scripts que sostienen el informe de validación del detector de jamming
(`Data_DetAction_Lab/LAST_TEST/report/`, campañas del 29 y 30 de julio de 2026).

Se conservan porque **cada uno responde a una pregunta concreta que se planteó durante
el desarrollo**, y sin ellos las conclusiones del informe no son verificables por nadie
más. No son utilidades de uso general.

Todos se ejecutan dentro del contenedor de cálculo, con el repositorio montado en
`/app/NATWORK` y `PYTHONPATH=/app`.

## Reproducción de los resultados publicados

| script | qué produce |
|---|---|
| `run_batch_infer.sh` | Inferencia sobre las 12 capturas de la primera campaña (29 jul) → `report_infer/` |
| `run_infer_d2.sh` | Inferencia sobre las 16 capturas de la segunda campaña (30 jul) → `report_infer_d2/` |

Ambos usan `config_lab_synth.yaml`, el checkpoint `results_lab_synth/best_model.pth`,
agregación `kofn` y umbral por fragmento 0.44. Son los que generaron los ficheros
`probs_*.npy` sobre los que se calcularon todas las métricas del informe.

Las capturas de entrada no están versionadas por tamaño. Se recuperan de
`Data_DetAction_Lab/`, recortadas a 3 segundos.

## Diagnósticos del corpus

| script | pregunta que responde |
|---|---|
| `inspect_annotations.py` | ¿Las anotaciones de jamming del corpus dicen en qué frecuencias está el interferente? |
| `check_jam_metadata.py` | ¿Qué contiene realmente cada captura con jamming del corpus? |

`inspect_annotations.py` es el que motiva todo el enfoque del proyecto: reveló que las
426 anotaciones de jamming **no traen posición en frecuencia** (330 nulas y 96 cadenas
vacías). Sin esa información no se puede construir una etiqueta por PRB a partir del
corpus, y de ahí la decisión de sintetizar la interferencia sobre 5G limpio.

`check_jam_metadata.py` descifró que el corpus es una escalera de ganancias del jammer,
no un simple «hay o no hay jamming», lo que explica por qué la detección sobre él
degrada de forma gradual.

## Diagnósticos del entrenamiento

| script | pregunta que responde |
|---|---|
| `check_synth_learnability.py` | ¿Cuál es el techo alcanzable con estos datos? |
| `check_tone_position.py` | ¿La red aprende qué es un tono, o memoriza dónde está? |
| `check_model_by_waveform.py` | ¿Cómo rinde el modelo en cada forma de onda y tramo de JSR? |

`check_synth_learnability.py` compara el modelo con detectores triviales de potencia y
fue el que demostró que, sin normalización por ventana, el problema era **irresoluble
tal como estaba planteado**: la etiqueta no era computable desde el fragmento aislado.
Ninguna arquitectura habría funcionado.

`check_tone_position.py` probó que la cabeza densa memorizaba la posición exacta del
tono en lugar de aprender el concepto: al centrar el pico, el rendimiento se hundía.
De ahí la sustitución por la cabeza de convolución con promediado global.

## Evaluación contra jamming real

| script | pregunta que responde |
|---|---|
| `check_real_jamming.py` | ¿Transfiere el modelo al jamming real del corpus? |
| `check_amplitude_confound.py` | ¿Está el detector usando la amplitud como atajo? |

## Diagnósticos heredados

`check_empty_frac.py`, `check_mag_auc.py` y `check_noise_floor.py` analizan el conjunto
de entrenamiento **anterior** (`data/train_dataset_step_1.0.pkl`, rejilla de
34.56 Msps), que ya no existe. Diagnosticaron un sesgo por fragmentos vacíos que quedó
resuelto al cambiar de rejilla y de generador.

Se conservan como registro de ese análisis, pero **no se ejecutan tal cual**: la ruta
que tienen codificada apunta a un dataset retirado.
