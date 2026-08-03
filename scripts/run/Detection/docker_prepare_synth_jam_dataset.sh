#!/bin/bash

#Etapa C: genera el dataset de entrenamiento sumando jamming sintético (los seis waveforms
#del testbed) sobre las capturas de 5G limpio del corpus, con etiquetas por PRB medidas.
#Escribe en data_lab_synth/ y results_lab_synth/ (no pisa el corpus ni data_lab).
docker run --rm -it --name jsuarez_natwork_synth \
  --network mongodb_network \
  -v /home/jsuarez/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -v /data/slise-db/mongodb/data/db:/data/db \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python /app/NATWORK/scripts/src/utils/prepare_dataset_synth_jam.py \
             NATWORK/scripts/src/utils/config/config_lab_synth.yaml"
