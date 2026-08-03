#!/bin/bash
#ejecuta inferencia usando el modelo sobre una señal de la base de datos, y devuelve el array de PRBs con flags y también probabilidades (por si se quieren usar)
#por defecto guarda resultados en donde indica config.yaml, campo "results_path"
docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -v /data/slise-db/mongodb/data/db:/data/db \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python /app/NATWORK/scripts/src/reAction/infer_prb_jamming.py \
             --config NATWORK/scripts/src/utils/config/config.yaml \
             --ckpt /app/NATWORK/scripts/results/AUC_099_accuracy_097_step_07.pth \
             --stats-json /app/NATWORK/scripts/results/mean_var_step_0.7.json \
             --iq-path /data/db/661907d48f868bf75ba80a41.sigmf-data \
             --datatype int16 \
             --sr 40000000 \
             --aggregate max"
