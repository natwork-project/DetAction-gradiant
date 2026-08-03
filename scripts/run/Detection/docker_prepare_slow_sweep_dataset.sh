#!/bin/bash

#script que genera ejemplos sinteticos de jamming "sweep lento" (periodo ~0.3-2s, a
#diferencia del unico sweep real en la BDD que es de periodo 10us) y los fusiona en
#train/val_dataset_step_{step}.pkl. Necesitas tener antes generado el dataset real con
#docker_prepare_dataset_from_mongo.sh (lee /data, no toca Mongo directamente).
#Ajusta --n-train/--n-val si quieres mas o menos fragmentos sinteticos.

docker run --rm -it --name jpose_natwork \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python /app/NATWORK/scripts/src/utils/prepare_dataset_slow_sweep.py \
             --n-train 30 --n-val 8"
