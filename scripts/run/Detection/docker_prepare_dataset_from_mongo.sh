#!/bin/bash

#script que genera el dataset para la CNN, a partir de señales de la base de datos que se han postprocesado (descartado algunas, resampleando, cortando las partes de ruido en 
#las de jamming, obteniendo los fragmentos de tamaño 8192 y normalizando dichos fragmentos una vez obtenidos todos)
docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -v /data/slise-db/mongodb/data/db:/data/db \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python /app/NATWORK/scripts/src/utils/prepare_dataset_from_mongo.py"
