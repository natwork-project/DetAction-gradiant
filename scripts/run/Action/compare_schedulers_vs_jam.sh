#script para comparar schedulers frente a jamming e imprimir plots
docker run --rm -it --name jpose_natwork \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && export PYTHONPATH=/app && poetry run python /app/NATWORK/scripts/src/Action/compare_schedulers_vs_jam.py"
