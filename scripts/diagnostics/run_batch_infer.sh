#!/bin/bash
# Inferencia en lote sobre las capturas del laboratorio (12 ficheros, un solo contenedor).
# Uso:  bash run_batch_infer.sh
set -u

REPO=/home/jsuarez/COM-NATWORK-PR-01531-DetAction
IMAGE=harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps
CAPDIR=NATWORK/lab_captures/trim3s
OUTDIR=NATWORK/report_infer

read -r -d '' INNER <<'INNER_EOF'
cd /app
export PYTHONPATH=/app
mkdir -p NATWORK/report_infer
shopt -s nullglob
files=(NATWORK/lab_captures/trim3s/*_3s.cfile)
if [ ${#files[@]} -eq 0 ]; then
  echo "ERROR: no se encontraron capturas en NATWORK/lab_captures/trim3s/"
  exit 1
fi
echo "Capturas encontradas: ${#files[@]}"
for f in "${files[@]}"; do
  tag=$(basename "$f" _3s.cfile)
  echo ""
  echo "=========================================================="
  echo "  $tag"
  echo "=========================================================="
  poetry run python NATWORK/scripts/src/reAction/infer_prb_jamming.py \
    --config NATWORK/scripts/src/utils/config/config_lab_synth.yaml \
    --ckpt NATWORK/scripts/results_lab_synth/best_model.pth \
    --iq-path "$f" \
    --datatype cf32 \
    --sr 20e6 \
    --aggregate kofn \
    --threshold 0.44 \
    --out-dir NATWORK/report_infer \
    --tag "$tag"
done
echo ""
echo "=========================================================="
echo "Terminado. Resultados en NATWORK/report_infer/"
ls -1 NATWORK/report_infer/ | head -50
INNER_EOF

docker run --rm --gpus all -v "$REPO":/app/NATWORK "$IMAGE" bash -c "$INNER"
