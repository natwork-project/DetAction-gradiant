#script para borrar resultados de simulaciones cuando se acumulan muchos
TARGET="/home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction/scripts/results"
docker run --rm -v "$TARGET":/results alpine \
  sh -lc 'cd /results && ls -ld EDA_* && rm -rf EDA_*'
