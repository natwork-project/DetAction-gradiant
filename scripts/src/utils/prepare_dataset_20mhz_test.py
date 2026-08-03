import os
import time
from contextlib import redirect_stdout

import NATWORK.scripts.src.utils.prepare_dataset_from_mongo as pdm

_original_collect_candidates = pdm.collect_candidates


def filtered_collect_candidates(collection, class_labels, exclude_days=None, filter_combined=False):
    by_label = _original_collect_candidates(
        collection, class_labels, exclude_days=exclude_days, filter_combined=filter_combined
    )
    filtered = {}
    for label, entries in by_label.items():
        kept = [e for e in entries if abs(e["sig_rate"] - 20_000_000.0) < 1.0]
        print(f"[filtro 20MHz] {label}: {len(entries)} candidatos totales -> {len(kept)} tras filtrar a sig_rate=20MHz")
        filtered[label] = kept
    return filtered


# Sustituimos la función que usa prepare_fragment_dataset por la version filtrada
pdm.collect_candidates = filtered_collect_candidates


if __name__ == "__main__":
    config = pdm.load_config("NATWORK/scripts/src/utils/config/config.yaml")
    pdm.config = config  # bug preexistente: collect_candidates() referencia el global del modulo, no un parametro
    step = config["step"]
    log_path = os.path.join(
        pdm.project_path(config["results_path"]), f"generate_dataset_step_{step}_20mhz_test.log"
    )
    print(f"\nArchivo de log guardado en: {log_path}")
    start_time = time.time()
    with open(log_path, "w") as f:
        with redirect_stdout(f):
            pdm.prepare_fragment_dataset(config, class_labels=["5G", "jamming"])
            duration = time.time() - start_time
            print(f"\nTiempo total de ejecucion: {duration:.2f} segundos")
    print("Listo. Revisa el log en:", log_path)
