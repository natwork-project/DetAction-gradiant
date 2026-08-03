"""¿Qué dicen los metadatos de las capturas con jamming que el modelo no detecta?

La evaluación E3 salió bimodal: las capturas a 42 Msps (jamming en solitario) arden
enteras y las de 20 Msps (mezclas 5G+jamming, 204 de 301) están casi mudas. Antes de
tocar el modelo, mirar lo que el corpus sabe de sí mismo:

  - core:sample_start / core:sample_count de las anotaciones de jamming: si el jammer
    ocupa solo un SEGMENTO temporal de la captura, puntuar la captura entera lo diluye
    y la evaluación (y cualquier fine-tuning futuro) debe restringirse al segmento.
  - core:comment / core:description: el corpus etiquetaba los tipos con comentarios
    ("real 5G signal mixed with jamming", etc.) que pueden nombrar tipo y potencia.

Solo Mongo + tamaño de fichero; ni GPU ni modelo.
"""
import os
from collections import Counter, defaultdict

import numpy as np
from pymongo import MongoClient

from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import (
    _day_from_iso, _parse_float_safe)

BYTES_PER_SAMPLE = {"cf32": 8, "cf32_le": 8, "cf32le": 8,
                    "cf64": 16, "cf64_le": 16, "int16": 4, "i16": 4}
EXCLUDE_DAYS = {"2023-03-01"}


def main():
    col = MongoClient("mongodb://mongo:27017")["signaldb"]["sigmf"]
    projection = {"_id": 1, "metadata.global": 1, "metadata.captures": 1,
                  "metadata.annotations": 1}

    by_rate = defaultdict(lambda: {"n": 0, "coverage": [], "comments": Counter(),
                                   "n_ann": [], "with_span": 0})
    for doc in col.find({}, projection):
        meta = doc.get("metadata", {})
        g = meta.get("global", {})
        anns = [a for a in (meta.get("annotations") or []) if isinstance(a, dict)]
        caps = meta.get("captures", []) or []
        day = _day_from_iso((caps[0] if caps else {}).get("core:datetime"))
        if day and day in EXCLUDE_DAYS:
            continue
        jam_anns = [a for a in anns
                    if str(a.get("core:label", "")).strip().lower() == "jamming"]
        if not jam_anns:
            continue

        sr = _parse_float_safe(g.get("core:sample_rate")) or 0.0
        dt = str(g.get("core:datatype", "")).lower()
        path = f"/data/db/{doc['_id']}.sigmf-data"
        total_samples = None
        if os.path.isfile(path) and dt in BYTES_PER_SAMPLE:
            total_samples = os.path.getsize(path) // BYTES_PER_SAMPLE[dt]

        grp = by_rate[sr]
        grp["n"] += 1
        grp["n_ann"].append(len(jam_anns))

        # Cobertura temporal del jamming según las anotaciones
        spans = 0
        covered = 0.0
        for a in jam_anns:
            start = _parse_float_safe(a.get("core:sample_start"))
            count = _parse_float_safe(a.get("core:sample_count"))
            if start is not None and count is not None and count > 0:
                spans += 1
                covered += count
            for key in ("core:comment", "core:description"):
                c = str(a.get(key, "") or "").strip()
                if c:
                    grp["comments"][c[:90]] += 1
        if spans:
            grp["with_span"] += 1
            if total_samples:
                grp["coverage"].append(min(1.0, covered / total_samples))

        # Comentarios a nivel global de la captura
        c = str(g.get("core:description", "") or "").strip()
        if c:
            grp["comments"]["[global] " + c[:80]] += 1

    for sr in sorted(by_rate):
        grp = by_rate[sr]
        print(f"\n=== {sr / 1e6:.1f} Msps — {grp['n']} capturas con jamming ===")
        print(f"  anotaciones de jamming por captura: mediana {np.median(grp['n_ann']):.0f} "
              f"(max {max(grp['n_ann'])})")
        print(f"  con sample_start/count válidos: {grp['with_span']}/{grp['n']}")
        if grp["coverage"]:
            cov = np.array(grp["coverage"])
            print(f"  fracción de la captura cubierta por jamming: "
                  f"p10={np.percentile(cov, 10):.2f} mediana={np.median(cov):.2f} "
                  f"p90={np.percentile(cov, 90):.2f}")
        print(f"  comentarios más frecuentes:")
        for c, n in grp["comments"].most_common(8):
            print(f"    {n:>4} x  {c}")


if __name__ == "__main__":
    main()
