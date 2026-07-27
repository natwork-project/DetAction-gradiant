"""Etapa E3: ¿el modelo entrenado con jamming SINTÉTICO detecta el jamming REAL?

Las 426 anotaciones de jamming del corpus no traen posición en frecuencia, así que no
sirven para evaluar por PRB — pero sí a nivel de señal: "¿detecta jamming en esta
captura?". Este script pasa por el PRBInferencer:

  - positivos: todas las capturas del corpus con anotación de jamming (~301)
  - negativos: SOLO las capturas de 5G limpio del split de validación (sus ids se leen
    del val pkl; las de train el modelo las ha visto y meterlas inflaría el resultado)

Score por captura: máximo de la probabilidad agregada sobre PRBs (agregación temporal
"max"). Reporta AUC a nivel de señal, tasas de detección/falsa alarma al umbral dado, y
desglose por sample_rate del corpus.

Uso (contenedor con GPU recomendado, la inferencia lleva hop con solape 4x):
  python NATWORK/check_real_jamming.py [config] [umbral]
  (por defecto config_lab_synth.yaml y umbral 0.44, el óptimo por F1 de la etapa D)
"""
import os
import sys
import pickle

import numpy as np
import torch
from pymongo import MongoClient
from sklearn.metrics import roc_auc_score

from NATWORK.scripts.src.reAction.infer_prb_jamming import PRBInferencer
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import (
    load_signal_file, _day_from_iso, _parse_float_safe)


def project_path(relative):
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)


EXCLUDE_DAYS = {"2023-03-01"}


def collect_captures(collection):
    """Positivos (jamming real) y candidatos a negativo, con su BW ocupado."""
    projection = {
        "_id": 1,
        "metadata.global.core:sample_rate": 1,
        "metadata.global.core:datatype": 1,
        "metadata.captures": 1,
        "metadata.annotations": 1,
    }
    jam, clean = [], []
    for doc in collection.find({}, projection):
        meta = doc.get("metadata", {})
        g = meta.get("global", {})
        anns = [a for a in (meta.get("annotations") or []) if isinstance(a, dict)]
        caps = meta.get("captures", []) or []
        day = _day_from_iso((caps[0] if caps else {}).get("core:datetime"))
        if day and day in EXCLUDE_DAYS:
            continue
        labels = {str(a.get("core:label", "")).strip().lower() for a in anns}
        sr = _parse_float_safe(g.get("core:sample_rate")) or 1.0

        # BW ocupado: mismo criterio que el generador (anotación 5G; si el ratio es
        # >=0.95 o no hay dato, banda completa)
        bw_hz = None
        for a in anns:
            if str(a.get("core:label", "")).strip().lower() != "5g":
                continue
            detail = a.get("signal:detail", {}) or {}
            bw_hz = _parse_float_safe(detail.get("bandwidth"))
            if bw_hz is None:
                lo = _parse_float_safe(a.get("core:freq_lower_edge"))
                hi = _parse_float_safe(a.get("core:freq_upper_edge"))
                if lo is not None and hi is not None and hi > lo:
                    bw_hz = hi - lo
            if bw_hz is not None:
                break
        if bw_hz is None:
            ratio = 1.0
        else:
            r = bw_hz / sr if sr > 0 else 1.0
            ratio = 1.0 if (r >= 0.95 or r <= 0) else max(0.0, min(1.0, r))

        entry = {"_id": str(doc["_id"]), "datatype": g.get("core:datatype"),
                 "sig_rate": float(sr), "bw_ratio": float(ratio)}
        if "jamming" in labels:
            jam.append(entry)
        elif "5g" in labels:
            clean.append(entry)
    return jam, clean


def main():
    config_rel = sys.argv[1] if len(sys.argv) > 1 else \
        "NATWORK/scripts/src/utils/config/config_lab_synth.yaml"
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.44

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from NATWORK.scripts.src.utils.config import load_config
    config = load_config(config_rel)
    ckpt = os.path.join(project_path(config["results_path"]), "best_model.pth")
    infer = PRBInferencer(
        config_path=project_path(config_rel),
        model_ckpt=ckpt,
        threshold=threshold,
        device=device,
        aggregate="max",
        use_amp=False,
    )
    bw_prb = 12.0 * float(config["scs_hz"])
    n_prb_max = int(config["nfft"]) // int(config["fragment_size"])

    # Negativos honestos: solo las señales limpias del split de VAL
    step = config["step"]
    with open(os.path.join(project_path(config["data_path"]),
                           f"val_dataset_step_{step}.pkl"), "rb") as f:
        val_ids = {it["id"] for it in pickle.load(f)}
    print(f"🧪 {len(val_ids)} capturas limpias de val como negativos | umbral={threshold}")

    collection = MongoClient("mongodb://mongo:27017")["signaldb"]["sigmf"]
    jam, clean_all = collect_captures(collection)
    clean = [e for e in clean_all if e["_id"] in val_ids]
    print(f"📡 {len(jam)} capturas con jamming real | {len(clean)} limpias de val")

    # Dos agregaciones temporales en paralelo (mismo forward): "max" detecta jamming
    # intermitente pero una sola ventana mala contamina la captura; "mean" es robusta.
    # Compararlas mide cuánto margen de robustez hay.
    s_max, s_mean, labels, rates, fracs = [], [], [], [], []
    todo = [(e, 1) for e in jam] + [(e, 0) for e in clean]
    for i, (e, y) in enumerate(todo, 1):
        try:
            raw = load_signal_file(f"/data/db/{e['_id']}.sigmf-data", datatype=e["datatype"])
            if raw is None or len(raw) == 0:
                print(f"⚠️ {e['_id']}: no cargada, se salta")
                continue
            raw = raw[:20_000_000]
            n_prb_use = max(1, min(int(round(e["bw_ratio"] * e["sig_rate"] / bw_prb)), n_prb_max))
            infer.occupied_bw_hz = n_prb_use * bw_prb
            x = infer._resample_if_needed(raw, e["sig_rate"])
            prbs = infer._preprocess_to_prbs(x)
            if infer.norm_fragments:
                prbs = infer._normalize_prbs(prbs)
            probs_tn = infer._forward_probs(prbs)  # (T, N_prb)
            s_max.append(float(probs_tn.max()))
            s_mean.append(float(probs_tn.mean(axis=0).max()))
            fracs.append(float((probs_tn.max(axis=0) >= threshold).mean()))
            labels.append(y)
            rates.append(e["sig_rate"])
            if i % 25 == 0 or i == len(todo):
                print(f"  [{i}/{len(todo)}] id={e['_id'][:10]} clase={y} T={probs_tn.shape[0]} "
                      f"max={s_max[-1]:.3f} mean={s_mean[-1]:.3f} %PRBs={100 * fracs[-1]:.0f}%")
        except Exception as ex:
            print(f"❌ {e['_id']}: {ex}")

    labels = np.array(labels); rates = np.array(rates)
    if len(set(labels)) < 2:
        print("❌ No hay ambas clases evaluadas; no se puede calcular AUC")
        return

    for tag, scores in (("agregación MAX", np.array(s_max)),
                        ("agregación MEAN", np.array(s_mean))):
        print(f"\n=== RESULTADO a nivel de señal — {tag} ===")
        print(f"AUC: {roc_auc_score(labels, scores):.3f}")
        det = scores[labels == 1] >= threshold
        fa = scores[labels == 0] >= threshold
        print(f"Detección jamming real : {det.sum()}/{det.size} ({100 * det.mean():.1f}%)")
        print(f"Falsas alarmas en limpio: {fa.sum()}/{fa.size} ({100 * fa.mean():.1f}%)")
        for name, m in (("jamming", labels == 1), ("limpio", labels == 0)):
            s = scores[m]
            print(f"  score {name:<8} p10={np.percentile(s, 10):.3f} "
                  f"mediana={np.median(s):.3f} p90={np.percentile(s, 90):.3f}")

    scores = np.array(s_max)
    print(f"\nDesglose de detección por sample_rate (jamming, MAX):")
    for r in sorted(set(rates[labels == 1])):
        m = (labels == 1) & (rates == r)
        d = scores[m] >= threshold
        print(f"  {r / 1e6:5.1f} Msps: {d.sum()}/{d.size} ({100 * d.mean():.0f}%)")


if __name__ == "__main__":
    main()
