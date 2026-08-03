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
import re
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
            comment = ""
            for a in anns:
                if str(a.get("core:label", "")).strip().lower() != "jamming":
                    continue
                comment = str(a.get("core:comment") or a.get("core:description") or "").strip()
                if comment:
                    break
            entry["jam_comment"] = comment
            jam.append(entry)
        elif "5g" in labels:
            clean.append(entry)
    return jam, clean


def parse_jam_family(comment):
    """(familia, ganancia_db) desde el comentario de la anotación.

    El corpus es una escalera de ganancias: "5g + jamming at 15dB of gain/attenuation"
    (XdBatt = atenuado, se registra en negativo), "real 5G signal mixed with jamming
    (chirp) at 7dB of gain", "Lab5g Amarisoft with Jamming Sweep Period 10us".
    """
    c = comment.lower()
    if "sweep period" in c:
        return "sweep_rapido", None
    m = re.search(r"at\s+(\d+)\s*db(att)?\b", c)
    gain = None
    if m:
        gain = -int(m.group(1)) if m.group(2) else int(m.group(1))
    if "(chirp)" in c:
        return "chirp", gain
    if "gain/attenuation" in c:
        return "serie_gain", gain
    return "otro", gain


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

    # Una captura son ~600 fragmentos (T ventanas x N_prb). Con ~5% de FP por fragmento
    # (la tasa del val sintético a umbral 0.44), el MAX sobre 600 dispara seguro en
    # capturas limpias: problema de tasa base, no del modelo. Se puntúa con scores
    # conscientes de eso (percentiles altos, fracción de votos fuertes) y se registra la
    # distribución de prob por fragmento para verificar la fidelidad del camino de
    # inferencia frente al de entrenamiento.
    score_fns = {
        "max": lambda p: float(p.max()),
        "mean_prb_max": lambda p: float(p.mean(axis=0).max()),
        "p95_frags": lambda p: float(np.percentile(p, 95)),
        "frac>=0.9": lambda p: float((p >= 0.9).mean()),
        "frac>=0.99": lambda p: float((p >= 0.99).mean()),
    }
    scores = {k: [] for k in score_fns}
    labels, rates, families = [], [], []
    frag_pool = {0: [], 1: []}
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
            for k, fn in score_fns.items():
                scores[k].append(fn(probs_tn))
            frag_pool[y].append(probs_tn.ravel())
            labels.append(y)
            rates.append(e["sig_rate"])
            families.append(parse_jam_family(e.get("jam_comment", "")) if y == 1 else ("", None))
            if i % 25 == 0 or i == len(todo):
                print(f"  [{i}/{len(todo)}] id={e['_id'][:10]} clase={y} T={probs_tn.shape[0]} "
                      f"max={scores['max'][-1]:.3f} p95={scores['p95_frags'][-1]:.3f} "
                      f"frac0.9={scores['frac>=0.9'][-1]:.3f}")
        except Exception as ex:
            print(f"❌ {e['_id']}: {ex}")

    labels = np.array(labels); rates = np.array(rates)
    if len(set(labels)) < 2:
        print("❌ No hay ambas clases evaluadas; no se puede calcular AUC")
        return

    print(f"\n=== Distribución de prob por FRAGMENTO (fidelidad del camino de inferencia) ===")
    print("En el val sintético, los fragmentos limpios daban ~5% por encima de 0.44.")
    for y, name in ((0, "limpio"), (1, "jamming")):
        p = np.concatenate(frag_pool[y])
        print(f"  {name:<8} n={p.size:>7} p50={np.median(p):.3f} p90={np.percentile(p, 90):.3f} "
              f"p95={np.percentile(p, 95):.3f} p99={np.percentile(p, 99):.3f} "
              f"frac>=0.44: {100 * (p >= 0.44).mean():.1f}%  frac>=0.9: {100 * (p >= 0.9).mean():.1f}%")

    print(f"\n=== AUC a nivel de señal por tipo de score ===")
    for k in score_fns:
        s = np.array(scores[k])
        auc = roc_auc_score(labels, s)
        med_j = np.median(s[labels == 1]); med_c = np.median(s[labels == 0])
        print(f"  {k:<14} AUC={auc:.3f}  mediana jam={med_j:.3f}  mediana limpio={med_c:.3f}")

    # Curva de detección vs ganancia del jammer, al punto operativo de 0 falsas
    # alarmas: umbral = máximo score p95_frags observado en las capturas limpias.
    # Este es el resultado que importa: qué ganancia de jammer se detecta con
    # especificidad total, y dónde está el codo de la curva.
    s = np.array(scores["p95_frags"])
    thr0 = float(s[labels == 0].max()) + 1e-6
    print(f"\n=== Detección por familia/ganancia (umbral p95_frags={thr0:.3f}, "
          f"0 falsas alarmas en {int((labels == 0).sum())} limpias) ===")
    print(f"{'familia':<14} {'gain dB':>8} {'n':>4} {'detectadas':>11} {'mediana p95':>12}")
    jam_idx = [i for i, y in enumerate(labels) if y == 1]
    keys = sorted({families[i] for i in jam_idx},
                  key=lambda fg: (fg[0], fg[1] if fg[1] is not None else -99))
    for fam, gain in keys:
        idx = [i for i in jam_idx if families[i] == (fam, gain)]
        sv = s[idx]
        det = (sv > thr0).sum()
        gtxt = f"{gain:+d}" if gain is not None else "?"
        print(f"{fam:<14} {gtxt:>8} {len(idx):>4} {det:>6}/{len(idx):<4} {np.median(sv):>12.3f}")


if __name__ == "__main__":
    main()
