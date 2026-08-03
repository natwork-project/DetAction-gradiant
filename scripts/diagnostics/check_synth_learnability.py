"""¿Cuánta señal aprendible hay en el dataset sintético, y de qué tipo?

El entrenamiento de la etapa D se quedó en AUC ~0.6 con salidas casi constantes.
Hipótesis: la etiqueta de cada PRB se define por potencia RELATIVA a la mediana de su
ventana, pero el modelo solo ve el fragmento aislado — el criterio que define la
etiqueta no es computable desde la entrada.

Este script lo comprueba con tres detectores triviales sobre los .pkl ya generados:
  1. potencia absoluta del fragmento      -> lo que el modelo puede ver hoy
  2. potencia relativa a la mediana de su ventana -> lo que vería con contexto
  3. pico espectral (max/mediana de |bin|) -> forma, debería cazar tonos y sweep

Si (2) >> (1), la hipótesis se confirma y el arreglo es normalizar cada fragmento por
la potencia mediana de su ventana en el generador (y lo mismo en inferencia).

La ventana se reconstruye del orden del .pkl: mismo id y prb estrictamente creciente.
"""
import os
import pickle
import numpy as np
from sklearn.metrics import roc_auc_score


def project_path(relative):
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)


def load(split):
    path = project_path(f"NATWORK/data_lab_synth/{split}_dataset_step_1.0.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def window_groups(items):
    """Agrupa fragmentos consecutivos del mismo id con prb creciente = una ventana."""
    groups, cur = [], []
    for it in items:
        if cur and (it["id"] != cur[-1]["id"] or it["prb"] <= cur[-1]["prb"]):
            groups.append(cur)
            cur = []
        cur.append(it)
    if cur:
        groups.append(cur)
    return groups


def analyze(split):
    items = load(split)
    power = np.array([float(np.mean(it["signal"][0] ** 2 + it["signal"][1] ** 2))
                      for it in items])
    mag = [np.sqrt(it["signal"][0] ** 2 + it["signal"][1] ** 2) for it in items]
    peak = np.array([float(m.max() / (np.median(m) + 1e-12)) for m in mag])
    labels = np.array([it["label"] for it in items])
    waveforms = np.array([it.get("waveform", "") for it in items])

    rel = np.empty_like(power)
    i = 0
    for g in window_groups(items):
        idx = slice(i, i + len(g))
        med = np.median(power[idx])
        rel[idx] = power[idx] / (med + 1e-12)
        i += len(g)

    def auc(score, mask_pos):
        m = mask_pos | (labels == 0)
        if len(set(labels[m])) < 2:
            return float("nan")
        return roc_auc_score(labels[m], score[m])

    print(f"\n=== {split} ({len(items)} frags, {int((labels == 1).sum())} jamming) ===")
    print(f"{'detector':<22} {'AUC global':>10}", end="")
    wfs = sorted({w for w in waveforms[labels == 1]})
    for w in wfs:
        print(f" {w:>9}", end="")
    print()
    for name, score in (("potencia absoluta", power),
                        ("potencia rel. ventana", rel),
                        ("pico espectral", peak)):
        print(f"{name:<22} {auc(score, labels == 1):>10.3f}", end="")
        for w in wfs:
            print(f" {auc(score, (labels == 1) & (waveforms == w)):>9.3f}", end="")
        print()


if __name__ == "__main__":
    for split in ("val", "train"):
        analyze(split)
