import numpy as np
import torch
from collections import Counter
from sklearn.metrics import f1_score, precision_recall_curve

def best_threshold_by_f1(probs, labels, granularity=101):
    """
    Devuelve (t_opt, f1_opt) maximizando F1 en validación.
    probs: array de probabilidades de clase 1
    labels: array de etiquetas {0,1}
    """
    thresholds = np.linspace(0.0, 1.0, granularity)
    y = np.asarray(labels)
    p = np.asarray(probs)
    f1s = []
    for t in thresholds:
        preds = (p > t).astype(int)
        f1s.append(f1_score(y, preds))
    i = int(np.argmax(f1s))
    return float(thresholds[i]), float(f1s[i])

def get_class_weights(train_dataset, device):
    # Extrae etiquetas del train_dataset
    try:
        # si tu dataset guarda una lista interna
        train_labels = [item["label"] for item in train_dataset.data]
    except AttributeError:
        # si no, recórrelo una vez
        train_labels = [train_dataset[i]["label"] for i in range(len(train_dataset))]

    counts = Counter(train_labels)  # p.ej. {0: 69481, 1: 114108}
    n0, n1 = counts[0], counts[1]
    total = n0 + n1

    # Pesos inversos de frecuencia (normalizados para que promedien 1, opcional)
    w0 = total / (2.0 * n0)
    w1 = total / (2.0 * n1)

    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)
    return class_weights

