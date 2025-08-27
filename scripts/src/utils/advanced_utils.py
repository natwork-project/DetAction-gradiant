import numpy as np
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
