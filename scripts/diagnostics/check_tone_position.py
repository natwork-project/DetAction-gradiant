"""Test de la hipótesis de sensibilidad a la posición de la cabeza densa.

El desglose por waveform dio: const 0.98 (tono SIEMPRE en el centro del bloque),
sine 0.76 y 2tone 0.49 (tonos en posición aleatoria). Los tres son picos espectrales;
solo difiere dónde caen. Hipótesis: la cabeza densa (use_conv_head: false) aprende
pesos por posición y no generaliza a picos en bins que no vio.

Experimento: rotar circularmente cada fragmento para llevar su bin de máxima magnitud
al centro (posición canónica) y volver a evaluar el MISMO checkpoint. La rotación se
aplica a positivos y negativos por igual (transformación honesta, no usa la etiqueta).
Si el AUC de sine/2tone sube fuerte con el modelo sin reentrenar, la posición es la
causa y el arreglo es una cabeza invariante a posición (use_conv_head: true) o
aumento de datos con desplazamientos.

⚠️ Ejecutar ANTES de regenerar el dataset: usa el val y el checkpoint actuales.
"""
import os
import sys
import pickle

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning


def project_path(relative):
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)


def center_peak(sig):
    """Rota (2, N) circularmente para que el bin de máxima magnitud quede en N//2."""
    mag = sig[0] ** 2 + sig[1] ** 2
    shift = sig.shape[1] // 2 - int(np.argmax(mag))
    return np.roll(sig, shift, axis=1)


def main():
    config_rel = sys.argv[1] if len(sys.argv) > 1 else \
        "NATWORK/scripts/src/utils/config/config_lab_synth.yaml"
    config = load_config(config_rel)
    ckpt = os.path.join(project_path(config["results_path"]), "best_model.pth")
    step = config["step"]
    with open(os.path.join(project_path(config["data_path"]),
                           f"val_dataset_step_{step}.pkl"), "rb") as f:
        items = pickle.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN_4l_stride_2d_fft_finetuning(
        input_samples=int(config["fragment_size"]),
        n_classes=config["n_classes"],
        params=config["model_params"],
        is_complex=config.get("is_complex", True),
        use_conv_head=config["use_conv_head"],
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    labels = np.array([it["label"] for it in items])
    waveforms = np.array([it.get("waveform", "") for it in items])

    def forward_all(frags):
        x = np.stack(frags).astype(np.float32)[:, None, :, :]
        probs = np.empty(len(frags), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(frags), 512):
                batch = torch.from_numpy(x[i:i + 512]).to(device)
                probs[i:i + 512] = torch.softmax(model(batch), 1)[:, 1].cpu().numpy()
        return probs

    probs_orig = forward_all([it["signal"] for it in items])
    probs_cent = forward_all([center_peak(it["signal"]) for it in items])

    def auc(probs, mask_pos):
        m = mask_pos | (labels == 0)
        return roc_auc_score(labels[m], probs[m])

    print(f"{'waveform':<10} {'AUC original':>13} {'AUC centrado':>13}")
    for w in ("const", "sine", "2tone", "sweep", "gaussian", "uniform"):
        m = (labels == 1) & (waveforms == w)
        if not m.any():
            continue
        print(f"{w:<10} {auc(probs_orig, m):>13.3f} {auc(probs_cent, m):>13.3f}")


if __name__ == "__main__":
    main()
