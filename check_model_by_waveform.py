"""¿Dónde falla el modelo de la etapa D? AUC por waveform y por tramo de JSR.

El entrenamiento con norm_window_relative subió el AUC global de 0.63 a 0.83 pero con
sobreajuste temprano (mejor época = 3). Antes de tocar dataset o hiperparámetros, esto
desglosa el AUC del checkpoint sobre el val sintético usando los metadatos que el
generador guarda en cada fragmento (waveform, jsr_db):

  - Si tonos/sweep ~1.0 y el ruido a JSR bajo hunde la media: el modelo está cerca del
    techo de información; se decide si ese tramo importa operativamente (etapa E).
  - Si los tonos tampoco están ~1.0: el modelo no exprime la forma espectral y hay
    margen con más datos/regularización.

Uso (dentro del contenedor):
  python NATWORK/check_model_by_waveform.py [config] [checkpoint]
  (por defecto config_lab_synth.yaml y results_lab_synth/best_model.pth)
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


def main():
    config_rel = sys.argv[1] if len(sys.argv) > 1 else \
        "NATWORK/scripts/src/utils/config/config_lab_synth.yaml"
    config = load_config(config_rel)
    ckpt = sys.argv[2] if len(sys.argv) > 2 else \
        os.path.join(project_path(config["results_path"]), "best_model.pth")
    step = config["step"]
    val_path = os.path.join(project_path(config["data_path"]), f"val_dataset_step_{step}.pkl")

    with open(val_path, "rb") as f:
        items = pickle.load(f)
    print(f"📦 {len(items)} fragmentos de val | checkpoint: {ckpt}")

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

    x = np.stack([it["signal"] for it in items]).astype(np.float32)[:, None, :, :]
    labels = np.array([it["label"] for it in items])
    waveforms = np.array([it.get("waveform", "") for it in items])
    jsr = np.array([it.get("jsr_db") if it.get("jsr_db") is not None else np.nan
                    for it in items], dtype=np.float64)

    probs = np.empty(len(items), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(items), 512):
            batch = torch.from_numpy(x[i:i + 512]).to(device)
            probs[i:i + 512] = torch.softmax(model(batch), 1)[:, 1].cpu().numpy()

    def auc(mask_pos):
        m = mask_pos | (labels == 0)
        if len(set(labels[m])) < 2:
            return float("nan")
        return roc_auc_score(labels[m], probs[m])

    print(f"\nAUC global: {auc(labels == 1):.3f}\n")
    print(f"{'waveform':<10} {'frags':>6} {'AUC':>7}")
    for w in sorted(set(waveforms[labels == 1])):
        m = (labels == 1) & (waveforms == w)
        print(f"{w:<10} {int(m.sum()):>6} {auc(m):>7.3f}")

    print(f"\n{'tramo JSR':<12} {'frags':>6} {'AUC':>7}   (solo gaussian/uniform)")
    noise = (labels == 1) & np.isin(waveforms, ["gaussian", "uniform"])
    for lo, hi in ((-5, 0), (0, 5), (5, 10), (10, 20)):
        m = noise & (jsr >= lo) & (jsr < hi)
        print(f"[{lo:>3},{hi:>3}) dB {int(m.sum()):>6} {auc(m):>7.3f}")


if __name__ == "__main__":
    main()
