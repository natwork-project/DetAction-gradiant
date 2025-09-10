import os
import random
import numpy as np
import pickle
from typing import List, Dict
from scipy.signal import chirp
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrum, plot_spectrogram
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import (
    normalize_signal,
    resample_full_signal,
    fft_and_fragment,
)

# 🛠 Utilidad para resolver rutas relativas
def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

# 🎯 Generador de chirps sintéticos para clase "jamming"
def generate_chirp(
    fs: float,
    duration: float,
    f_center: float,
    bw: float,
    shape: str = "linear",
    snr_db: float = 20,
) -> np.ndarray:
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    f_start = f_center - bw / 2
    f_end = f_center + bw / 2

    if shape == "linear":
        sig = chirp(t, f_start, t[-1], f_end, method="linear", complex=True)
    elif shape == "quadratic":
        sig = chirp(t, f_start, t[-1], f_end, method="quadratic", complex=True)
    elif shape == "logarithmic":
        sig = chirp(t, f_start, t[-1], f_end, method="logarithmic", complex=True)
    else:
        raise ValueError(f"Forma de barrido no soportada: {shape}")

    # Añadir ruido según SNR
    signal_power = np.mean(np.abs(sig) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(len(t)) + 1j * np.random.randn(len(t))
    )
    return sig + noise

# 📶 Generador de ruido blanco complejo para clase "5G"
def generate_white_noise(fs: float, duration: float, power: float = 1.0) -> np.ndarray:
    num_samples = int(fs * duration)
    noise = np.sqrt(power / 2) * (
        np.random.randn(num_samples) + 1j * np.random.randn(num_samples)
    )
    return noise

# 🧠 Generador principal del dataset sintético
def prepare_synthetic_dataset(
    config: dict,
    train_split: float = 0.8,
    fragment_size: int | None = None,
    fragments_per_signal: int = 4,   # <- ya no viene del YAML
    seed: int = 42,
):
    """
    Lee config["num_signals_per_class_by_label"] (dict etiqueta->número),
    genera señales por clase, las normaliza, fragmenta en FFT y guarda
    dos ficheros .pkl (train y val) con fragmentos.
    """
    # ---- Parámetros base ----
    fs = float(config.get("sample_rate", 40e6))
    if fragment_size is None:
        fragment_size = int(config["fragment_size"])  # debe existir en YAML

    # Etiquetas y nº de señales por etiqueta
    num_by_label: Dict[str, int] = config["num_signals_per_class_by_label"]
    class_labels: List[str] = list(num_by_label.keys())

    # Longitud de señal en muestras
    signal_length = fragment_size * fragments_per_signal
    duration = signal_length / fs

    output_path = project_path(config["data_path"])
    os.makedirs(output_path, exist_ok=True)

    # Semillas
    random.seed(seed)
    np.random.seed(seed)

    train_set, val_set = [], []
    label_to_id = {label: i for i, label in enumerate(class_labels)}
    print(f"🗺️ Mapeo etiquetas -> ids: {label_to_id}")

    for label in class_labels:
        n_signals = int(num_by_label[label])

        for i in range(n_signals):
            # ⚙️ Generar señal según clase
            if label.lower() == "jamming":
                # Puedes exponer estos parámetros como config["synthetic"]["jamming"][...]
                raw = generate_chirp(
                    fs=20e6,                 # fs de generación
                    duration=duration,
                    f_center=0.0,
                    bw=10e6,
                    shape="linear",
                    snr_db=30,               # antes ponías 80; 30–40 suele ser razonable
                )
                signal = resample_full_signal(raw, 20e6, fs)  # re-muestreo a fs final
            elif label.lower() in ("5g", "noise"):
                raw = generate_white_noise(fs=20e6, duration=duration, power=1.0)
                signal = resample_full_signal(raw, 20e6, fs)
            else:
                raise ValueError(f"Clase desconocida: {label}")

            # 🖼️ Figuras opcionales
            if config.get("generate_spectrograms", False):
                img_dir = os.path.join(config["images_path"], "Synthetic")
                plot_spectrum(raw, 20e6, f"Sintético - {label} - Original", f"{label}_{i}", img_dir)
                plot_spectrum(signal, fs, f"Sintético - {label} - Resampled", f"{label}_{i}", img_dir)
                # plot_spectrogram(signal, fs, f"Sintético - {label} - Resampled", f"{label}_{i}", img_dir)

            # 🔄 Normalizar y fragmentar en el dominio FFT (2 canales: Re/Im)
            norm = normalize_signal(signal)
            fragments = fft_and_fragment(norm, fragment_size)

            if not fragments:
                print(f"⚠️ Sin fragmentos para {label}_{i}")
                continue

            # 🏷️ Split estratificado por índice (simple y suficiente para sintético)
            target_set = train_set if i < int(n_signals * train_split) else val_set
            for frag in fragments:
                target_set.append(
                    {
                        "id": f"{label}_{i}",
                        "signal": frag,                 # shape esperado por tu dataset actual
                        "label": label_to_id[label],    # entero
                    }
                )

            # Si quieres depurar fragmentos:
            # if config.get("generate_spectrograms", False):
            #     for idx, frag in enumerate(fragments):
            #         recon = np.fft.ifft(frag[0] + 1j * frag[1])
            #         plot_spectrum(
            #             recon,
            #             fs / len(fragments),
            #             f"Sintético - {label} Fragmento",
            #             f"{label}_{i}",
            #             img_dir,
            #             fragment_idx=idx,
            #         )

    with open(os.path.join(output_path, "synt_train_dataset.pkl"), "wb") as f:
        pickle.dump(train_set, f)
    with open(os.path.join(output_path, "synt_val_dataset.pkl"), "wb") as f:
        pickle.dump(val_set, f)

    print(
        f"✅ Guardados {len(train_set)} fragmentos de entrenamiento y {len(val_set)} "
        f"de validación en '{output_path}'"
    )

# 🚀 Punto de entrada del script
if __name__ == "__main__":
    config = load_config("NATWORK/scripts/src/utils/config/config.yaml")
    # Importante: ahora NO sacamos fragments_per_signal de config.yaml
    prepare_synthetic_dataset(
        config,
        train_split=0.8,
        fragment_size=None,       # usa config["fragment_size"]
        fragments_per_signal=4,   # <- lo decides aquí en código
        seed=42,
    )
