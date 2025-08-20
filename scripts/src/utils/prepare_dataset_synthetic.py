import os
import random
import numpy as np
import pickle
from typing import List
from scipy.signal import chirp
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrum, plot_spectrogram
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import normalize_signal, resample_full_signal, fft_and_fragment
# 🛠 Utilidad para resolver rutas relativas
def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

# 🔄 Normalización de señal compleja a rango [-1, 1]
'''def normalize_signal(signal: np.ndarray) -> np.ndarray:
    real = np.real(signal)
    imag = np.imag(signal)

    norm_real = 2 * (real - real.min()) / (real.max() - real.min()) - 1 if real.max() != real.min() else real
    norm_imag = 2 * (imag - imag.min()) / (imag.max() - imag.min()) - 1 if imag.max() != imag.min() else imag
    return (norm_real + 1j * norm_imag).astype(np.complex64)
'''

# 🎯 Generador de chirps sintéticos para clase "jamming"
def generate_chirp(fs: float, duration: float, f_center: float, bw: float, shape: str = "linear", snr_db: float = 20) -> np.ndarray:
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    f_start = f_center - bw / 2
    f_end = f_center + bw / 2

    if shape == "linear":
        signal = chirp(t, f_start, t[-1], f_end, method='linear', complex = True)
    elif shape == "quadratic":
        signal = chirp(t, f_start, t[-1], f_end, method='quadratic', complex = True)
    elif shape == "logarithmic":
        signal = chirp(t, f_start, t[-1], f_end, method='logarithmic', complex = True)
    else:
        raise ValueError(f"Forma de barrido no soportada: {shape}")

    # Convertir a señal compleja (solo fase I/Q artificial)
    #signal_complex = signal * np.exp(1j * 2 * np.pi * f_center * t)

    # Añadir ruido según SNR
    signal_power = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power / 2) * (np.random.randn(len(t)) + 1j * np.random.randn(len(t)))

    return signal + noise

# 📶 Generador de ruido blanco complejo para clase "5G"
def generate_white_noise(fs: float, duration: float, power: float = 1.0) -> np.ndarray:
    num_samples = int(fs * duration)
    noise = np.sqrt(power / 2) * (np.random.randn(num_samples) + 1j * np.random.randn(num_samples))
    return noise

# 🔎 Fragmentación de señal en espectro (2 canales: real e imaginario)
'''def fft_and_fragment(signal: np.ndarray, fragment_size: int) -> List[np.ndarray]:
    signal_fft = np.fft.fft(signal)
    real_imag = np.stack([np.real(signal_fft), np.imag(signal_fft)], axis=0).astype(np.float32)
    return [real_imag[:, i:i + fragment_size] for i in range(0, real_imag.shape[1] - fragment_size + 1, fragment_size)]
'''
# 🧠 Generador principal del dataset sintético
def prepare_synthetic_dataset(config: dict, class_labels: List[str], train_split: float = 0.8):
    fs = config.get("sample_rate", 40e6)
    num_signals_per_class = config["num_signals_per_class"]
    signal_length = config["input_samples"] * config["fragments_per_signal"]
    fragment_size = config["input_samples"]
    duration = signal_length / fs
    output_path = project_path(config["data_path"])

    os.makedirs(output_path, exist_ok=True)
    #SEED
    random.seed(42)

    train_set, val_set = [], []
    label_to_id = {label: i for i, label in enumerate(class_labels)}

    for label in class_labels:
        for i in range(num_signals_per_class):
            # ⚙️ Generar señal según clase
            if label == "jamming":
                raw = generate_chirp(20e6, duration, f_center=0, bw=10e6, shape="linear", snr_db=80)
                signal = resample_full_signal(raw, 20e6, fs)
            elif label == "Noise":
                raw = generate_white_noise(20e6, duration, power=1.0)
                signal = resample_full_signal(raw, 20e6, fs)
            else:
                raise ValueError(f"Clase desconocida: {label}")

            if config.get("generate_spectrograms", False):
                plot_spectrum(raw, 20e6, f"Sintético - {label} - Original", f"{label}_{i}", config["images_path"]+"/Synthetic")
                plot_spectrum(signal, fs, f"Sintético - {label} - Resampled", f"{label}_{i}", config["images_path"]+"/Synthetic")
                #plot_spectrogram(signal, fs, f"Sintético - {label} - Resampled", f"{label}_{i}", config["images_path"]+"/Synthetic")

            norm = normalize_signal(signal)
            fragments = fft_and_fragment(norm, fragment_size)

            if not fragments:
                print(f"⚠️ Sin fragmentos para {label}_{i}")
                continue

            target_set = train_set if i < int(num_signals_per_class * train_split) else val_set

            for frag in fragments:
                target_set.append({
                    "id": f"{label}_{i}",
                    "signal": frag,
                    "label": label_to_id[label]
                })

            if config.get("generate_spectrograms", False):
                for idx, frag in enumerate(fragments):
                    recon = np.fft.ifft(frag[0] + 1j * frag[1])
                    #plot_spectrum(recon, fs/len(fragments), f"Sintético - {label} Fragmento", f"{label}_{i}", config["images_path"]+"/Synthetic", fragment_idx=idx)
                    #plot_spectrogram(recon, fs/len(fragments), f"Sintético - {label} Fragmento", f"{label}_{i}", config["images_path"]+"/Synthetic", fragment_idx=idx)

    with open(os.path.join(output_path, f"synt_train_dataset_{num_signals_per_class}_per_class.pkl"), "wb") as f:
        pickle.dump(train_set, f)
    with open(os.path.join(output_path, f"synt_val_dataset_{num_signals_per_class}_per_class.pkl"), "wb") as f:
        pickle.dump(val_set, f)

    print(f"✅ Guardados {len(train_set)} fragmentos de entrenamiento y {len(val_set)} de validación en '{output_path}'")

# 🚀 Punto de entrada del script
if __name__ == "__main__":
    config = load_config("NATWORK/scripts/src/utils/config/config.yaml")
    prepare_synthetic_dataset(config, class_labels=["Noise", "jamming"])
