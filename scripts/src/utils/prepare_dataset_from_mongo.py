import time
import sys
from contextlib import redirect_stdout
import os
import random
import numpy as np
import pickle
from pymongo import MongoClient
from fractions import Fraction
from scipy.signal import resample_poly
from typing import List
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrogram
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrum
from NATWORK.scripts.src.utils.mongo_utils import print_comments_by_label


def project_path(relative: str) -> str:
    """Devuelve una ruta completa a partir de PROJECT_ROOT o '.'."""
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Normaliza la señal compleja a [-1, 1] en parte real e imaginaria."""
    real = np.real(signal)
    imag = np.imag(signal)

    if real.max() == real.min() or imag.max() == imag.min():
        print(f"⚠️ Dominio nulo en señal: real [{real.min()}, {real.max()}], imag [{imag.min()}, {imag.max()}]")

    norm_real = 2 * (real - real.min()) / (real.max() - real.min()) - 1
    norm_imag = 2 * (imag - imag.min()) / (imag.max() - imag.min()) - 1
    return (norm_real + 1j * norm_imag).astype(np.complex64)


def normalize_frag(frag, μr, σr, μi, σi):
    real = (frag[0] - μr) / (σr + 1e-6)
    imag = (frag[1] - μi) / (σi + 1e-6)
    return np.stack([real, imag], axis=0).astype(np.float32)


def load_signal_file(path: str, datatype: str) -> np.ndarray:
    print(f"Datatype: {datatype}")
    try:
        if datatype in ["cf32", "cf32_le", "cf32le"]:
            # Forzamos complex64
            return np.fromfile(path, dtype=np.complex64).astype(np.complex64)
        elif datatype in ["cf64", "cf64_le"]:
            # Bajamos de complex128 a complex64
            return np.fromfile(path, dtype=np.complex128).astype(np.complex64)
        elif datatype in ["int16", "i16"]:
            raw = np.fromfile(path, dtype=np.int16)
            return (raw[::2] + 1j * raw[1::2]).astype(np.complex64)
        else:
            print(f"❌ Tipo de dato no soportado: {datatype}")
            return None
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        return None


def resample_full_signal(raw: np.ndarray, sig_rate: float, target_rate: float) -> np.ndarray:
    """
    Remuestrea toda la señal y recorta o rellena hasta longitud deseada.

    Args:
        raw (np.ndarray): Señal original en dominio del tiempo.
        sig_rate (float): Frecuencia de muestreo original.
        target_rate (float): Frecuencia de muestreo objetivo.
        output_length (int): Longitud deseada tras remuestreo.

    Returns:
        np.ndarray: Señal remuestreada y recortada/padded a `output_length`.
    """
    resample_ratio = target_rate / sig_rate
    fraction = Fraction(resample_ratio).limit_denominator()
    resampled = resample_poly(raw, up=fraction.numerator, down=fraction.denominator)

    '''
    # Ajustar longitud al tamaño esperado
    if len(resampled) >= output_length:
        return resampled[:output_length]
    else:
        # Rellenar con ceros si falta
        padded = np.zeros(output_length, dtype=raw.dtype)
        padded[:len(resampled)] = resampled
        return padded
    '''
    return resampled


def fft_and_fragment(signal: np.ndarray, fragment_size: int, step: float = 1.0) -> List[np.ndarray]:
    """Aplica FFT y divide en fragmentos 2xN (real, imag)."""
    if step <= 0:
        raise ValueError("step must be greater than 0.")

    signal_fft = np.fft.fft(signal)

    #Quedarme solo con los 20MHz centrales, el resto es ruido
    real_imag = np.stack([np.real(signal_fft), np.imag(signal_fft)], axis=0).astype(np.float32)
    num_samples = real_imag.shape[1]

    if num_samples < fragment_size:
        return []
    if int(step) == 1:
        return [real_imag[:, i:i + fragment_size] for i in range(0, num_samples - fragment_size + 1, int(step * fragment_size))]

    return [real_imag[:, i:i + fragment_size] for i in range(0, num_samples - fragment_size + 1, int(step * fragment_size))]


def prepare_fragment_dataset(config: dict, class_labels: List[str], train_split: float = 0.80):
    # ⚙️ Parámetros extraídos del YAML
    num_signals_per_class = config["num_signals_per_class"]
    signal_length = config["input_samples"] * config["fragments_per_signal"]
    fragment_size = config["input_samples"]
    sample_rate = config["sample_rate"]
    output_path = project_path(config["data_path"])  # <- ruta de salida desde config.yaml
    step = fs = config.get("step", 1.0)
    print(step)

    os.makedirs(output_path, exist_ok=True)
    random.seed(42)

    client = MongoClient("mongodb://mongo:27017")
    collection = client["signaldb"]["sigmf"]

    select_fields = {
        "_id": 1,
        "metadata.annotations.core:label": 1,
        "metadata.annotations.core:sample_count": 1,
        "metadata.global.core:sample_rate": 1,
        "metadata.global.core:datatype": 1
    }

    filter_combined = config.get("filter_by_comment", False)
    signals_by_class = {}

    for label in class_labels:
        if filter_combined and label.lower() == "jamming":
            query = {
                "metadata.annotations": {
                    "$elemMatch": {
                         "core:label": {
                            "$regex": "^jamming$",
                            "$options": "i"
                        },
                        "core:comment": {
                            "$regex": "^(real 5G signal mixed with jamming|5g + jamming)",
                            "$options": "i"
                        }
                    }
                }
            }
        else:
            query = {
                "metadata.annotations.core:label": {
                    "$regex": f"^{label}$",
                    "$options": "i"
                }
            }

        signals = list(collection.find(query, select_fields))
        print(f"🔎 {len(signals)} señales encontradas para clase '{label}'")
        signals_by_class[label] = signals
    
    if config.get ("print_core_comments",False):
        print_comments_by_label(label="Jamming")

    # Acumuladores numéricos
    sum_r = sumsq_r = 0.0
    sum_i = sumsq_i = 0.0
    count = 0
    train_set, val_set = [], []

    label_to_id = {label: i for i, label in enumerate(class_labels)}
    print("Enumeración de las clases: " + str(label_to_id))

    fragment_count_train = {label: 0 for label in class_labels}
    fragment_count_val = {label: 0 for label in class_labels}

    for label in class_labels:
        entries = signals_by_class[label]
        print(f"🚨 Señales de {label} disponibles en total: {len(entries)}")
        selected = random.sample(entries, min(len(entries), num_signals_per_class))
        train_len = int(len(selected) * train_split)
        train_ids = selected[:train_len]
        val_ids = selected[train_len:]

        for subset, target_set in [(train_ids, train_set), (val_ids, val_set)]:
            for sig in subset:
                try:
                    sig_id = sig["_id"]
                    sig_rate = float(sig["metadata"]["global"]["core:sample_rate"])
                    sigmf_path = f"/data/db/{sig_id}.sigmf-data"
                    raw = load_signal_file(sigmf_path, datatype=sig["metadata"]["global"]["core:datatype"])
                    
                    #Para ver la pinta que tiene
                    print(f"🔍{label} - ID {sig_id} - min: {np.min(raw)}, max: {np.max(raw)}, len: {len(raw)}, rate: {sig_rate}")
                    if raw is None:
                        print(f"Signal: {sig_id} es None")
                        continue
                    max_samples = 20_000_000
                    if len(raw) > max_samples:
                        print(f"✂️ Recortando señal {sig_id}: {len(raw)} muestras -> {max_samples}")
                        # Elige un fragmento aleatorio de la señal original
                        start = np.random.randint(0, len(raw) - max_samples)
                        raw = raw[start:start+max_samples]

                    # Espectrograma original (sin normalizar, sin resamplear)
                    if config.get("generate_spectrograms", False):
                        plot_spectrum(raw, sig_rate, f"Original ({label})", str(sig_id),  config["images_path"]+"/Captures")
                        #plot_spectrogram(raw, sig_rate, f"Original ({label})", str(sig_id), config["images_path"]+"/Captures")


                    # Resampleo si es necesario (pilla un trozo de la señal en tiempo, si el jamming no lo cubre todo, puede estar cogiendo sin jamming, pero te aseguras el número de fragmentos por señal de Mongo)
                    resampled_sig = resample_full_signal(raw, sig_rate, sample_rate) #DEBUG el len(raw), debería ser signal_length
                    #DEBUG Para ver la pinta que tiene
                    #print(f"🔍 {label} Resampled - ID {sig_id} - min: {np.min(segment)}, max: {np.max(segment)}, len: {len(segment)}, rate: {sample_rate}")
                    if resampled_sig is None:
                        print(f"Resampled signal: {sig_id} is None")
                    elif len(resampled_sig) < fragment_size:
                        print(f"Resampled signal: {sig_id} tiene pocas muestras: {len(resampled_sig)}")
                        continue

                    # Espectrograma tras resampleo
                    if config.get("generate_spectrograms", False):
                        plot_spectrum(resampled_sig, sample_rate, f"Resampleada ({label})", str(sig_id), config["images_path"]+"/Captures")
                        #plot_spectrogram(resampled_sig, sample_rate, f"Resampleada ({label})", str(sig_id), config["images_path"]+"/Captures")
                    
                    if config.get("norm_signal", False):
                        norm = normalize_signal(resampled_sig)
                    else:
                        norm = resampled_sig

                    if not np.isfinite(norm).all():
                        print(f"⚠️ Señal con valores no finitos tras normalización: {sig_id}")
                        continue

                    fragments = fft_and_fragment(norm, fragment_size,step=step)
                    for frag in fragments:
                        target_set.append({
                            "id": str(sig_id),
                            "signal": frag,
                            "label": label_to_id[label]
                        })
                        if target_set is train_set:
                            #Sacamos datos para normalizar solo en el caso de train
                            real, imag = frag[0], frag[1]
                            sum_r   += real.sum()
                            sumsq_r += np.square(real).sum()
                            sum_i   += imag.sum()
                            sumsq_i += np.square(imag).sum()
                            count  += real.size      # = fragment_size
                            fragment_count_train[label] += 1
                        else:
                            fragment_count_val[label] += 1
                        
                    # Espectrograma(s) de fragmentos (solo los 3 primeros para no saturar disco)
                    if config.get("generate_spectrograms", False):
                        for idx, frag in enumerate(fragments[:3]):
                            fft_complex = frag[0] + 1j * frag[1]  # reconstrucción espectral
                            signal_recon = np.fft.ifft(fft_complex)
                            #plot_spectrum(signal_recon, sample_rate, f"Fragmento ({label})", str(sig_id), config["images_path"]+"/Captures", fragment_idx=idx)
                            #plot_spectrogram(signal_recon, sample_rate, f"Fragmento ({label})", str(sig_id), config["images_path"]+"/Captures", fragment_idx=idx)

                except Exception as e:
                    print(f"❌ Error con señal {sig['_id']}: {e}")
                    continue

    # Calcular mean/std globales
    mean_r = sum_r / count;  mean_i = sum_i / count
    var_r  = (sumsq_r - count * mean_r**2)/(count-1)
    var_i  = (sumsq_i - count * mean_i**2)/(count-1)
    std_r, std_i = np.sqrt(var_r), np.sqrt(var_i)

    #Normalizar los fragmentos
    if config.get("norm_fragments", False):
        for dataset in (train_set, val_set):
            for item in dataset:
                item["signal"] = normalize_frag(item["signal"], mean_r, std_r, mean_i, std_i)

    # 💾 Guardar .pkl en la ruta especificada
    with open(os.path.join(output_path, f"train_dataset_{num_signals_per_class}_per_class_step_{step}.pkl"), "wb") as f:
        pickle.dump(train_set, f)
    with open(os.path.join(output_path, f"val_dataset_{num_signals_per_class}_per_class_step_{step}.pkl"), "wb") as f:
        pickle.dump(val_set, f)

    print(f"✅ Guardados {len(train_set)} fragmentos de entrenamiento y {len(val_set)} de validación en '{output_path}'")
    print("\n📊 Resumen de fragmentos por clase:")
    for label in class_labels:
        print(f"  🟢 {label} - Train: {fragment_count_train[label]} fragmentos, Val: {fragment_count_val[label]} fragmentos")



if __name__ == "__main__":
    config = load_config("NATWORK/scripts/src/utils/config/config.yaml") 
    num_signals_per_class = config["num_signals_per_class"]
    step = config["step"]
    filter_combined = config.get("filter_by_comment", False)
    log_path = os.path.join(project_path(config["results_path"]), f"generate_dataset_{num_signals_per_class}_per_class_step_{step}_comment_filter_{filter_combined}.log")
    print(f"\n Archivo de log guardado en: {log_path}")
    start_time = time.time()
    with open(log_path, "w") as f:
        with redirect_stdout(f):
            prepare_fragment_dataset(config, class_labels=["5G", "jamming"])
            duration = time.time() - start_time
            print(f"\n🕒 Tiempo total de ejecución: {duration:.2f} segundos")
