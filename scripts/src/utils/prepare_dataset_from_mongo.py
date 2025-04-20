import os
import random
import numpy as np
import pickle
from pymongo import MongoClient
from fractions import Fraction
from scipy.signal import resample_poly

from typing import List, Tuple

def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Normaliza la señal compleja a [-1, 1] en parte real e imaginaria."""
    
    real = np.real(signal)
    imag = np.imag(signal)
    if real.max() == real.min() or imag.max() == imag.min():
        print(f"⚠️ Dominio nulo en señal: real [{real.min()}, {real.max()}], imag [{imag.min()}, {imag.max()}]")
    
    norm_real = 2 * (real - real.min()) / (real.max() - real.min()) - 1
    norm_imag = 2 * (imag - imag.min()) / (imag.max() - imag.min()) - 1
    return (norm_real + 1j * norm_imag).astype(np.complex64)


def load_signal_file(path: str, datatype: str) -> np.ndarray:
    print(f"Datatype: {datatype}")
    try:
        if datatype in ["cf32", "cf32_le", "cf32le"]:
            return np.fromfile(path, dtype=np.complex64)
        elif datatype in ["cf64", "cf64_le"]:
            return np.fromfile(path, dtype=np.complex128)
        elif datatype in ["int16", "i16"]:
            raw = np.fromfile(path, dtype=np.int16)
            return raw[::2] + 1j * raw[1::2]
        else:
            print(f"❌ Tipo de dato no soportado: {datatype}")
            return None
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        return None



def fft_and_fragment(signal: np.ndarray, fragment_size: int) -> List[np.ndarray]:
    """Aplica FFT y divide en fragmentos 2xN (real, imag)."""
    signal_fft = np.fft.fft(signal)
    real_imag = np.stack([np.real(signal_fft), np.imag(signal_fft)], axis=0).astype(np.float32)
    num_samples = real_imag.shape[1]
    if num_samples < fragment_size:
        return []
    return [real_imag[:, i:i + fragment_size] for i in range(0, num_samples - fragment_size + 1, fragment_size)]


def prepare_fragment_dataset(
    num_signals_per_class: int,
    class_labels: List[str],
    signal_length: int = 8192 * 4,
    sample_rate: float = 5e6,
    fragment_size: int = 8192,
    train_split: float = 0.8,
    output_path: str = "./output_datasets"
):
    random.seed(42)
    os.makedirs(output_path, exist_ok=True)

    client = MongoClient("mongodb://mongo:27017")
    collection = client["signaldb"]["sigmf"]

    select_fields = {
        "_id": 1,
        "metadata.annotations.core:label": 1,
        "metadata.annotations.core:sample_count": 1,
        "metadata.global.core:sample_rate": 1,
        "metadata.global.core:datatype": 1
    }

    query = {
        "metadata.annotations.core:label": {"$in": class_labels}
    }

    signals = list(collection.find(query, select_fields))
    print(f"🔎 {len(signals)} señales totales para clases: {class_labels}")

    # Agrupar por clase
    signals_by_class = {label: [] for label in class_labels}
    for sig in signals:
        label = sig["metadata"]["annotations"][0]["core:label"]
        if label in class_labels:
            signals_by_class[label].append(sig)

    train_set, val_set = [], []

    label_to_id = {label: i for i, label in enumerate(class_labels)}

    for label in class_labels:
        entries = signals_by_class[label]
        selected = random.sample(entries, min(len(entries), num_signals_per_class))
        train_len = int(len(selected) * train_split)
        train_ids = selected[:train_len]
        val_ids = selected[train_len:]

        for subset, target_set in [(train_ids, train_set), (val_ids, val_set)]:
            for sig in subset:
                try:
                    sig_id = sig["_id"]
                    sig_rate = float(sig["metadata"]["global"]["core:sample_rate"])
                    total_samples = sig["metadata"]["annotations"][0]["core:sample_count"]
                    sigmf_path = f"/data/db/{sig_id}.sigmf-data"
                    raw = load_signal_file(sigmf_path, datatype=sig["metadata"]["global"]["core:datatype"])
                    if raw is None or len(raw) < signal_length:
                        continue

                    # Resample if needed
                    resample_ratio = sample_rate / sig_rate
                    fraction = Fraction(resample_ratio).limit_denominator()
                    n_resample = int(np.ceil(signal_length / resample_ratio))
                    j = random.randint(0, len(raw) - n_resample)
                    segment = raw[j:j + n_resample]
                    if fraction.numerator != 1 or fraction.denominator != 1:
                        segment = resample_poly(segment, up=fraction.numerator, down=fraction.denominator)
                    segment = segment[:signal_length]

                    print(f"🔍 ID {sig_id} - min: {np.min(segment)}, max: {np.max(segment)}, len: {len(segment)}")

                    norm = normalize_signal(segment)

                    # Filtro para NaN o Inf
                    if not np.isfinite(norm).all():
                        print(f"⚠️ Señal con valores no finitos tras normalización: {sig_id}")
                        continue
                    
                    fragments = fft_and_fragment(norm, fragment_size)
                    for frag in fragments:
                        target_set.append({
                            "id": str(sig_id),
                            "signal": frag,
                            "label": label_to_id[label]
                        })

                except Exception as e:
                    print(f"❌ Error con señal {sig['_id']}: {e}")
                    continue

    # Guardar datasets
    with open(os.path.join(output_path, "train_dataset.pkl"), "wb") as f:
        pickle.dump(train_set, f)
    with open(os.path.join(output_path, "val_dataset.pkl"), "wb") as f:
        pickle.dump(val_set, f)

    print(f"✅ Guardados {len(train_set)} fragmentos de entrenamiento y {len(val_set)} de validación en '{output_path}'")

if __name__ == "__main__":
    prepare_fragment_dataset(
        num_signals_per_class=10,
        class_labels=["jamming", "5G"],
        signal_length=8192 * 4,
        fragment_size=8192,
        train_split=0.8,
        output_path="./output_datasets"
    )
