import os
import random
import numpy as np
from fractions import Fraction
from pymongo import MongoClient
from scipy.signal import resample_poly

from spectrum_awareness_dl.synthetic.files_and_types_manager import complex_float_to_complex_short


def normalize_signal(signal):
    """Normaliza la señal compleja a [-1, 1] en parte real e imaginaria."""
    min_real, max_real = np.min(np.real(signal)), np.max(np.real(signal))
    min_imag, max_imag = np.min(np.imag(signal)), np.max(np.imag(signal))
    real_range = max_real - min_real
    imag_range = max_imag - min_imag

    norm_real = 2 * ((np.real(signal) - min_real) / real_range) - 1
    norm_imag = 2 * ((np.imag(signal) - min_imag) / imag_range) - 1

    return (norm_real + 1j * norm_imag).astype(np.complex64)


def load_signal_file(sigmf_path):
    """Carga los datos binarios de una señal .sigmf-data (tipo complejo)."""
    try:
        return np.fromfile(sigmf_path, dtype=np.complex64)
    except Exception as e:
        print(f"⚠️ Error cargando {sigmf_path}: {e}")
        return None


def load_datasets_from_mongo(
    num_signals_per_class: int,
    class_labels: list,
    signal_length: int = 8192,
    sample_rate: float = 5e6,
    train_split: float = 0.8,
    seed: int = 42
):
    """
    Conecta a MongoDB, filtra por clases dadas y genera train_dataset y val_dataset.

    Returns:
        train_dataset, val_dataset: listas de diccionarios con campos:
        {'id', 'start_idx', 'signal', 'label'}
    """
    random.seed(seed)

    client = MongoClient("mongodb://mongo:27017")
    db = client["signaldb"]
    collection = db["sigmf"]

    select_fields = {
        "_id": 1,
        "metadata.annotations.core:label": 1,
        "metadata.annotations.core:sample_count": 1,
        "metadata.global.core:sample_rate": 1
    }

    # Buscar todas las señales que tengan alguna de las clases indicadas
    query = {
        "metadata.annotations.core:label": {"$in": class_labels}
    }

    cursor = collection.find(query, select_fields)
    signals = list(cursor)
    print(f"🔎 Encontradas {len(signals)} señales en MongoDB para las clases: {class_labels}")

    signals_by_class = {label: [] for label in class_labels}
    for sig in signals:
        label = str(sig["metadata"]["annotations"][0]["core:label"])
        if label in class_labels:
            signals_by_class[label].append(sig)

    train_dataset, val_dataset = [], []

    for label in class_labels:
        signals = signals_by_class[label]
        if len(signals) < num_signals_per_class:
            print(f"⚠️ Advertencia: solo hay {len(signals)} señales disponibles para la clase '{label}' (pedidas: {num_signals_per_class})")

        selected = random.sample(signals, min(num_signals_per_class, len(signals)))
        train_len = int(len(selected) * train_split)
        train_signals = selected[:train_len]
        val_signals = selected[train_len:]

        for subset, dataset in [(train_signals, train_dataset), (val_signals, val_dataset)]:
            for sig in subset:
                try:
                    sig_id = sig["_id"]
                    sig_rate = float(sig["metadata"]["global"]["core:sample_rate"])
                    total_samples = sig["metadata"]["annotations"][0]["core:sample_count"]

                    sigmf_path = f"/data/db/{sig_id}.sigmf-data"
                    raw_signal = load_signal_file(sigmf_path)
                    if raw_signal is None:
                        continue

                    # Resamplear si es necesario
                    resample_ratio = sample_rate / sig_rate
                    fraction = Fraction.from_float(resample_ratio).limit_denominator()
                    n_resample = int(np.ceil(signal_length / resample_ratio))
                    last_start_idx = total_samples - n_resample

                    if last_start_idx <= 0:
                        print("La señal es demasiado corta")
                        continue  # La señal es demasiado corta

                    j = random.randint(0, last_start_idx)
                    segment = raw_signal[j:j + n_resample]

                    if fraction.numerator != 1 or fraction.denominator != 1:
                        segment = resample_poly(segment, up=fraction.numerator, down=fraction.denominator)

                    segment = segment[:signal_length]  # recorte final exacto
                    norm_segment = normalize_signal(segment)
                    short_segment = complex_float_to_complex_short(norm_segment)

                    dataset.append({
                        "id": str(sig_id),
                        "start_idx": j,
                        "signal": short_segment,
                        "label": label
                    })
                except Exception as e:
                    print(f"❌ Error procesando señal {sig['_id']}: {e}")
                    continue

    return train_dataset, val_dataset

if __name__ == "__main__":
    # Parámetros de ejemplo para testeo
    NUM_SIGNALS_PER_CLASS = 5
    CLASS_LABELS = ["jamming", "5G", "jamming+5G"]
    SIGNAL_LENGTH = 2048
    SAMPLE_RATE = 5e6
    TRAIN_SPLIT = 0.8

    print("🚀 Cargando datasets desde MongoDB...")
    train_dataset, val_dataset = load_datasets_from_mongo(
        num_signals_per_class=NUM_SIGNALS_PER_CLASS,
        class_labels=CLASS_LABELS,
        signal_length=SIGNAL_LENGTH,
        sample_rate=SAMPLE_RATE,
        train_split=TRAIN_SPLIT
    )

    print(f"\n✅ Train set: {len(train_dataset)} muestras")
    print(f"✅ Validation set: {len(val_dataset)} muestras")

    # Mostrar un ejemplo
    if train_dataset:
        print("\n📦 Ejemplo de muestra del train dataset:")
        sample = train_dataset[0]
        for k, v in sample.items():
            if isinstance(v, np.ndarray):
                print(f"{k}: shape={v.shape}, dtype={v.dtype}")
            else:
                print(f"{k}: {v}")
