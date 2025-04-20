import os
import pickle
import numpy as np
import torch
from NATWORK.scripts.src.utils.signal_dataset_fft import SignalDatasetFFT


def create_dummy_dataset(path="dummy_test_dataset.pkl", num_samples=5, frag_size=8192):
    dummy_data = []
    for i in range(num_samples):
        signal = np.random.randn(2, frag_size).astype(np.float32)
        label = i % 3  # por ejemplo 3 clases
        dummy_data.append({"signal": signal, "label": label})

    with open(path, "wb") as f:
        pickle.dump(dummy_data, f)
    return path


if __name__ == "__main__":
    dummy_path = create_dummy_dataset()

    dataset = SignalDatasetFFT(dummy_path)
    print(f"✅ Dataset cargado con {len(dataset)} muestras")

    sample = dataset[0]
    signal, label = sample["signal"], sample["label"]

    assert isinstance(signal, torch.Tensor), "Signal no es tensor"
    assert signal.shape[0] == 1 and signal.shape[1] == 2, "Shape inesperado en signal"
    assert signal.shape[2] == 8192, "Longitud del fragmento incorrecta"
    assert signal.dtype == torch.float32, "El dtype del signal no es float32"

    assert isinstance(label, torch.Tensor), "Label no es tensor"
    assert label.ndim == 0, "Label no escalar"
    assert label.dtype == torch.int64, "El dtype del label no es int64"

    print("✅ test_signal_dataset_fft PASÓ con éxito")
    os.remove(dummy_path)
