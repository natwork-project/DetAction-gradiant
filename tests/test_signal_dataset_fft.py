import os
import pickle
import numpy as np
import torch
from NATWORK.scripts.src.utils.signal_dataset_fft import SignalDatasetFFT
from NATWORK.scripts.src.utils.config import load_config


def create_dummy_dataset(path="dummy_test_dataset.pkl", num_samples=5, frag_size=8192):
    dummy_data = []
    for i in range(num_samples):
        signal = np.random.randn(2, frag_size).astype(np.float32)
        label = i % 3
        dummy_data.append({"signal": signal, "label": label})

    with open(path, "wb") as f:
        pickle.dump(dummy_data, f)
    return path


def test_signal_dataset_fft():
    dummy_path = create_dummy_dataset()

    dataset = SignalDatasetFFT(dummy_path)
    assert len(dataset) == 5

    sample = dataset[0]
    signal, label = sample["signal"], sample["label"]

    assert isinstance(signal, torch.Tensor), "Signal no es tensor"
    assert signal.shape[0] == 1 and signal.shape[1] == 2, "Shape inesperado en signal"
    assert isinstance(label, torch.Tensor), "Label no es tensor"
    assert label.ndim == 0, "Label no escalar"

    # Comprobaciones adicionales opcionales
    assert not torch.isnan(signal).any(), "Signal contiene NaNs"
    assert signal.shape[2] == 8192, "Longitud inesperada del fragmento"
    assert label.item() in [0, 1, 2], "Label fuera de rango esperado"

    os.remove(dummy_path)

def test_real_datasets_from_config():

    def project_path(relative: str) -> str:
        return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

    config = load_config(project_path("NATWORK/scripts/src/utils/config/config.yaml"))
    data_path = project_path(config["data_path"])
    num_signals_per_class = config["num_signals_per_class"]
    step = config["step"]

    for split in ["train", "val"]:
        pkl_path = os.path.join(data_path, f"train_dataset_{num_signals_per_class}_per_class_step_{step}.pkl")
        assert os.path.isfile(pkl_path), f"No se encontró el dataset {split}: {pkl_path}"

        dataset = SignalDatasetFFT(pkl_path)
        assert len(dataset) > 0, f"El dataset {split} está vacío"

        sample = dataset[0]
        signal = sample["signal"]
        label = sample["label"]

        assert signal.shape[0] == 1 and signal.shape[1] == 2, f"Shape inesperado en signal ({split})"
        assert signal.shape[2] == config["input_samples"], f"Longitud inesperada del fragmento en {split}"
        assert label.ndim == 0, "Label no escalar"
        assert torch.isfinite(signal).all(), f"Signal contiene NaNs o Inf ({split})"

    print("✅ test_real_datasets_from_config pasó correctamente.")

