import os
import torch
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import project_path
from NATWORK.scripts.src.utils.signal_dataset_fft import SignalDatasetFFT
from NATWORK.scripts.src.utils.config import load_config

def test_signal_dataset_fft_loads_and_types():
    # Carga el config.yaml para pillar ruta y nombre de dataset
    config = load_config("NATWORK/scripts/src/utils/config/config.yaml")
    num_signals_per_class = config["num_signals_per_class"]
    step = config["step"]
    data_path = output_path = project_path(config["data_path"])
    pkl_path = f"{data_path}/train_dataset_{num_signals_per_class}_per_class_step_{step}.pkl"

    assert os.path.isfile(pkl_path), f"No existe el archivo: {pkl_path}"

    dataset = SignalDatasetFFT(pkl_path)
    assert len(dataset) > 0, "El dataset está vacío"

    sample = dataset[0]
    signal = sample["signal"]  # Tensor: (1, 2, N)
    label = sample["label"]

    print(f"Tipo de tensor: {signal.dtype}, shape: {signal.shape}")
    print(f"Label: {label}, tipo: {label.dtype}")

    # Chequeos automáticos:
    assert signal.dtype == torch.float32
    assert signal.shape[1] == 2   # IQ channels
    assert signal.ndim == 3       # (1, 2, N)
    assert label.dtype == torch.long

