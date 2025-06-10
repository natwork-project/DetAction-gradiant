import torch
from torch.utils.data import Dataset, DataLoader
import pickle
import os

from NATWORK.scripts.src.utils.config import load_config


class SignalDatasetFFT(Dataset):
    """
    Dataset PyTorch que carga fragmentos FFT ya procesados desde un archivo .pkl.
    Cada muestra debe tener 'signal' (2 x N) y 'label'.
    """

    def __init__(self, pkl_path: str):
        if not os.path.isfile(pkl_path):
            raise FileNotFoundError(f"No se encontró el archivo: {pkl_path}")

        with open(pkl_path, "rb") as f:
            self.data = pickle.load(f)

        if not self.data:
            raise ValueError("El dataset cargado está vacío.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        signal = sample["signal"]  # np.ndarray (2, N)
        label = sample["label"]    # int

        signal_tensor = torch.tensor(signal, dtype=torch.float32).unsqueeze(0)  # (1, 2, N)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return {
            "signal": signal_tensor,  # Shape: (1, 2, N)
            "label": label_tensor     # Shape: ()
        }

if __name__ == "__main__":
    def project_path(relative: str) -> str:
        return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

    # Cargar configuración
    config = load_config(project_path("NATWORK/scripts/src/utils/config/config.yaml"))
    num_signals_per_class = config["num_signals_per_class"]
    data_path = project_path(config["data_path"])

    ### ----------- TRAIN DATASET ----------- ###
    train_path = os.path.join(data_path, f"train_dataset_{num_signals_per_class}_per_class.pkl")
    train_dataset = SignalDatasetFFT(train_path)

    print(f"✅ Train dataset cargado con {len(train_dataset)} muestras")

    train_sample = train_dataset[0]
    print(f"🧪 Primera muestra (Train):")
    print(f" - Signal shape: {train_sample['signal'].shape}")
    print(f" - Label: {train_sample['label']} ({train_sample['label'].item()})")

    train_batch_size = min(config["batch_size"], len(train_dataset))
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=False)
    first_train_batch = next(iter(train_loader))

    print(f"\n📦 Primer batch del Train DataLoader:")
    print(f" - Batch signal shape: {first_train_batch['signal'].shape}")
    print(f" - Batch label shape: {first_train_batch['label'].shape}")
    print(f" - Labels: {first_train_batch['label'].tolist()}")

    ### ----------- VAL DATASET ----------- ###
    val_path = os.path.join(data_path, f"val_dataset_{num_signals_per_class}_per_class.pkl")
    val_dataset = SignalDatasetFFT(val_path)

    print(f"\n✅ Validation dataset cargado con {len(val_dataset)} muestras")

    val_sample = val_dataset[0]
    print(f"🧪 Primera muestra (Validation):")
    print(f" - Signal shape: {val_sample['signal'].shape}")
    print(f" - Label: {val_sample['label']} ({val_sample['label'].item()})")

    val_batch_size = min(config["batch_size"], len(val_dataset))
    val_loader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=False)
    first_val_batch = next(iter(val_loader))

    print(f"\n📦 Primer batch del Validation DataLoader:")
    print(f" - Batch signal shape: {first_val_batch['signal'].shape}")
    print(f" - Batch label shape: {first_val_batch['label'].shape}")
    print(f" - Labels: {first_val_batch['label'].tolist()}")
