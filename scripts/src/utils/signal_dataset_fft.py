import torch
from torch.utils.data import Dataset
import pickle
import os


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
