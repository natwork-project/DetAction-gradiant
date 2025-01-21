import torch
from torch.utils.data import Dataset

class RandomSignalDataset(Dataset):
    def __init__(self, num_samples, input_samples, n_classes):
        """
        Dataset que genera señales aleatorias con etiquetas para pruebas.
        Args:
            num_samples (int): Número de muestras en el dataset.
            input_samples (int): Longitud de cada señal.
            n_classes (int): Número de clases.
        """
        self.num_samples = num_samples
        self.input_samples = input_samples
        self.n_classes = n_classes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generar una señal aleatoria y su etiqueta
        signal = torch.randn(1, 2, self.input_samples)  # Forma: (1, 2, input_samples)
        label = torch.randint(0, self.n_classes, (1,)).item()  # Etiqueta aleatoria
        return signal, label


def get_datasets(data_path=None, num_samples=1000, input_samples=8192*3, n_classes=2):
    """
    Retorna datasets de entrenamiento y validación con datos aleatorios.
    Args:
        data_path (str): No utilizado para datos artificiales.
        num_samples (int): Total de muestras en el dataset.
        input_samples (int): Longitud de cada señal.
        n_classes (int): Número de clases.
    """
    train_dataset = RandomSignalDataset(num_samples // 2, input_samples, n_classes)
    val_dataset = RandomSignalDataset(num_samples // 2, input_samples, n_classes)
    return train_dataset, val_dataset
