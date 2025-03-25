import torch
from torch.utils.data import Dataset
import numpy as np
import pickle as pickle
import os
import pdb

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
    
# Max short value (for scaling)
max_short = -np.iinfo(np.int16).min # -32768
def complex_short_to_complex_float(signal, scaling=max_short):
    re = signal[0::2]
    im = signal[1::2]
    x = ( re.astype(float) + 1j*im.astype(float) ) / scaling
    return x

class SignalDataset(Dataset):
    def __init__(self, 
                ds_filename, 
                duration=None, 
                SNR_validation= False, 
                datasetPercentage=100):

        with open(ds_filename, 'rb') as f:
            data = pickle.load(f)
        self.classes_list, self.num_classes = data['classes_list'], data['num_classes']
        self.params = data['params']
        self.random_phase = data['random_phase']
        self.SNR = data['SNR']
        self.SNR_validation = SNR_validation
        self.dataset_length = int(len(data['dataset'])*datasetPercentage/100)
        self.contiguous = data['contiguous']
        self.signal_length = data['signal_length']
        self.dummy = data['dummy']
        self.OSF = data['OSF']
        self.dataset_name = data['dataset_name']
        self.version = data['version']
        self.num_examples_per_class = int(data['num_examples_per_class'] * datasetPercentage/100)
        if duration is None:
            self.duration = data['signal_length']
        else:
            self.duration = min(duration, data['signal_length'])
            if self.duration != duration:
                print("Signals cannot be cutted to", duration, "Signal length =", self.duration)
        # Dataset preparation
        self.dataset = []
        self.dataset_tags = []
        self.dataset = [i['signal'] for i in data['dataset']]
        self.dataset_tags = [i['label'] for i in data['dataset']]
        self.dataset_ids = [i['id'] for i in data['dataset']]
        self.dtype = self.dataset[0].dtype
        print("Dtype", self.dtype)
    def is_complex(self):
        if self.dtype == 'float64':
            return False
        elif self.dtype == 'complex128' or self.dtype == 'complex64' or self.dtype == 'int16':
            return True
        else:
            print("Unexpected signal data type")
    
    def set_random_idx(self, new_random_idx):
        if np.size(new_random_idx) < np.size(self.random_idx):
            print("Not given enough random idx")
            raise Exception
        self.random_idx = new_random_idx

    def __len__(self):
        return self.dataset_length

    def __getitem__(self, idx):       
        signal_tensor = torch.zeros((1, 2, self.duration))
        if self.dtype == np.int16:
            csignal = complex_short_to_complex_float(self.dataset[idx], scaling=max_short)
            signal_tensor[0, 0, :] = torch.from_numpy(np.real(csignal[:self.duration:self.OSF]))
            signal_tensor[0, 1, :] = torch.from_numpy(np.imag(csignal[:self.duration:self.OSF]))
            label_tensor = torch.LongTensor([int(self.dataset_tags[idx])])
            if self.SNR_validation:
                sample = {'id': self.dataset_ids[idx], 'signal': signal_tensor, 'label': label_tensor}
            else:
                sample = {'signal': signal_tensor, 'label': label_tensor}
        return sample


    def get_complex_signal(self, idx):
        sample_tensor = self[idx]
        signal = sample_tensor['signal']
        label = sample_tensor['label']
        csignal = (signal[0, 0, :] + 1j*signal[0, 1, :]).cpu().numpy()
        return {'signal': csignal, 'label': label.cpu().numpy()}

def load_files_block(data_path, block_size=4):
    files = [f for f in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, f))]
    files.sort()
    for i in range(0, len(files), block_size):
        yield files[i:i + block_size] 

def load_input(data_file, config):
    max_short = -np.iinfo(np.int16).min 
    data = np.load(data_file)
    signal = data['signal']
    label = data['label']
    dtype = signal.dtype
    signal_tensor = torch.zeros((1, 2, config["input_samples"]))
    csignal = complex_short_to_complex_float(signal, scaling=max_short)
    signal_tensor[0, 0, :] = torch.from_numpy(np.real(csignal[:config["input_samples"]:1]))
    signal_tensor[0, 1, :] = torch.from_numpy(np.imag(csignal[:config["input_samples"]:1]))
    label_tensor = torch.LongTensor([int(label)])
    sample = {'signal': signal_tensor, 'label': label_tensor}
    return sample