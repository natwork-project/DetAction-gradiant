import torch
import numpy as np

def preprocess_signal_fft(signal, fragment_size=8192):
    """
    Preprocesa una señal aplicando FFT y dividiéndola en fragmentos.

    Args:
        signal (torch.Tensor): Tensor de entrada con forma (Batch, Canales, Longitud).
        fragment_size (int): Tamaño de cada fragmento después de la FFT.

    Returns:
        torch.Tensor: Tensor de fragmentos con forma (Batch*num_chunks, Canales, fragment_size, 2).
    """
    #print(f"Forma de signal en preprocess_signal_fft: {signal.shape}")

    batch_size, channels, _, length = signal.shape
    assert length % fragment_size == 0, "La longitud debe ser un múltiplo de fragment_size"
    
    signal = signal.transpose(2,3).contiguous() # Shape: batch_size x 1 x length x 2
    signal = torch.view_as_complex(signal)  # Shape (complex): batch_size x 1 x length

    # Aplicar FFT
    signal_complex = torch.fft.fft(signal)  # FFT: Batch x Canales x Longitud
    signal_real = torch.view_as_real(signal_complex)  # Batch x Canales x Longitud x 2

    # Dividir en fragmentos
    num_chunks = length // fragment_size
    fragments = signal_real.contiguous().view(batch_size * num_chunks, channels, 1, fragment_size * 2)
    
    return fragments

def preprocess_dataset_fft(dataset, device):
    fft_dataset = []
    for i, signal in enumerate(dataset):
        iq_samples, label = signal["signal"].to(device), signal["label"].to(device)
        # Preprocesar señales: FFT y dividir en fragmentos
        fft_samples = preprocess_signal_fft(iq_samples.unsqueeze(1), fragment_size=8192)
        fft_dataset.append({'signal': fft_samples, 'label': label})
    return fft_dataset


def preprocess_dpu(dataset, device, fix_scale):
    dpu_dataset = []
    labels = []
    for i, signal in enumerate(dataset):
        iq_samples, _ = signal["signal"].to(device), signal["label"]
        iq_samples = iq_samples.permute(0,2,3,1)
        iq_samples = iq_samples.numpy().astype(np.float32)
        iq_samples *= fix_scale
        dpu_dataset.append(iq_samples.astype(np.int8))
        labels.append(signal["label"].numpy())
    return dpu_dataset, labels