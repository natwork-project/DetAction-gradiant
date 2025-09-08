import torch
from torch.utils.data import DataLoader
from NATWORK.scripts.src.models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning
#from preprocess import preprocess_signal_fft
#from utils.data_loader import SignalDataset
#from utils.config import load_config

def train_one_epoch(model, train_loader, optimizer, loss_fn, device):
    """
    Función que entrena el modelo por una época.
    Devuelve la pérdida y la precisión de entrenamiento.
    """
    model.train()
    epoch_loss = 0.0
    correct = 0
    total = 0

    for batch in train_loader:
        signals, labels = batch["signal"].to(device), batch["label"].to(device)

        # Preprocesar señales: FFT y dividir en fragmentos (ALREADY DONE OUT OF HERE)
        #signals = preprocess_signal_fft(signals, fragment_size=8192)

        optimizer.zero_grad()
        outputs = model.forward(signals)

        #num_chunks = signals.shape[0] // labels.shape[0]
        #labels = labels.repeat_interleave(num_chunks)

        loss = loss_fn(outputs, labels)
        loss.backward()
        #Gradient clipping para intentar reducir dientes de sierra
        #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        epoch_loss += loss.item()
        predictions = torch.argmax(outputs, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_accuracy = correct / total
    return epoch_loss / len(train_loader), train_accuracy