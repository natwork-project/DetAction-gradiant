import torch
from torch.utils.data import DataLoader
from models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning
from preprocess import preprocess_signal_fft
from utils.data_loader import get_datasets, SignalDataset
from utils.config import load_config
import pdb

def run():
    # Cargar configuración e hiperparámetros
    config = load_config("utils/config/config.yaml")
    data_path = config["data_path"]
    # Inicializar el modelo
    model = CNN_4l_stride_2d_fft_finetuning(
        input_samples=config["input_samples"],
        n_classes=config["n_classes"],
        params=config["model_params"],
        is_complex=config["is_complex"]
    ).to(config["device"])

    # Obtener los datasets
    #train_dataset, val_dataset = get_datasets(config["data_path"])
    #train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    #val_loader = DataLoader(val_dataset, batch_size=config["batch_size"])

    train_dataset = SignalDataset(
        f"{data_path}/train_two_class_dataset_200kclass_09_2024.pkl",
        config["input_samples"]
    )

    val_dataset = SignalDataset(
        f"{data_path}/test_two_class_dataset_200kclass_09_2024.pkl",
        config["input_samples"]
    )
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=True)
    num_batches = int(len(train_dataset) / config["batch_size"])

    # Definir el optimizador y la función de pérdida
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
    loss_fn = torch.nn.CrossEntropyLoss()
    progress = True
    # Entrenamiento
    for epoch in range(config["epochs"]):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        for b, batch in enumerate(train_loader):
            signals, labels = batch["signal"].to(config["device"]), batch["label"].to(config["device"])
            if progress:
                if b % (num_batches / 10) == 0:
                    nx = int(b / (num_batches / 10))
                    print("x " * nx, "\r", end="")
            # Preprocesar señales: FFT y dividir en fragmentos
            signals = preprocess_signal_fft(signals, fragment_size=8192)

            optimizer.zero_grad()
            # Pasar fragmentos al modelo
            outputs = model.forward(signals)
            # Ajustar las etiquetas (pueden necesitar repetición para cada fragmento)
            num_chunks = signals.shape[0] // labels.shape[0]
            labels = labels.repeat_interleave(num_chunks)

            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        accuracy = 100 * correct / total
        print(f"Época {epoch+1}/{config['epochs']}, Pérdida: {epoch_loss/len(train_loader):.4f}, Precisión: {accuracy:.2f}%")

    # Guardar el modelo entrenado
    model.save(config["model_save_path"])
    print(f"Modelo guardado en {config['model_save_path']}")

if __name__ == "__main__":
    run()
