import torch
from NATWORK.scripts.src.utils.preprocess import preprocess_signal_fft
from sklearn.metrics import f1_score, confusion_matrix
from NATWORK.scripts.src.utils.compute_conv_output_size import compute_conv_output_size

def validate_model(model, val_loader, loss_fn, device):
    """
    Función que evalúa el modelo en el conjunto de validación.
    Devuelve la pérdida y la precisión de validación.
    """
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            signals, labels = batch["signal"].to(device), batch["label"].to(device)
            signals = preprocess_signal_fft(signals, fragment_size=8192)
            
            outputs = model.forward(signals)
            
            num_chunks = signals.shape[0] // labels.shape[0]
            labels = labels.repeat_interleave(num_chunks)
            
            loss = loss_fn(outputs, labels)
            val_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

            all_predictions.extend(predictions.cpu().numpy())  # Guardar predicciones
            all_labels.extend(labels.cpu().numpy())  # Guardar etiquetas reales


    val_accuracy = 100 * val_correct / val_total
    f1 = f1_score(all_labels, all_predictions, average='weighted')  # Calcular F1-score
    cm = confusion_matrix(all_labels, all_predictions)  # Matriz de Confusión

    return val_loss / len(val_loader), val_accuracy, f1, cm