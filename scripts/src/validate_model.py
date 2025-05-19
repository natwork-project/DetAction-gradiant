import torch
from sklearn.metrics import f1_score, confusion_matrix

def validate_model(model, val_loader, loss_fn, device):
    """
    Función que evalúa el modelo en el conjunto de validación.
    Devuelve la pérdida, la precisión, el F1-score y la matriz de confusión.
    """
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            # Extraemos señales y etiquetas del batch
            signals = batch["signal"].to(device)  # Shape: (B, 1, 2, N)
            labels = batch["label"].to(device)    # Shape: (B,)

            # Forward pass
            outputs = model.forward(signals)

            # Cálculo de la pérdida
            loss = loss_fn(outputs, labels)
            val_loss += loss.item()

            # Predicciones
            predictions = torch.argmax(outputs, dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

            # Almacenamos resultados para métricas globales
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Métricas finales
    val_accuracy = 100 * val_correct / val_total
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    cm = confusion_matrix(all_labels, all_predictions)

    return val_loss / len(val_loader), val_accuracy, f1, cm
