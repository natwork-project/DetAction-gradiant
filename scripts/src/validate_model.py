import torch
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, recall_score, precision_score, roc_curve, auc

def validate_model(model, val_loader, loss_fn, device, threshold):
    """
    Función que evalúa el modelo en el conjunto de validación usando un threshold configurable.
    Devuelve la pérdida, la precisión, el F1-score, el recall, la precisión y la matriz de confusión.
    """
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    all_probs = []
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

            # Obtener probabilidades
            #predictions = torch.argmax(outputs, dim=1)
            probs = torch.softmax(outputs, dim=1)[:, 1]  # Probabilidad de clase 1 (jamming)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Convertir a arrays para métricas
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Aplicar threshold para sacar predicciones finales
    preds = (all_probs >= threshold).astype(int)

    # Accuracy
    val_accuracy = (preds == all_labels).sum() / len(all_labels)

    # F1 score
    f1 = f1_score(all_labels, preds)

    # Recall
    recall = recall_score(all_labels, preds)

    # Precision
    precision = precision_score(all_labels, preds)

    # Matriz de confusión
    cm = confusion_matrix(all_labels, preds)

    #DEBUG
    print("all_labels NaN?", np.isnan(all_labels).any())
    print("all_probs NaN?", np.isnan(all_probs).any())
    print("all_probs", all_probs[:10])

    # ROC y AUC
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    return val_loss / len(val_loader), val_accuracy, f1, recall, precision, cm, fpr, tpr, roc_auc, all_probs, all_labels
