import torch
from collections import Counter

def count_dataset_samples(train_dataset, val_dataset, save_path="scripts/results/dataset_summary.txt"):
    """
    Cuenta la cantidad de muestras por clase en los datasets de entrenamiento y validación.
    Guarda el resumen en un archivo de texto.
    """
    # Convertir etiquetas de tensores a enteros antes de contar
    train_labels = [sample["label"].item() if isinstance(sample["label"], torch.Tensor) else sample["label"] for sample in train_dataset]
    train_class_distribution = Counter(train_labels)

    val_labels = [sample["label"].item() if isinstance(sample["label"], torch.Tensor) else sample["label"] for sample in val_dataset]
    val_class_distribution = Counter(val_labels)

    print("📊 Distribución de clases en entrenamiento:", train_class_distribution)
    print("📊 Distribución de clases en validación:", val_class_distribution)

    # Guardar el resumen en un archivo de texto
    with open(save_path, "w") as f:
        f.write("Dataset Summary\n")
        f.write("---------------------------\n")
        f.write(f"Entrenamiento:\n{train_class_distribution}\n\n")
        f.write(f"Validación:\n{val_class_distribution}\n")

    print(f"✅ Resumen del dataset guardado en {save_path}")

    return train_class_distribution, val_class_distribution, save_path  # [📌 Devuelve también la ruta del archivo]
