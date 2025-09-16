# -*- coding: utf-8 -*-
import time
import sys
import torch
import mlflow
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import f1_score

from torch.utils.data import DataLoader
from models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning
from utils.signal_dataset_fft import SignalDatasetFFT
from utils.config import load_config
from NATWORK.scripts.src.train_one_epoch import train_one_epoch
from NATWORK.scripts.src.validate_model import validate_model
from NATWORK.scripts.src.utils.ExploreDB.count_dataset_samples import count_dataset_samples
from NATWORK.scripts.src.utils.advanced_utils import best_threshold_by_f1, get_class_weights

def project_path(relative: str) -> str:
    """Devuelve la ruta absoluta basada en PROJECT_ROOT o el directorio actual."""
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def get_device(cpu_preference):
    if cpu_preference == "cpu":
        print("\n🔧 Forzando uso de CPU")
        return torch.device("cpu")
    elif torch.cuda.is_available():
        print(f"\n⚡ GPU disponible: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    else:
        print("\n⚠️ GPU no disponible, usando CPU")
        return torch.device("cpu")

def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"]

def plot_metrics(history, images_path):
    """Genera y guarda las gráficas de métricas de entrenamiento."""
    epochs = range(1, len(history["train_loss"]) + 1)

    # Accuracy
    plt.figure()
    plt.plot(epochs, history["train_accuracy"], label="Train Accuracy", marker="o")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy", marker="o")
    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.title("Evolución de Accuracy por Época")
    plt.savefig(project_path(f"{images_path}/accuracy_plot.png"))
    plt.close()

    # Loss
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    plt.plot(epochs, history["val_loss"], label="Validation Loss", marker="o")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()
    plt.title("Evolución de Loss por Época")
    plt.savefig(project_path(f"{images_path}/loss_plot.png"))
    plt.close()

    # F1 Score
    plt.figure()
    plt.plot(epochs, history["val_f1_score"], label="Validation F1-Score", marker="o", color="red")
    plt.xlabel("Época")
    plt.ylabel("F1-Score")
    plt.legend()
    plt.grid()
    plt.title("Evolución de F1-Score por Época")
    plt.savefig(project_path(f"{images_path}/f1_score_plot.png"))
    plt.close()

    # Recall
    plt.figure()
    plt.plot(epochs, history["val_recall"], label="Validation Recall", marker="o", color="green")
    plt.xlabel("Época")
    plt.ylabel("Recall")
    plt.legend()
    plt.grid()
    plt.title("Evolución de Recall por Época")
    plt.savefig(project_path(f"{images_path}/recall_plot.png"))
    plt.close()

    # Precision
    plt.figure()
    plt.plot(epochs, history["val_precision"], label="Validation Precision", marker="o", color="blue")
    plt.xlabel("Época")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid()
    plt.title("Evolución de Precision por Época")
    plt.savefig(project_path(f"{images_path}/precision_plot.png"))
    plt.close()

    # Plot ROC
    plt.figure()
    plt.plot(history["false_positive_rate"], history["true_positive_rate"], color="darkorange", lw=2, label=f"ROC curve (AUC  = {history['AUC']:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curve of the best model")
    plt.legend(loc="lower right")
    plt.grid()
    plt.savefig(project_path(f"{images_path}/roc_curve.png"))
    plt.close()


def run():

    start_time = time.time()

    # Cargar configuración y rutas
    config_path = project_path("NATWORK/scripts/src/utils/config/config.yaml")
    config = load_config(config_path)
    data_path = project_path(config["data_path"])
    results_path = project_path(config["results_path"])
    images_path = project_path(config["images_path"])
    device = get_device(config["device"])
    input_samples = config["fragment_size"]
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    threshold = config["threshold"]
    learning_rate = config["learning_rate"]
    step = config["step"]

    # Inicializa MLflow
    mlflow.set_tracking_uri("http://mlflow_COM:5000")
    mlflow.set_experiment("COM_NATWORK_PR_01531_DetAction_T5_3")

    if mlflow.active_run():
        mlflow.end_run()

    with mlflow.start_run():
        print(f"🚀 MLflow Run iniciado - ID: {mlflow.active_run().info.run_id}")
        mlflow.set_tag("mlflow.runName", f"SIMPLE_LS_Adam_WeightClass_{batch_size}_batch_{mlflow.active_run().info.run_id}")

        #Guardar parámetros: 
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("fragment_size", input_samples)
        mlflow.log_param("5G_sig", str(config["num_signals_per_class_by_label"]["5G"]))
        mlflow.log_param("jamming_sig", str(config["num_signals_per_class_by_label"]["jamming"]))
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch", batch_size)
        mlflow.log_param("kernels", str(config["model_params"]["kernels"]))
        mlflow.log_param("stride", str(config["model_params"]["stride"]))
        mlflow.log_param("channels", str(config["model_params"]["channels"]))
        mlflow.log_param("dropout", str(config["model_params"]["dropout"]))
        mlflow.log_param("sample_rate", config["sample_rate"])
        mlflow.log_param ("normalization", config["norm_fragments"])

        # Cargar modelo CNN
        model = CNN_4l_stride_2d_fft_finetuning(
            input_samples=input_samples,
            n_classes=config["n_classes"],
            params=config["model_params"],
            is_complex=config["is_complex"],
            use_conv_head=False
        ).to(device)

        # Cargar datasets preprocesados y obtener pesos para la loss
        train_dataset = SignalDatasetFFT(f"{data_path}/train_dataset_step_{step}.pkl")
        class_weights = get_class_weights(train_dataset, device)
        mlflow.log_param("class_weight_0", float(class_weights[0].item()))
        mlflow.log_param("class_weight_1", float(class_weights[1].item()))
        val_dataset = SignalDatasetFFT(f"{data_path}/val_dataset_step_{step}.pkl")

        # Estadísticas y distribución de clases
        dataset_summary_path = f"{results_path}/dataset_summary.txt"
        mean_var_summary_path = f"{results_path}/mean_var_step_{step}.json"
        count_dataset_samples(train_dataset, val_dataset, dataset_summary_path)
        mlflow.log_artifact(dataset_summary_path)
        mlflow.log_artifact(mean_var_summary_path)

        # DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Optimizador, pérdida y scheduler
        #optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

        #Para seleccionar el threshold:
        best_thr   = 0.5    # arranque
       
        # Inicializar histórico y rutas de guardado de modelos
        best_state_dict = None
        best_metric = 0.0
        best_model_path = f"{results_path}/best_model.pth"
        last_model_path = f"{results_path}/last_model.pth"
        history = {k: [] for k in ["train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_f1_score", "val_recall", "val_precision", "false_positive_rate", "true_positive_rate", "AUC"]}

        # Para early stopping: 
        patience = 20
        counter = 0
        # Entrenamiento por épocas
        for epoch in range(config["epochs"]):
            train_loss, train_accuracy = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            val_loss, val_accuracy, val_f1, val_recall, val_precision, cm, fpr, tpr, roc_auc, all_probs, all_labels = validate_model(model, val_loader, loss_fn, device, threshold)

            # Scheduler (usamos AUC porque es más estable que f1 entre epochs)
            scheduler.step(roc_auc)

            # Recalcular en cada epoch
            best_thr, best_f1 = best_threshold_by_f1(all_probs, all_labels)

            # Almacenar métricas
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)
            history["val_f1_score"].append(val_f1)
            history["val_recall"].append(val_recall)
            history["val_precision"].append(val_precision)
            

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_accuracy", train_accuracy, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)
            mlflow.log_metric("val_f1_score", val_f1, step=epoch)
            mlflow.log_metric("val_recall", val_recall, step=epoch)
            mlflow.log_metric("val_precision", val_precision, step=epoch)
            #mlflow.log_metric("false_positive_rate", fpr, step=epoch)
            #mlflow.log_metric("true_positive_rate", tpr, step=epoch)
            mlflow.log_metric("AUC", roc_auc, step=epoch)
            mlflow.log_metric("val_f1_best_thr", best_f1, step=epoch)
            mlflow.log_metric("val_best_thr", best_thr, step=epoch)
            mlflow.log_metric("lr", get_lr(optimizer), step=epoch)

            print(f"Época {epoch+1}/{config['epochs']}")
            print(f"Train - Pérdida: {train_loss:.4f}, Accuracy: {train_accuracy:.4f}")
            print(f"Validación - Pérdida: {val_loss:.4f}, Accuracy: {val_accuracy:.4f}, F1-score: {val_f1:.4f}, Recall: {val_recall:.4f}, Precision: {val_precision:.4f}")
            print(f"Validación - AUC: {roc_auc:.4f}")
            print(f"Matriz de Confusión:\n{cm}")
            print(f"F1@0.5 {val_f1:.4f} | F1@best_current({best_thr:.2f}) {best_f1:.4f}")

            if roc_auc > best_metric:
                best_metric = roc_auc
                best_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(model.state_dict(), best_model_path)
                print(f"✅ Nuevo mejor modelo guardado con AUC {best_metric:.4f}\n")
                
                # Loguea el best_metric como métrica fija de fin de ejecución
                history["false_positive_rate"] = fpr
                history["true_positive_rate"] = tpr
                history["AUC"] = roc_auc
                mlflow.log_metric("best_val_AUC", best_metric)
                mlflow.log_metric("best_epoch", epoch)
                mlflow.log_metric("best_epoch_thr", best_thr)
                mlflow.log_metric("best_epoch_f1", best_f1)
                counter = 0 #reiniciamos el contador de early stopping
            else:
                counter += 1
                print(f"⚠️ No mejora en AUC. Paciencia: {counter}/{patience}\n")

            #Early stopping:
            if counter >= patience:
                print("⏹️ Early stopping activado. Deteniendo entrenamiento.")
                break

        # Guardar último modelo
        torch.save(model.state_dict(), last_model_path)
        print(f"💾 Último modelo guardado en {last_model_path}")

        # Cargar el mejor estado ANTES de graficar y evaluar umbral final
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
        else:
            print("⚠️ best_state_dict no definido; se usa el último estado entrenado.")


        # Graficar y loguear métricas
        plot_metrics(history, config["images_path"])
        mlflow.log_artifact(f"{images_path}/accuracy_plot.png")
        mlflow.log_artifact(f"{images_path}/loss_plot.png")
        mlflow.log_artifact(f"{images_path}/f1_score_plot.png")
        mlflow.log_artifact(f"{images_path}/recall_plot.png")
        mlflow.log_artifact(f"{images_path}/precision_plot.png")
        mlflow.log_artifact(f"{images_path}/roc_curve.png")

        # Subir pesos del modelo
        mlflow.log_artifact(best_model_path)
        mlflow.log_artifact(last_model_path)

        #Subir archivo de configuración:
        mlflow.log_artifact(config_path)

        # Evaluación final con mejor modelo
        _, _, _, _, _, _, _, _, final_auc, final_probs, final_labels = validate_model(
            model, val_loader, loss_fn, device, threshold  # el threshold aquí da igual; devolvemos probs
        )
        final_best_thr, final_best_f1 = best_threshold_by_f1(final_probs, final_labels)

        mlflow.log_metric("final_best_thr", final_best_thr)
        mlflow.log_metric("final_best_f1", final_best_f1)
        print(f"🔎 Umbral óptimo final en validación: {final_best_thr:.3f} | F1: {final_best_f1:.3f}")

        print("✅ Entrenamiento completado. Revisa MLflow para métricas y modelos.")
        duration = time.time() - start_time
        print(f"\n🕒 Tiempo total de ejecución: {duration:.2f} segundos")


if __name__ == "__main__":
    run()
