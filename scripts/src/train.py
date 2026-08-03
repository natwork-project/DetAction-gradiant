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
import itertools
from sklearn.metrics import confusion_matrix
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
    os.makedirs(project_path(images_path), exist_ok=True)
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

# --- NUEVO: helper para plotear y guardar CM ---
def plot_and_save_cm(cm, class_names, out_png, normalize=False, title="Confusion matrix"):
    if normalize:
        cm = cm.astype(np.float64)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, np.maximum(row_sums, 1e-12))

    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    fmt = ".2f" if normalize else "d"
    thresh = (cm.max() + cm.min()) / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def run():

    start_time = time.time()

    # Cargar configuración y rutas. La config es parametrizable por argumento para poder
    # entrenar con config_lab_synth.yaml (dataset sintético del laboratorio) sin tocar
    # la de producción; sin argumento se comporta como siempre.
    config_rel = sys.argv[1] if len(sys.argv) > 1 else "NATWORK/scripts/src/utils/config/config.yaml"
    config_path = project_path(config_rel)
    config = load_config(config_path)
    print(f"⚙️  Config: {config_path}")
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
        mlflow.set_tag("mlflow.runName", f"Conv5_LS_Adam_WeightClass_{batch_size}_batch_{mlflow.active_run().info.run_id}")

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
            use_conv_head=config["use_conv_head"]
        ).to(device)

        # Fine-tuning opcional: partir de un checkpoint ya entrenado en vez de desde cero
        finetune_from = config.get("finetune_from")
        freeze_backbone = bool(config.get("freeze_backbone", False))
        mlflow.log_param("finetune_from", finetune_from or "")
        mlflow.log_param("freeze_backbone", freeze_backbone)
        if finetune_from:
            ckpt_path = project_path(finetune_from)
            print(f"🔄 Fine-tuning: cargando pesos desde {ckpt_path}")
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state, strict=False)

            if freeze_backbone:
                # Solo se re-entrenan las últimas capas (conv4/bn4 + la cabeza de salida);
                # conv1-conv3/bn1-bn3 quedan congeladas para no perder lo ya aprendido.
                trainable_prefixes = ("conv4", "bn4", "dense1_finetuned", "conv5", "gap")
                for name, param in model.named_parameters():
                    param.requires_grad = name.startswith(trainable_prefixes)
                n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                n_total = sum(p.numel() for p in model.parameters())
                print(f"🧊 Backbone congelado: {n_trainable}/{n_total} parámetros entrenables")

                # requires_grad=False congela los PESOS de bn1-bn3, pero no sus estadísticas
                # (running_mean/running_var): en modo train() BatchNorm sigue normalizando con
                # las stats del batch actual y actualizando el running average, aunque el peso
                # no reciba gradiente. Eso descalibra las conv congeladas frente a lo que veían
                # en eval(). Forzamos esas BN a eval() cada vez que se llame a model.train()
                # (train_one_epoch() lo hace en cada época).
                frozen_bn_modules = [
                    m for name, m in model.named_modules()
                    if isinstance(m, torch.nn.BatchNorm2d) and not name.startswith("bn4")
                ]
                base_train = model.train

                def train_with_frozen_bn(mode: bool = True):
                    base_train(mode)
                    if mode:
                        for m in frozen_bn_modules:
                            m.eval()
                    return model

                model.train = train_with_frozen_bn
        else:
            print("\n🆕 Entrenando modelo desde cero")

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
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=learning_rate, weight_decay=1e-4)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

        # DEBUG temporal: evaluar el checkpoint cargado ANTES de entrenar nada, para
        # aislar si el AUC ya es malo de partida (problema de datos/normalizacion) o
        # si se degrada durante el fine-tuning (problema de mecanica de entrenamiento).
        if finetune_from:
            _, base_acc, base_f1, base_recall, base_prec, base_cm, _, _, base_auc, _, _ = validate_model(
                model, val_loader, loss_fn, device, threshold
            )
            print(f"\n🧪 BASELINE (checkpoint sin entrenar) -> AUC: {base_auc:.4f}, "
                  f"Accuracy: {base_acc:.4f}, F1: {base_f1:.4f}")
            print(f"Matriz de Confusión baseline:\n{base_cm}\n")

        #Para seleccionar el threshold:
        best_thr   = 0.5    # arranque
       
        # Inicializar histórico y rutas de guardado de modelos
        best_state_dict = None
        best_metric = 0.0
        best_model_path = f"{results_path}/best_model.pth"
        last_model_path = f"{results_path}/last_model.pth"
        history = {k: [] for k in ["train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_f1_score", "val_recall", "val_precision", "false_positive_rate", "true_positive_rate", "AUC"]}

        #Para el CM
        best_cm_at_05 = None
        best_cm_at_bestthr = None
        best_thr_at_best_epoch = None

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

                best_cm_at_05 = cm

                # CM al "mejor umbral por F1" de esta epoch
                pos_scores = all_probs  # ya es la prob. de la clase 1
                y_pred_best = (pos_scores >= best_thr).astype(int) 
                best_cm_at_bestthr = confusion_matrix(all_labels, y_pred_best)
                best_thr_at_best_epoch = float(best_thr)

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

        # Guardar y loguear las CM del mejor modelo
        if best_cm_at_05 is not None:
            os.makedirs(images_path, exist_ok=True)

            # CM threshold = 0.5
            cm05_png = os.path.join(images_path, "best_cm_thr_0p5.png")
            plot_and_save_cm(best_cm_at_05, class_names=["5G","jamming"],
                            out_png=cm05_png, normalize=False,
                            title="Best epoch CM @ thr=0.5")
            mlflow.log_artifact(cm05_png)

            cm05n_png = os.path.join(images_path, "best_cm_thr_0p5_norm.png")
            plot_and_save_cm(best_cm_at_05, class_names=["5G","jamming"],
                            out_png=cm05n_png, normalize=True,
                            title="Best epoch CM (normalized) @ thr=0.5")
            mlflow.log_artifact(cm05n_png)

        if best_cm_at_bestthr is not None:
            # CM best threshold
            cm_bestthr_png = os.path.join(images_path, "best_cm_thr_f1.png")
            plot_and_save_cm(best_cm_at_bestthr, class_names=["5G","jamming"],
                            out_png=cm_bestthr_png, normalize=False,
                            title=f"Best epoch CM @ thr={best_thr_at_best_epoch:.2f}")
            mlflow.log_artifact(cm_bestthr_png)

            cm_bestthr_n_png = os.path.join(images_path, "best_cm_thr_f1_norm.png")
            plot_and_save_cm(best_cm_at_bestthr, class_names=["5G","jamming"],
                            out_png=cm_bestthr_n_png, normalize=True,
                            title=f"Best epoch CM (normalized) @ thr={best_thr_at_best_epoch:.2f}")
            mlflow.log_artifact(cm_bestthr_n_png)

            # También guarda los arrays crudos por si quieres inspección posterior
            np.save(os.path.join(images_path, "best_cm_thr_0p5.npy"), best_cm_at_05)
            np.save(os.path.join(images_path, "best_cm_thr_f1.npy"), best_cm_at_bestthr)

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
