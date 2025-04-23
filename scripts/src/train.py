# -*- coding: utf-8 -*-

import torch
import mlflow
import os
from pymongo import MongoClient

import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning
from preprocess import preprocess_signal_fft
from utils.data_loader import SignalDataset
from utils.config import load_config
from scripts.src.train_one_epoch import train_one_epoch
from scripts.src.validate_model import validate_model
from scripts.src.count_dataset_samples import count_dataset_samples

def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)


def plot_metrics(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    #Gráfica de Accuracy
    plt.figure()
    plt.plot(epochs, history["train_accuracy"], label="Train Accuracy", marker="o")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy", marker="o")
    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()
    plt.title("Evolución de Accuracy por Época")
    plt.savefig(project_path("Images/accuracy_plot.png"))  # Guardar imagen
    plt.close()

    #Gráfica de Loss
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    plt.plot(epochs, history["val_loss"], label="Validation Loss", marker="o")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()
    plt.title("Evolución de Loss por Época")
    plt.savefig(project_path("Images/loss_plot.png"))  # Guardar imagen
    plt.close()

    #Gráfica de F1-Score (solo validación)
    plt.figure()
    plt.plot(epochs, history["val_f1_score"], label="Validation F1-Score", marker="o", color="red")
    plt.xlabel("Época")
    plt.ylabel("F1-Score")
    plt.legend()
    plt.grid()
    plt.title("Evolución de F1-Score por Época")
    plt.savefig(project_path("Images/f1_score_plot.png"))  # Guardar imagen
    plt.close()

#FUNCIÓN PRINCIPAL
def run():

    # Iniciar un experimento en MLflow
    mlflow.set_tracking_uri("http://mlflow_COM:5000")
    mlflow.set_experiment("COM_NATWORK_PR_01531_DetAction_T5_3")
    #mlflow.log_param("artifact_location", "./mlruns")

    # Cerrar cualquier ejecución anterior antes de iniciar una nueva
    if mlflow.active_run():
        mlflow.end_run()
    print(f"Antes de iniciar el run - Active Run: {mlflow.active_run()}")
    # NOTE DEBUG
    import pdb; pdb.set_trace()
    with mlflow.start_run():
        print(f"🚀 MLflow Run iniciado - ID: {mlflow.active_run().info.run_id}")

        # Cargar configuración e hiperparámetros
        config = load_config(project_path("/scripts/src/utils/config/config.yaml"))
        data_path = project_path(config["data_path"])
        
        # Inicializar el modelo
        model = CNN_4l_stride_2d_fft_finetuning(
            input_samples=config["input_samples"],
            n_classes=config["n_classes"],
            params=config["model_params"],
            is_complex=config["is_complex"]
        ).to(config["device"])

        #Conectar con Mongo
        client = MongoClient("mongodb://mongo:27017")
        db = client["signaldb"]
        collection = db["sigmf"]

        # NOTE Debug
        pdb.set_trace()

        select = {"_id": 1, "metadata.global.core:datatype": 1, "metadata.global.core:sample_rate": 1,"metadata.annotations.core:label": 1, "metadata.annotations.core:sample_count": 1}
        myquery = {"metadata.annotations": {"$elemMatch": {"core:label": {"$regex": "5G", "$options": "i"}}}}
        cursor = collection.find(myquery,select)
        signals = list(cursor)
        print(f"🔎 Encontradas {len(signals)} señales en MongoDB para las clases: {class_labels}")

        # NOTE Debug
        pdb.set_trace()

        # Obtener los datasets
        train_dataset = SignalDataset(
            f"{data_path}/train_two_class_dataset_200kclass_09_2024.pkl",
            config["input_samples"], datasetPercentage=1
        )

        val_dataset = SignalDataset(
            f"{data_path}/test_two_class_dataset_200kclass_09_2024.pkl",
            config["input_samples"], datasetPercentage=1
        )

        #Mirar distribución de muestras del dataset:
        train_distribution, val_distribution, dataset_summary_path = count_dataset_samples(train_dataset, val_dataset,project_path("/scripts/results/dataset_summary.txt"))
        mlflow.log_artifact(dataset_summary_path)

        train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

        #Definir el optimizador y la función de pérdida
        optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
        loss_fn = torch.nn.CrossEntropyLoss()

        #Inicializar variables para guardar los mejores pesos
        best_f1_score = 0.0  # Se usará para comparar mejoras
        best_model_path = project_path("/scripts/results/best_model.pth")  
        last_model_path = project_path("/scripts/results/last_model.pth")

        #Almacenar métricas por época para graficar luego
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_f1_score": []
        }

        # Entrenamiento
        for epoch in range(config["epochs"]):
            #mirar lo de las rutas al ejecutar, si se puede usar con VSCode dentro de la imagen docker
            #mirar como quedarnos con los mejores pesos del etrenamiento en la validacion y comparando accuracy, no con los últimos (epoch a epoch se van comparando los nuevos con los mejores y acabas con best y last)
            #mirar lo de early stopping (si no vas mejorando paras)
            
            # Conexión con la DB de señales en Mongo
            client = MongoClient("mongodb://mongo:27017")
            db = client["signaldb"]
            collection = db["sigmf"]

            train_loss, train_accuracy = train_one_epoch(model, train_loader, optimizer, loss_fn, config["device"])
            val_loss, val_accuracy, val_f1, cm = validate_model(model, val_loader, loss_fn, config["device"])

            # Guardar métricas para análisis
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_accuracy)
            history["val_f1_score"].append(val_f1)

            # Guardar métricas en MLflow
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_accuracy", train_accuracy, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", val_accuracy, step=epoch)
            mlflow.log_metric("val_f1_score", val_f1, step=epoch)
            
            print(f"Época {epoch+1}/{config['epochs']}")
            print(f"Train - Pérdida: {train_loss:.4f}, Precisión: {train_accuracy:.2f}%")
            print(f"Validación - Pérdida: {val_loss:.4f}, Precisión: {val_accuracy:.2f}%, F1-score: {val_f1:.4f}")
            print(f"Matriz de Confusión:\n{cm}\n")

            #Guardar los mejores pesos según val_f1_score
            if val_f1 > best_f1_score:
                best_f1_score = val_f1  # Actualizar mejor F1-score
                torch.save(model.state_dict(), best_model_path)  # Guardar modelo con mejores pesos
                print(f"✅ Guardado nuevo mejor modelo en {best_model_path} con F1-score {val_f1:.4f}")


        #Guardar el último modelo entrenado
        torch.save(model.state_dict(), last_model_path)  
        print(f"💾 Último modelo guardado en {last_model_path}")

        #Generar gráficos después del entrenamiento
        #DEBUG
        plot_metrics(history)
        print(f"Antes de log_artifact - Active Run: {mlflow.active_run()}")
        mlflow.log_artifact(project_path("/Images/accuracy_plot.png"))
        mlflow.log_artifact(project_path("/Images/loss_plot.png"))
        mlflow.log_artifact(project_path("/Images/f1_score_plot.png"))
        #DEBUG

        #Subir los modelos a MLflow
        mlflow.log_artifact(best_model_path)
        mlflow.log_artifact(last_model_path)

        print("✅ Entrenamiento completado. Revisa MLflow para ver los artefactos y métricas.")

if __name__ == "__main__":
    run()
