import mlflow
import os

def main():
    # URL del servidor MLflow en la red Docker
    mlflow.set_tracking_uri("http://mlflow_COM:5000")

    print("📡 Tracking URI actual:", mlflow.get_tracking_uri())

    # Nombre del experimento
    experiment_name = "test-mlflow-connection"
    experiment_id = mlflow.set_experiment(experiment_name)
    print(f"✅ Usando experimento '{experiment_name}' (ID: {experiment_id})")

    # Iniciar ejecución
    with mlflow.start_run(run_name="test_run") as run:
        mlflow.log_param("test_param", 42)
        mlflow.log_metric("test_accuracy", 0.95)

        print(f"🚀 Run ID: {run.info.run_id}")

        # Crear archivo de prueba
        test_file_path = "test_artifact_NAT.txt"
        with open(test_file_path, "w") as f:
            f.write("Esto es un artefacto de prueba para MLflow.")

        # Subir archivo como artefacto
        mlflow.log_artifact(test_file_path)
        print("📁 Artefacto subido correctamente.")

    print("✅ Test de conexión con MLflow y subida a MinIO completado con éxito.")

if __name__ == "__main__":
    main()
