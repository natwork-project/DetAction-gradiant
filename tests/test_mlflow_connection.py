import mlflow

def main():
    # URL del servidor MLflow en la red Docker
    mlflow.set_tracking_uri("http://mlflow_COM:5000")

    print("📡 Tracking URI actual:", mlflow.get_tracking_uri())

    # Intentar crear un experimento (no pasa nada si ya existe)
    experiment_name = "test-mlflow-connection"
    experiment_id = mlflow.set_experiment(experiment_name)
    print(f"✅ Usando experimento '{experiment_name}' (ID: {experiment_id})")

    # Registrar una ejecución de prueba
    with mlflow.start_run(run_name="test_run") as run:
        mlflow.log_param("test_param", 42)
        mlflow.log_metric("test_accuracy", 0.95)
        print(f"🚀 Run ID: {run.info.run_id}")

    print("✅ Test de conexión con MLflow completado con éxito.")

if __name__ == "__main__":
    main()
