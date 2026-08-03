import mlflow
import os
import pytest

@pytest.mark.external
def test_mlflow_connection(tmp_path):
    # Usar ruta de tracking del entorno Docker
    mlflow.set_tracking_uri("http://mlflow_COM:5000")
    tracking_uri = mlflow.get_tracking_uri()

    assert tracking_uri.startswith("http"), "MLflow URI no válida"
    print("📡 Tracking URI actual:", tracking_uri)

    # Crear experimento
    experiment_name = "test-mlflow-connection"
    experiment_id = mlflow.set_experiment(experiment_name)
    assert experiment_id is not None, "No se pudo establecer el experimento"
    print(f"✅ Usando experimento '{experiment_name}' (ID: {experiment_id})")

    with mlflow.start_run(run_name="test_run") as run:
        mlflow.log_param("test_param", 42)
        mlflow.log_metric("test_accuracy", 0.95)

        run_id = run.info.run_id
        assert run_id, "No se generó run_id"
        print(f"🚀 Run ID: {run_id}")

        # Crear archivo temporal como artefacto
        test_file_path = tmp_path / "test_artifact_NAT.txt"
        test_file_path.write_text("Esto es un artefacto de prueba para MLflow.")
        assert test_file_path.exists(), "No se creó el archivo de artefacto"

        mlflow.log_artifact(str(test_file_path))
        print("📁 Artefacto subido correctamente.")

    print("✅ Test de conexión con MLflow y subida a MinIO completado con éxito.")
