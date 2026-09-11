FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# torch en su variante de solo CPU. Sin el --index-url, pip se trae la version con
# CUDA: mas de 2 GB de librerias de NVIDIA que esta xApp no usa. Si algun dia se
# quiere GPU, cambiar el indice y pasar --device cuda al arrancar.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir numpy scipy pyzmq onnxruntime==1.30.0

WORKDIR /app

# onnxruntime es el motor de produccion: resuelve la misma red 4,5 veces mas
# rapido que torch en esta CPU (0,25 frente a 1,12 ms por fragmento) con los
# mismos logits hasta 1e-05, y la red se lleva el 74 % del tiempo de decision.
# torch se queda como respaldo (--backend torch) y porque tools/export_onnx.py
# lo necesita para regenerar el .onnx desde los pesos .pth.

# El codigo y el modelo se montan por volumen desde el compose, igual que en el
# resto del despliegue: permite editar y reiniciar sin reconstruir la imagen.
CMD ["python", "xapp_detection.py"]
