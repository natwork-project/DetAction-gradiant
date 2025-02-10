import numpy as np
import torch

import train as train
import evaluate as evaluate
import infer as infer
from models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning as CNN_4l

if __name__ == "__main__":
    # Seleccionar una tarea según la necesidad
    task = input("¿Qué deseas hacer? (train/evaluate/infer): ").strip().lower()
    
    if task == "train":
        train.run()
    elif task == "evaluate":
        evaluate.run()
    elif task == "infer":
        infer.run()
    else:
        print("Tarea no reconocida. Usa 'train', 'evaluate' o 'infer'.")

