import numpy as np
import torch

import scripts.src.train as train
import scripts.src.evaluate as evaluate
import scripts.src.infer as infer
from scripts.src.models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning as CNN_4l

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

