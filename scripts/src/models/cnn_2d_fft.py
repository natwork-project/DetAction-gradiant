import os
import math
import numpy as np
import torch
import yaml
from NATWORK.scripts.src.fromSLISE.base import Model
from NATWORK.scripts.src.fromSLISE.flatten import Flatten
from NATWORK.scripts.src.utils.compute_conv_output_size import compute_conv_output_size

class CNN_4l_stride_2d_fft_finetuning(Model):
    """
        Convolutional Neural Network with four layers and configurable kernel size, stride and channels
    """

    def __init__(self, input_samples: int, n_classes: int, params, is_complex=False, use_conv_head: bool = False,
                 split_head: bool = False):

        super().__init__(input_samples, n_classes)

        self.num_layers = 4
        self.use_conv_head = bool(use_conv_head)
        # split_head=True hace que forward() se detenga antes de la cabeza. Lo usa la
        # ruta de cuantización/DPU, que aplica la cabeza por separado en CPU. Por
        # defecto False: forward() devuelve logits, que es lo que espera el
        # entrenamiento y la inferencia normal.
        self.split_head = bool(split_head)
        
        kernel = params['kernels']
        kernel = kernel*self.num_layers if len(kernel)==1 else kernel
        padding = [(k - 1) // 2 for k in kernel] # ✅ padding "same"
        #padding = np.zeros(4)
        stride = params['stride']
        stride = stride*self.num_layers if len(stride)==1 else stride
        n_channels = params['channels']
        drop_out_prob = params['dropout']
        #dense_size = params['dense']
        #pooling_kernel = params['pooling']
        self.IQ = 2 if is_complex else 1

        
        self.hyperparams_dict = {
            'name': "CNN_4l_stride_2d_fft",
            'input_samples': input_samples,
            'n_classes': n_classes,
            'params': params,
            'is_complex': is_complex
        }

        # Batch x IQ x input_samples
        self.conv1 = torch.nn.Conv2d(
            in_channels=1,
            out_channels=n_channels[0],
            kernel_size=(1, kernel[0]),
            stride=(1, stride[0]),
            padding=(0, padding[0]),
            bias=False   # bias=False cuando usas BN
        )
        self.bn1 = torch.nn.BatchNorm2d(n_channels[0])
        self.a1 = torch.nn.ReLU()

        self.conv2 = torch.nn.Conv2d(
            in_channels=n_channels[0],
            out_channels=n_channels[1],
            kernel_size=(1, kernel[1]),
            stride=(1, stride[1]),
            padding=(0, padding[1]),
            bias=False
        )
        self.bn2 = torch.nn.BatchNorm2d(n_channels[1])
        self.a2 = torch.nn.ReLU()

        self.conv3 = torch.nn.Conv2d(
            in_channels=n_channels[1],
            out_channels=n_channels[2],
            kernel_size=(1, kernel[2]),
            stride=(1, stride[2]),
            padding=(0, padding[2]),
            bias=False
        )
        self.bn3 = torch.nn.BatchNorm2d(n_channels[2])
        self.a3 = torch.nn.ReLU()

        self.conv4 = torch.nn.Conv2d(
            in_channels=n_channels[2],
            out_channels=n_channels[3],
            kernel_size=(1, kernel[3]),
            stride=(1, stride[3]),
            padding=(0, padding[3]),
            bias=False
        )
        self.bn4 = torch.nn.BatchNorm2d(n_channels[3])
        self.a4 = torch.nn.ReLU()

        self.dropout = torch.nn.Dropout(p=drop_out_prob)

        if not self.use_conv_head:
            # Calculamos correctamente el tamaño de salida después de todas las convoluciones
            # solo en el eje "width" (N), ya que el eje "height" (IQ=2) no cambia
            output_width = compute_conv_output_size(
                input_size=input_samples, kernel_sizes=kernel, strides=stride, paddings=padding
            )
            # El tamaño total de entrada para Linear es: ancho × alto × canales
            features_size = output_width * self.IQ * n_channels[-1]

            # Flatten the input layer down to 1-d
            self.flatten = Flatten()
            self.dense1_finetuned = torch.nn.Linear(features_size, n_classes)
        else:
            # CONV + GAP HEAD (amigable export ONNX/VitisAI)
            self.conv5 = torch.nn.Conv2d(
                in_channels=n_channels[3],
                out_channels=n_classes,
                kernel_size=(1, 1),
                bias=True  # no BN después ⇒ bias=True ok
            )
            self.gap = torch.nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling a 1x1


    def postprocess_Linear(self,x):
        x = x.reshape(1,-1)
        x = self.dense1_finetuned(x) # Shape: (Batch*num_chunks) x n_classes
        return x

    def postprocess_conv_head(self, x):
        """Cabeza conv+GAP aplicada aparte, para la ruta partida de la DPU.

        Equivalente a postprocess_Linear pero para use_conv_head=True. Necesaria
        porque el modelo del laboratorio no tiene capa densa: si se quiere ejecutar
        las convoluciones en el acelerador y la cabeza en CPU, es esta la que hay
        que aplicar.
        """
        x = self.conv5(x)
        x = self.gap(x)
        return x.reshape(-1, self.hyperparams_dict["n_classes"])

    def forward(self, x):
        # Input Shape de x: Batch x 1 x 2 x N (N > 8192)
        #print(f"Forma de entrada a forward: {x.shape}")
        # #Aplicar FFT a toda la señal
        # x = x.transpose(2, 3).contiguous()  # Cambia a: Batch x 1 x N x 2
        # c = torch.view_as_complex(x)  # Convierte a números complejos: Batch x 1 x N
        # complex_fft = torch.fft.fft(c)  # FFT de la señal completa: Batch x 1 x N
        # fft_view_real = torch.view_as_real(complex_fft)  # A números reales: Batch x 1 x N x 2
        # print(f"Forma tras FFT y a real: {fft_view_real.shape}")

        # # Dividir en fragmentos de 8192 muestras
        # N = fft_view_real.size(2)  # Longitud original de la señal
        # num_chunks = N // 8192  # Número de fragmentos completos
        # x_chunks = fft_view_real[:, :, :num_chunks * 8192, :]  # Recortar múltiplo de 8192
        # x_chunks = x_chunks.view(-1, 1, 8192, 2)  # Reshape: (Batch*num_chunks) x 1 x 8192 x 2
        # print(f"Forma tras dividir en fragmentos: {x_chunks.shape}")
        # x = x_chunks
        
        # x = x.transpose(2,3).contiguous()  # Shape: Batch x 1 x 8192 x 2
        # a = x.shape
        # print(f"Forma tras trasponer: {a}")
        # c = torch.view_as_complex(x)  # Shape (complex): Batch x 1 x 8192
        # print(f"Forma tras ver como complejo: {c.shape}")
        # complex_fft = torch.fft.fft(c)  # Shape (complex): Batch x 1 x 8192
        # print(f"Forma tras FFT: {complex_fft.shape}")
        # fft_view_real = torch.view_as_real(complex_fft)  # Shape (real numbers): Batch x 1 x 8192 x 2
        # print(f"Forma tras FFT_view_real: {fft_view_real.shape}")
        # x = fft_view_real.reshape(a[0] ,a[1], a[2]*a[3])  # Shape (real numbers): Batch x 1 x 16384
        
        #print("🔹 Entrada:", x.shape)

       # Conv 1
        x = self.conv1(x)              # Shape: Batch x 8 x 2 x W1   (W1 ≈ 4096 si stride=2 y padding "same")
        x = self.bn1(x)                # BatchNorm sobre canales=8
        x = self.a1(x)                 # Shape: Batch x 8 x 2 x W1
        #print("🔹 Después de conv1+bn1+relu:", x.shape)

        # Conv 2
        x = self.conv2(x)              # Shape: Batch x 16 x 2 x W2
        x = self.bn2(x)
        x = self.a2(x)                 # Shape: Batch x 16 x 2 x W2
        #print("🔹 Después de conv2+bn2+relu:", x.shape)

        # Conv 3
        x = self.conv3(x)              # Shape: Batch x 32 x 2 x W3
        x = self.bn3(x)
        x = self.a3(x)                 # Shape: Batch x 32 x 2 x W3
        #print("🔹 Después de conv3+bn3+relu:", x.shape)

        # Conv 4
        x = self.conv4(x)              # Shape: Batch x 64 x 2 x W4
        x = self.bn4(x)
        x = self.a4(x)                 # Shape: Batch x 64 x 2 x W4
        #print("🔹 Después de conv4+bn4+relu:", x.shape)

        x = self.dropout(x)

        # Con split_head la red devuelve las características de convolución sin la
        # cabeza: es lo que necesita la ruta de la DPU, que ejecuta las convoluciones
        # en el acelerador y aplica la cabeza aparte con postprocess_Linear (cabeza
        # densa) o postprocess_conv_head (cabeza conv+GAP).
        if self.split_head:
            return x

        if not self.use_conv_head:
            # LINEAR HEAD
            x = self.flatten(x)                 # (Batch, Features)
            x = self.dense1_finetuned(x)        # (Batch, n_classes)
        else:
            # CONV + GAP HEAD
            x = self.conv5(x)                   # (Batch, n_classes, IQ, W4)
            x = self.gap(x)                     # (Batch, n_classes, 1, 1)
            x = x.reshape(-1, 2)             # (Batch, n_classes)

        return x
    
    def save_hyperparameters(self, path, name="hyperparameters.yaml"):
        file_path = os.path.join(path, name)
        with open(file_path, "w") as file:
            yaml.dump(self.hyperparams_dict, file)
        pass
