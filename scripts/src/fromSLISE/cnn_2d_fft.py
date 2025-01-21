from numpy.core.fromnumeric import squeeze
import torch  # New
from torch import nn  # import torch.nn as nn
from torch import tensor  # import torch.tensor
import math

# Internal Includes
from src.fromSLISE.base import Model
from src.fromSLISE.flatten import Flatten
import numpy as np
import yaml
import os

class CNN_4l_stride_2d_fft_finetuning(Model):
    """
        Convolutional Neural Network with four layers and configurable kernel size, stride and channels
    """

    def __init__(self, input_samples: int, n_classes: int, params, is_complex=False):

        super().__init__(input_samples, n_classes)

        self.num_layers = 4
        
        kernel = params['kernels']
        kernel = kernel*self.num_layers if len(kernel)==1 else kernel
        padding = (np.array(kernel)-1) / 2
        padding = [int(x) for x in padding]
        padding = np.zeros(4)
        stride = params['stride']
        stride = stride*self.num_layers if len(stride)==1 else stride
        n_channels = params['channels']
        dense_size = params['dense']
        pooling_kernel = params['pooling']
        self.IQ = 2 if is_complex else 1

        
        self.hyperparams_dict = {}
        self.hyperparams_dict['name'] = "CNN_4l_stride_1d_fft"
        self.hyperparams_dict['input_samples'] = input_samples
        self.hyperparams_dict['n_classes'] = n_classes
        self.hyperparams_dict['params'] = params
        self.hyperparams_dict['is_complex'] = is_complex
        

        # Batch x IQ x input_samples
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=n_channels[0],
            kernel_size=(1, kernel[0]),
            stride=(1, stride[0]),
            bias=True,
        )
        self.a1 = nn.ReLU()

        self.conv2 = nn.Conv2d(
            in_channels=n_channels[0],
            out_channels=n_channels[1],
            kernel_size=(1, kernel[1]),
            stride=(1, stride[1]),
            bias=True,
        )
        self.a2 = nn.ReLU()

        self.conv3 = nn.Conv2d(
            in_channels=n_channels[1],
            out_channels=n_channels[2],
            kernel_size=(1, kernel[2]),
            stride=(1, stride[2]),
            bias=True,
        )
        self.a3 = nn.ReLU()

        self.conv4 = nn.Conv2d(
            in_channels=n_channels[2],
            out_channels=n_channels[3],
            kernel_size=(1, kernel[3]),
            stride=(1, stride[3]),
            bias=True,
        )
        self.a4 = nn.ReLU()

        # Flatten the input layer down to 1-d
        self.flatten = Flatten()

        output_samples = input_samples * self.IQ
        for i in range(self.num_layers ):
            output_samples = math.floor( (output_samples + padding[i] * 2 - (kernel[i] - 1) - 1) / (stride[i])  + 1)
        
        features_size = output_samples * n_channels[-1]
        # Batch x Features
        self.dense1_finetuned = nn.Linear(features_size, n_classes)

    def forward(self, x):
        # Input Shape of x: Batch x 1 x 2 x 8192
        x = x.transpose(2,3).contiguous()  # Shape: Batch x 1 x 8192 x 2
        a = x.shape
        c = torch.view_as_complex(x)  # Shape (complex): Batch x 1 x 8192
        complex_fft = torch.fft.fft(c)  # Shape (complex): Batch x 1 x 8192
        fft_view_real = torch.view_as_real(complex_fft)  # Shape (real numbers): Batch x 1 x 8192 x 2
        x = fft_view_real.reshape(a[0] ,a[1], a[2]*a[3])  # Shape (real numbers): Batch x 1 x 16384
     
        x = self.conv1(x) # Shape: Batch x 4 x 4033
        x = self.a1(x)  # Shape: Batch x 4 x 4033

        x = self.conv2(x) # Shape: Batch x 8 x 1985
        x = self.a2(x) # Shape: Batch x 8 x 1985

        x = self.conv3(x)  # Shape: Batch x 12 x 985
        x = self.a3(x)  # Shape: Batch x 12 x 985

        x = self.conv4(x) # Shape: Batch x 16 x 982
        x = self.a4(x)  # Shape: Batch x 16 x 982

        x = self.flatten(x)  # Shape: Batch x 15712

        x = self.dense1_finetuned(x) # Shape: Batch x 10

        return x

    def save_hyperparameters(self, path, name="hyperparameters.yaml"):
        file_path = os.path.join(path, name)
        with open(file_path, "w") as file:
            yaml.dump(self.hyperparams_dict, file)
        pass
