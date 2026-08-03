"""Arquitectura de la red.

Réplica exacta de `CNN_4l_stride_2d_fft_finetuning` con `use_conv_head=True`, que es
la variante con la que se entrenó el modelo desplegado. Se conserva aquí únicamente
para poder cargar los pesos `.pth` y exportarlos a ONNX: en el servidor de la xApp,
una vez exportado, PyTorch deja de hacer falta.

La cabeza convolución 1x1 + promediado global no es un detalle de implementación.
Es invariante a la posición del patrón dentro del PRB, propiedad sin la cual la red
memorizaba la posición exacta de los tonos en lugar de aprender qué es un tono, y es
además la variante exportable a acelerador hardware.
"""
from typing import Sequence

import torch
import torch.nn as nn

from .config import DetectorConfig


class JammingCNN(nn.Module):
    def __init__(self, cfg: DetectorConfig):
        super().__init__()
        p = cfg.model_params
        k: Sequence[int] = p.kernels
        s: Sequence[int] = p.stride
        c: Sequence[int] = p.channels
        pad = [(kk - 1) // 2 for kk in k]      # padding "same"

        if not cfg.use_conv_head:
            raise NotImplementedError(
                "Solo se soporta la cabeza convolucional. El modelo desplegado usa "
                "use_conv_head=true; la cabeza densa quedó descartada por memorizar "
                "la posición del patrón."
            )

        def block(cin, cout, i):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=(1, k[i]), stride=(1, s[i]),
                          padding=(0, pad[i]), bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
            )

        self.conv1, self.bn1, self.a1 = _split(block(1, c[0], 0))
        self.conv2, self.bn2, self.a2 = _split(block(c[0], c[1], 1))
        self.conv3, self.bn3, self.a3 = _split(block(c[1], c[2], 2))
        self.conv4, self.bn4, self.a4 = _split(block(c[2], c[3], 3))
        self.dropout = nn.Dropout(p=p.dropout)
        self.conv5 = nn.Conv2d(c[3], cfg.n_classes, kernel_size=(1, 1), bias=True)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.n_classes = cfg.n_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, 2, fragment_size) -> logits (batch, n_classes)."""
        x = self.a1(self.bn1(self.conv1(x)))
        x = self.a2(self.bn2(self.conv2(x)))
        x = self.a3(self.bn3(self.conv3(x)))
        x = self.a4(self.bn4(self.conv4(x)))
        x = self.dropout(x)
        x = self.conv5(x)
        x = self.gap(x)
        return x.reshape(-1, self.n_classes)


def _split(seq: nn.Sequential):
    return seq[0], seq[1], seq[2]


def load_weights(model: JammingCNN, ckpt_path: str, device: str = "cpu") -> JammingCNN:
    """Carga los pesos exigiendo correspondencia exacta.

    Se usa strict=True a propósito. Con strict=False, una discrepancia de nombres
    haría que la red arrancase con capas sin inicializar y sin aviso alguno: el
    modelo cargaría "bien" y produciría resultados sin sentido.
    """
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Los pesos no encajan con la arquitectura.\n"
            f"  Faltan en el fichero : {sorted(missing)}\n"
            f"  Sobran en el fichero : {sorted(unexpected)}"
        )
    model.eval()
    return model
