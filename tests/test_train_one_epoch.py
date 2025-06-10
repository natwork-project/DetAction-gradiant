import torch
from NATWORK.scripts.src.models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning

def test_cnn_forward_pass():
    input_samples = 8192
    n_classes = 2
    batch_size = 4

    params = {
        "kernels": [3, 3, 3, 3],
        "stride": [1, 2, 2, 2],
        "channels": [16, 32, 64, 128],
        #"dense": 256,
        #"pooling": [2, 2, 2, 2]
    }

    model = CNN_4l_stride_2d_fft_finetuning(
        input_samples=input_samples,
        n_classes=n_classes,
        params=params,
        is_complex=True
    )

    dummy_input = torch.randn(batch_size, 1, 2, input_samples)

    with torch.no_grad():  # 🔒 Sin backprop, más rápido y seguro para tests
        output = model(dummy_input)

    assert isinstance(output, torch.Tensor), "El output no es un tensor"
    assert output.shape == (batch_size, n_classes), \
        f"Forma incorrecta: esperado ({batch_size}, {n_classes}), obtenido {output.shape}"
