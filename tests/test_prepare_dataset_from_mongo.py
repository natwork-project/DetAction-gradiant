import numpy as np
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import normalize_signal, fft_and_fragment


def test_normalize_signal():
    sig = np.random.randn(1024) + 1j * np.random.randn(1024)
    norm = normalize_signal(sig)

    assert norm.dtype == np.complex64, "La señal normalizada no tiene dtype np.complex64"
    assert np.all(np.real(norm) <= 1) and np.all(np.real(norm) >= -1), "La parte real está fuera del rango [-1, 1]"
    assert np.all(np.imag(norm) <= 1) and np.all(np.imag(norm) >= -1), "La parte imaginaria está fuera del rango [-1, 1]"
    print("✅ normalize_signal funciona correctamente.")


def test_fft_and_fragment():
    sig = np.random.randn(8192 * 2) + 1j * np.random.randn(8192 * 2)
    fragments = fft_and_fragment(sig, 8192)

    assert isinstance(fragments, list), "La salida no es una lista"
    assert len(fragments) == 2, f"Se esperaban 2 fragmentos y se obtuvieron {len(fragments)}"
    assert fragments[0].shape == (2, 8192), "La forma del fragmento es incorrecta"
    print(f"✅ fft_and_fragment genera {len(fragments)} fragmentos correctos.")
