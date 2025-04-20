import numpy as np
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import normalize_signal, fft_and_fragment

def test_normalize_signal():
    sig = np.random.randn(1024) + 1j * np.random.randn(1024)
    norm = normalize_signal(sig)
    assert norm.dtype == np.complex64
    assert np.all(np.real(norm) <= 1) and np.all(np.real(norm) >= -1)
    assert np.all(np.imag(norm) <= 1) and np.all(np.imag(norm) >= -1)
    print("✅ normalize_signal funciona correctamente.")

def test_fft_and_fragment():
    sig = np.random.randn(8192 * 2) + 1j * np.random.randn(8192 * 2)
    fragments = fft_and_fragment(sig, 8192)
    assert isinstance(fragments, list)
    assert fragments[0].shape == (2, 8192)
    print(f"✅ fft_and_fragment genera {len(fragments)} fragmentos correctos.")

if __name__ == "__main__":
    test_normalize_signal()
    test_fft_and_fragment()
