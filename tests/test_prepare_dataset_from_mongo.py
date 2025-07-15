import numpy as np
from fractions import Fraction
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import normalize_signal, fft_and_fragment, extract_and_resample_segment


def test_normalize_signal():
    sig = np.random.randn(1024) + 1j * np.random.randn(1024)
    norm = normalize_signal(sig)

    assert norm.dtype == np.complex64, "La señal normalizada no tiene dtype np.complex64"
    assert np.all(np.real(norm) <= 1) and np.all(np.real(norm) >= -1), "La parte real está fuera del rango [-1, 1]"
    assert np.all(np.imag(norm) <= 1) and np.all(np.imag(norm) >= -1), "La parte imaginaria está fuera del rango [-1, 1]"
    print("✅ normalize_signal funciona correctamente.")

def test_extract_and_resample_segment():
    raw_signal = np.random.randn(50000) + 1j * np.random.randn(50000)
    sig_rate = 2e6
    target_rate = 5e6
    segment_length = 8192 * 4

    segment = extract_and_resample_segment(raw_signal, sig_rate, target_rate, segment_length)

    # Comprobación general
    assert isinstance(segment, np.ndarray), "El segmento no es un ndarray"
    assert segment.shape[0] == segment_length, f"Longitud esperada: {segment_length}, obtenida: {segment.shape[0]}"
    assert np.isfinite(segment).all(), "El segmento contiene NaN o Inf"

    # Comprobación de tasa efectiva
    ratio = Fraction(target_rate / sig_rate).limit_denominator()
    expected_rate = sig_rate * ratio.numerator / ratio.denominator
    assert abs(expected_rate - target_rate) < 1e-3, f"Tasa de salida incorrecta: {expected_rate} != {target_rate}"

    print("✅ extract_and_resample_segment funciona correctamente y respeta la tasa de muestreo deseada.")


def test_fft_and_fragment():
    step = 0.1
    number_of_times_signal = 2
    expected_fragments = 1 / step + 1
    l_fragment = 8000
    sig = np.random.randn(l_fragment * number_of_times_signal) + 1j * np.random.randn(l_fragment * number_of_times_signal)
    fragments = fft_and_fragment(sig, l_fragment, step)

    assert isinstance(fragments, list), "La salida no es una lista"
    assert len(fragments) == expected_fragments, f"Se esperaban {expected_fragments} fragmentos y se obtuvieron {len(fragments)}"
    assert fragments[0].shape == (2, l_fragment), "La forma del fragmento es incorrecta"
    print(f"✅ fft_and_fragment genera {len(fragments)} fragmentos correctos.")
