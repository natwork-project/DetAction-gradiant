import os
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
import numpy as np

def plot_spectrum(signal: np.ndarray, sample_rate: float, title: str, signal_id: str, output_dir: str, fragment_idx: int = None, shift = True):
    """
    Guarda el espectro en dB de una señal compleja.
    """
    spectrum = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(signal), d=1/sample_rate)
    #print(freqs)
    if shift:
        spectrum = np.fft.fftshift(spectrum)
        freqs = np.fft.fftshift(freqs)
    
    magnitude = 20 * np.log10(np.abs(spectrum) + 1e-10)

    plt.figure(figsize=(10, 4))
    plt.plot(freqs, magnitude)
    plt.title(f"{title} - ID {signal_id}" + (f" - Fragmento {fragment_idx}" if fragment_idx is not None else ""))
    plt.xlabel("Frecuencia [Hz]")
    plt.ylabel("Magnitud [dB]")
    plt.grid(True)
    plt.tight_layout()

    filename = f"spectrum_{title.replace(' ', '_')}_{signal_id}"
    if fragment_idx is not None:
        filename += f"_frag{fragment_idx}"
    filepath = os.path.join(output_dir, filename + ".png")
    plt.savefig(filepath)
    plt.close()

def plot_spectrogram(signal: np.ndarray, sample_rate: float, title_suffix: str, sig_id: str, images_path: str, fragment_idx: int = None):
    """
    Genera y guarda un espectrograma de la señal (real).
    
    Args:
        signal (np.ndarray): Señal compleja.
        sample_rate (float): Frecuencia de muestreo en Hz.
        title_suffix (str): Texto que se añadirá al título, ej. 'Original', 'Resampleada', 'Fragmento'.
        sig_id (str): Identificador de la señal, usado en el nombre del archivo.
        images_path (str): Carpeta de salida desde config.yaml.
        fragment_idx (int, optional): Índice del fragmento si aplica. Añade sufijo al nombre.
    """
    os.makedirs(images_path, exist_ok=True)

    f, t, Sxx = spectrogram(np.real(signal), fs=sample_rate, nperseg=1024)

    title = f"{title_suffix} - ID {sig_id}"
    filename = f"spectrogram_{sig_id}_{title_suffix.lower()}"
    if fragment_idx is not None:
        title += f" - Fragmento {fragment_idx}"
        filename += f"_frag{fragment_idx}"

    save_path = os.path.join(images_path, f"{filename}.png")

    plt.figure(figsize=(10, 4))
    plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading='gouraud')
    plt.title(title)
    plt.ylabel('Frecuencia [Hz]')
    plt.xlabel('Tiempo [s]')
    plt.colorbar(label='Intensidad [dB]')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
