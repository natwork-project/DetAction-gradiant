"""Parámetros del detector.

Los valores por defecto son los de `config_lab_synth.yaml`, con los que se entrenó
`best_model.pth` (MLflow 9dcfc310). Cambiar cualquiera de ellos invalida el modelo:
la rejilla de PRB, la normalización y el tamaño de fragmento son parte del contrato
entre el preprocesado y los pesos.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json


@dataclass(frozen=True)
class ModelParams:
    kernels: List[int] = field(default_factory=lambda: [3, 3, 3, 3])
    stride: List[int] = field(default_factory=lambda: [2, 2, 2, 2])
    channels: List[int] = field(default_factory=lambda: [8, 16, 32, 64])
    dropout: float = 0.3


@dataclass(frozen=True)
class DetectorConfig:
    # --- Rejilla espectral. fs/nfft debe dar exactamente fragment_size bins por PRB ---
    sample_rate: float = 23_040_000.0
    nfft: int = 524_288
    hop: int = 131_072           # 75 % de solape; ver README para el modo streaming
    scs_hz: float = 30_000.0
    fragment_size: int = 8_192   # 1 PRB = 12 subportadoras x 30 kHz
    occupied_bw_hz: Optional[float] = 18_360_000.0   # 51 PRB de los 64 de la ventana

    # --- Normalización. Ambas deben coincidir con el entrenamiento ---
    norm_window_relative: bool = True   # divide cada fragmento por sqrt(mediana de la ventana)
    norm_fragments: bool = True         # z-score global con mu/sigma de entrenamiento

    # --- Modelo ---
    n_classes: int = 2
    is_complex: bool = True
    use_conv_head: bool = True
    model_params: ModelParams = field(default_factory=ModelParams)

    # --- Punto de operación (validado en laboratorio, 29-30 jul 2026) ---
    fragment_threshold: float = 0.44   # probabilidad por fragmento para que la ventana "vote"
    vote_threshold: float = 0.20       # fracción de ventanas que votan para marcar el PRB

    # --- Condición de señal presente ---
    # Se descartan las ventanas en las que la potencia dentro del canal no supera a la
    # de fuera por este margen. Es el UNICO punto de toda la cadena por el que entra
    # informacion de nivel absoluto: `norm_window_relative` divide cada ventana por la
    # mediana de potencia de sus PRB, asi que el modelo es exactamente invariante a
    # escala. Medido el 14 sep 2026: multiplicar la entrada por 0.01 o por 10 deja la
    # salida identica bit a bit.
    #
    # Por eso no puede distinguir un canal vacio de un jammer de ruido: la
    # normalizacion amplifica el ruido del receptor hasta la escala de una senal real,
    # y con la celda en reposo y esta puerta desactivada salen 28 PRB marcados (del 4
    # al 46) con severidad 1.000. NO es el espurio de continua: anular su bin, o
    # excluir el PRB central entero, no cambia el resultado.
    #
    # Medido sobre las capturas de validacion: 30-34 dB con trafico, 14 dB con solo
    # senalizacion, 15-28 dB con jammer, y 4.2 dB con la celda en reposo. El umbral
    # cae en el hueco. El precio es que un jammer de banda ancha desplazado sube la
    # guarda tanto como el canal y cruza el umbral por abajo: a -4 MHz solo pasan el
    # 48 % de las ventanas y el detector se queda ciego con el canal a 38 dB.
    # La zona de guarda debe caer FUERA del canal pero DENTRO de la banda real de la
    # fuente. Si se toma demasiado ancha se cuela la banda de rechazo del filtro de
    # remuestreo, que esta 10 dB por debajo del ruido y hace que el margen salga
    # inflado: con una fuente a 20 Msps remuestreada a 23.04, todo lo que hay por
    # encima de 10 MHz es filtro, no ruido.
    require_signal: bool = True
    signal_margin_db: float = 11.0
    guard_lo_hz: float = 9_300_000.0
    guard_hi_hz: float = 10_000_000.0
    # Segunda via para dar una ventana por ocupada, en OR con la anterior: potencia
    # absoluta en el canal por encima del suelo de ruido del receptor. Cubre el caso
    # que el cociente no puede ver -- un jammer ancho desplazado sube canal y guarda
    # a la vez y el cociente se desploma con el canal a 38 dB. Medido el 14 sep:
    # -0.4 dB en reposo frente a 32-38 dB con trafico o con jammer, o sea mas de
    # 30 dB de separacion, contra las decimas que deja el cociente.
    #
    # `noise_floor_db` se mide UNA VEZ con la celda parada (tools/probe_channel.py
    # lo imprime) y hay que volver a medirlo si cambia la ganancia del USRP o la
    # atenuacion del RF matrix: es un nivel absoluto, no se recalibra solo. A None,
    # este criterio queda desactivado y la puerta se comporta como antes.
    noise_floor_db: Optional[float] = None
    abs_margin_db: float = 20.0
    # Ventanas validas minimas para emitir un veredicto. Sin esto, una captura en la
    # que solo pasan dos ventanas daria una fraccion de votos calculada sobre dos
    # muestras, que no significa nada. A 22.8 ms por ventana, 20 son ~0.46 s.
    min_windows: int = 20
    # Y ademas una fraccion minima: el canal debe estar ocupado la mayor parte del
    # tiempo, no de forma esporadica. Una celda con solo senalizacion deja el canal
    # vacio salvo rafagas sueltas (19 % de las ventanas en las medidas de validacion),
    # y en esas ventanas el espurio de continua del receptor domina un canal por lo
    # demas vacio. Con trafico real o con un jammer pasa el 95-100 %.
    min_valid_fraction: float = 0.5

    def bins_per_prb(self) -> float:
        return (12.0 * self.scs_hz) / (self.sample_rate / self.nfft)

    def n_prb(self) -> int:
        """PRB analizados por ventana tras el recorte a la banda ocupada."""
        n_window = self.nfft // self.fragment_size
        if not self.occupied_bw_hz:
            return n_window
        return max(1, min(int(round(self.occupied_bw_hz / (12.0 * self.scs_hz))), n_window))

    def validate(self) -> None:
        b = self.bins_per_prb()
        if abs(b - self.fragment_size) > 1e-3:
            raise ValueError(
                f"Rejilla incoherente: {b:.4f} bins/PRB frente a fragment_size="
                f"{self.fragment_size}. Ajusta sample_rate, nfft o scs_hz."
            )

    def window_seconds(self) -> float:
        return self.nfft / self.sample_rate

    def hop_seconds(self) -> float:
        return self.hop / self.sample_rate

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


@dataclass(frozen=True)
class FragmentStats:
    """Media y desviación por canal, del conjunto de entrenamiento.

    Procede de `mean_var_step_1.0.json`, generado junto al dataset. Solo se usa si
    `norm_fragments` está activo — que es el caso del modelo actual.
    """
    mean_r: float
    std_r: float
    mean_i: float
    std_i: float

    @classmethod
    def from_json(cls, path: str) -> "FragmentStats":
        with open(path, "r") as f:
            d = json.load(f)
        try:
            return cls(mean_r=float(d["mean_r"]), std_r=float(d["std_r"]),
                       mean_i=float(d["mean_i"]), std_i=float(d["std_i"]))
        except KeyError as e:
            raise KeyError(
                f"Falta la clave {e} en {path}. Se esperan mean_r, std_r, mean_i, std_i."
            ) from None
