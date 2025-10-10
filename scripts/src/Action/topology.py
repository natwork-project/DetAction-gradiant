# NATWORK/scripts/src/Action/topology.py
# ------------------------------------------------------------
# Utilidades de topología 2D para simulaciones:
# - Generar posiciones de UEs en un cuadrado (0..L, 0..L)
# - Fijar gNB en el centro (o coordenada indicada)
# - Guardar un plot con gNB y UEs
# ------------------------------------------------------------

import os
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# (Opcional) si usas el config.yaml del proyecto para rutas:
try:
    from NATWORK.scripts.src.utils.config import load_config
except Exception:
    load_config = None  # el script sigue funcionando sin config


# ==========================
# ==== Hiperparámetros  ====
# ==========================
# Puedes ignorarlos si llamas a las funciones directamente desde tu script principal.
AREA_SIZE_M_DEFAULT: float = 100.0
NUM_UES_DEFAULT: int = 10
GNB_XY_DEFAULT: Tuple[float, float] = (50.0, 50.0)
RNG_SEED_DEFAULT: Optional[int] = 42

# ==========================
# ===== Utilidades I/O =====
# ==========================

def project_path(relative: str) -> str:
    """Devuelve ruta absoluta basada en PROJECT_ROOT o '.'."""
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

# ==========================
# ======  Núcleo  ==========
# ==========================

def generate_ue_positions(
    num_ues: int,
    area_size_m: float,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Posiciona UEs ~ U(0, L) × U(0, L) en metros.

    Returns:
        ues_xy: array shape (num_ues, 2) con coordenadas (x, y).
    """
    if num_ues <= 0:
        raise ValueError("num_ues debe ser > 0")
    if area_size_m <= 0:
        raise ValueError("area_size_m debe ser > 0")

    rng = np.random.default_rng(seed)
    ues_xy = rng.uniform(0.0, area_size_m, size=(num_ues, 2)).astype(float)
    return ues_xy


def get_gnb_xy(
    area_size_m: float,
    gnb_xy: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float]:
    """
    Devuelve coordenadas del gNB. Por defecto, el centro del cuadrado (L/2, L/2).
    """
    if area_size_m <= 0:
        raise ValueError("area_size_m debe ser > 0")

    if gnb_xy is None:
        cx = cy = float(area_size_m) / 2.0
        return (cx, cy)
    x, y = float(gnb_xy[0]), float(gnb_xy[1])
    if not (0.0 <= x <= area_size_m and 0.0 <= y <= area_size_m):
        raise ValueError("gnb_xy debe estar dentro del cuadrado [0, L]×[0, L].")
    return (x, y)


def plot_topology(
    ues_xy: np.ndarray,
    gnb_xy: Tuple[float, float],
    area_size_m: float,
    out_path: Optional[str] = None,
    title: Optional[str] = None,
    show_axes: bool = True,
) -> Optional[str]:
    """
    Dibuja el cuadrado (0..L, 0..L) con gNB (estrella roja) y UEs (puntos azules) y guarda PNG.

    Args:
        ues_xy: (N, 2) posiciones UEs en metros.
        gnb_xy: (2,) posición del gNB.
        area_size_m: lado del cuadrado (m).
        out_path: ruta donde guardar el PNG. Si None, no guarda a disco.
        title: título opcional para la figura.
        show_axes: si True, muestra ejes y rejilla.

    Returns:
        out_path si se guardó; None si no se guardó.
    """
    if ues_xy.ndim != 2 or ues_xy.shape[1] != 2:
        raise ValueError("ues_xy debe ser (N, 2)")
    if area_size_m <= 0:
        raise ValueError("area_size_m debe ser > 0")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    # Marco del área
    ax.set_xlim(0, area_size_m)
    ax.set_ylim(0, area_size_m)
    ax.set_aspect("equal", adjustable="box")

    # gNB
    ax.scatter([gnb_xy[0]], [gnb_xy[1]], marker="*", s=250, color="red", label="gNB")

    # UEs
    ax.scatter(ues_xy[:, 0], ues_xy[:, 1], s=35, color="blue", alpha=0.8, label="UEs")

    # Estética
    ax.set_title(title or f"Topología 2D — L={area_size_m:.0f} m")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    if show_axes:
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right")

    fig.tight_layout()

    if out_path:
        ensure_dir(os.path.dirname(out_path))
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path
    return None


def make_topology_and_plot(
    num_ues: int = NUM_UES_DEFAULT,
    area_size_m: float = AREA_SIZE_M_DEFAULT,
    gnb_xy: Optional[Tuple[float, float]] = None,
    seed: Optional[int] = RNG_SEED_DEFAULT,
    out_dir_images: Optional[str] = None,
    filename_prefix: str = "topology",
) -> Tuple[np.ndarray, Tuple[float, float], Optional[str]]:
    """
    Helper de alto nivel:
      - Genera UEs
      - Coloca gNB (centro por defecto)
      - Guarda figura en out_dir_images (si se indica)
    """
    ues_xy = generate_ue_positions(num_ues=num_ues, area_size_m=area_size_m, seed=seed)
    gnb_xy_final = get_gnb_xy(area_size_m=area_size_m, gnb_xy=gnb_xy)

    fig_path = None
    if out_dir_images is not None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(out_dir_images, f"{filename_prefix}_{int(area_size_m)}m_{num_ues}UEs_{ts}.png")
        fig_path = plot_topology(
            ues_xy=ues_xy,
            gnb_xy=gnb_xy_final,
            area_size_m=area_size_m,
            out_path=out_path,
            title=f"gNB=({gnb_xy_final[0]:.1f}, {gnb_xy_final[1]:.1f}) • {num_ues} UEs",
        )
    return ues_xy, gnb_xy_final, fig_path


# ==========================
# ====  CLI opcional    ====
# ==========================
if __name__ == "__main__":
    """
    Uso rápido (standalone):
      - Si existe config.yaml y load_config está disponible, se usa images_path del proyecto.
      - Si no, guarda en ./Images_local
    """
    # Hiperparámetros por defecto (modifica aquí o pásalos cuando importes desde tu script principal)
    area_size_m = AREA_SIZE_M_DEFAULT
    num_ues = NUM_UES_DEFAULT
    gnb_xy = GNB_XY_DEFAULT
    seed = RNG_SEED_DEFAULT

    # Directorio de imágenes
    if load_config is not None:
        try:
            cfg = load_config(project_path("NATWORK/scripts/src/utils/config/config.yaml"))
            images_base = project_path(cfg.get("images_path", "NATWORK/Images"))
        except Exception:
            images_base = project_path("NATWORK/Images")
    else:
        images_base = project_path("Images_local")

    ensure_dir(images_base)

    ues_xy, gnb_xy, fig_path = make_topology_and_plot(
        num_ues=num_ues,
        area_size_m=area_size_m,
        gnb_xy=gnb_xy,
        seed=seed,
        out_dir_images=images_base,
        filename_prefix="topology_demo",
    )

    print(f"UEs shape: {ues_xy.shape}  (primero={ues_xy[0] if len(ues_xy)>0 else '—'})")
    print(f"gNB en: {gnb_xy}")
    if fig_path:
        print("Figura guardada en:", fig_path)
    else:
        print("No se guardó figura (out_dir_images=None).")
