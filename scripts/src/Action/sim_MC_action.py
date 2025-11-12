# sim_MC_jamming.py
# ------------------------------------------------------------
# Simulación Monte Carlo de action + jamming (bloques contiguos opcionales)
# - Modos de demanda: "rho", "per_ue_fixed", "total_fixed"
# - Modos de jamming: "random" (PRBs i.i.d.) o "blocks" (bloques contiguos)
# - Guarda CSV y PNGs en carpetas nombradas con MODE y JAM_MODE
# - Guarda 2 imágenes de máscara de PRBs (mid + max) con colores
# - Guarda 2 imágenes de SNR por PRB (mid + max) con máscara superpuesta
# ------------------------------------------------------------

import os
import csv
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from NATWORK.scripts.src.Action.action_scheduler import SimpleScheduler, MaxThroughputScheduler, PFScheduler
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.Action.topology import generate_ue_positions, get_gnb_xy
from NATWORK.scripts.src.Action.channel_models import ChannelConfig, make_channel_config_from_dict, compute_snr_matrix


# ============================================================
# ===============   HIPERPARÁMETROS VISIBLES   ===============
# ============================================================

# --- Selector de experimento (demanda) ---
MODE = "rho"   # options: "rho" | "per_ue_fixed" | "total_fixed"

# --- Selector de scheduler ---
SCHEDULER = "RR"          # opciones: "RR" | "MAX" | "PF"
PF_BETA   = 0.03          # solo aplica si SCHEDULER == "PF"

# --- Selector de jamming ---
JAM_MODE = "blocks"   # options: "random" | "blocks"
JAM_BLOCK_SIZE = 4    # tamaño en PRBs de cada bloque (solo para JAM_MODE == "blocks")

# --- Sistema / escenario ---
NUM_PRBS_DEFAULT   = 150
USERS_LIST_DEFAULT = (5, 10, 20)
JAM_FRACS_DEFAULT  = np.linspace(0.0, 0.7, 8)  # orden ascendente
TRIALS_PER_POINT   = 200
RANDOM_SEED        = 42

# --- Carga objetivo (solo si MODE == "rho") ---
TARGET_LOAD_RHO    = 0.80  # p.ej., 0.8 => en jam=0 la curva ~80%

# --- Demanda por UE (si MODE == "per_ue_fixed") ---
DEMAND_MODE        = "random_uniform"      # "random_uniform" | "fixed"
DEMAND_MIN_MBPS    = 1.0
DEMAND_MAX_MBPS    = 10.0
DEMAND_FIXED_MBPS  = 10.0

# --- Demanda total (si MODE == "total_fixed") ---
TOTAL_DEMAND_MBPS  = 100.0  # total a repartir entre UEs

# --- Topología básica ---
AREA_SIZE_M        = 100.0
GNB_XY             = None     # None => centro del cuadrado (L/2, L/2)

# --- Modelo de canal (SNR por UE/PRB, en dB) ---
SNR_USER_MIN_DB    = 5.0
SNR_USER_MAX_DB    = 25.0
SNR_PRB_JITTER_STD = 1.5
SNR_CLIP_DB        = (-10.0, 40.0)

# --- Cómo agregar SNR de los UEs para el plot SNR+mask ---
SNR_AGG_KIND       = "max"  # "mean" | "max"

# --- Físico PRB ---
B_PRB_HZ           = 180e3  # 12 * 15 kHz

# --- Config de proyecto (rutas) ---
CONFIG_PATH        = "NATWORK/scripts/src/utils/config/config_action.yaml"

# ============================================================
# ==================   UTILIDADES / RUTAS   ==================
# ============================================================

def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# ============================================================
# ============   CAPACIDAD POR PRB (Shannon ideal)   =========
# ============================================================

def prb_capacity_mbps_from_snr_db(snr_db):
    snr_lin = 10 ** (np.array(snr_db) / 10.0)
    C_bits_per_s = B_PRB_HZ * np.log2(1.0 + snr_lin)
    return C_bits_per_s / 1e6  # Mbps

# ============================================================
# ============   Escoge el tipo de scheduler  =========
# ============================================================
def make_scheduler(name, num_users, user_rates, num_prbs, snr_prbs, pf_beta=0.03):
    name = name.upper()
    if name == "RR":
        return SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs)
    elif name == "MAX":
        return MaxThroughputScheduler(num_users, user_rates, num_prbs, snr_prbs)
    elif name == "PF":
        return PFScheduler(num_users, user_rates, num_prbs, snr_prbs, beta=pf_beta)
    else:
        raise ValueError(f"Scheduler no soportado: {name}")

# ============================================================
# ===============   CORE: UN ENSAYO CON SCHED   ==============
# ============================================================

def run_one_trial(num_prbs, num_users, user_rates, snr_prbs_2d, jam_mask, sched_name=SCHEDULER, pf_beta=PF_BETA):
    """
    Ejecuta un ensayo: scheduler asigna PRBs (descartando jammed).
    """
    assert snr_prbs_2d.shape == (num_users, num_prbs)
    sched = make_scheduler(sched_name, num_users, user_rates, num_prbs, snr_prbs_2d, pf_beta)
    sched.update_params(jam_mask, num_users, user_rates, snr_prbs_2d)
    assignments = sched.schedule()

    achieved = np.zeros(num_users, dtype=float)
    for ue, prb_list in assignments.items():
        if len(prb_list) == 0:
            continue
        snr_db_for_prbs = snr_prbs_2d[ue, prb_list]
        caps_mbps = prb_capacity_mbps_from_snr_db(snr_db_for_prbs)
        achieved[ue] = float(np.sum(caps_mbps))

    demanded = np.array(user_rates, dtype=float)
    maintained_user = np.minimum(achieved / (demanded + 1e-12), 1.0)
    global_maintained = np.sum(np.minimum(achieved, demanded)) / (np.sum(demanded) + 1e-12)
    percent_prbs_jammed = 100.0 * (jam_mask.sum() / float(num_prbs))

    return {
        "percent_prbs_jammed": percent_prbs_jammed,
        "global_maintained": float(global_maintained),
        "maintained_user": maintained_user,
        "achieved_mbps": achieved,
        "demanded_mbps": demanded,
        "scheduler": sched_name,      # <-- útil para CSV
        "pf_beta": float(pf_beta) if sched_name.upper()=="PF" else None
    }

# ============================================================
# =========   CAPACIDAD SIN JAM (para MODE == "rho")   =======
# ============================================================

def estimate_total_capacity_no_jam(num_prbs, num_users, snr_prbs_2d):
    """
    Estima capacidad total sin jamming for given channel by driving demands very large.
    """
    huge = 1e9
    user_rates_huge = np.full(num_users, huge, dtype=float)
    no_jam_mask = np.zeros(num_prbs, dtype=bool)
    out = run_one_trial(num_prbs, num_users, user_rates_huge, snr_prbs_2d, no_jam_mask)
    return float(np.sum(out["achieved_mbps"]))

# ============================================================
# ==============   GENERAR MÁSCARA DE JAMMING   =============
# ============================================================

def generate_jamming_mask_random(num_prbs, jam_frac, rng):
    """PRBs independientes con probabilidad jam_frac."""
    return (rng.random(num_prbs) < jam_frac)

def generate_jamming_mask_blocks(num_prbs, jam_frac, block_size, rng):
    """
    Genera una máscara con bloques contiguos (wrap-around permitido).
    Intenta alcanzar aproximadamente jam_frac * num_prbs jammeados.
    """
    target = int(round(jam_frac * num_prbs))
    if target <= 0:
        return np.zeros(num_prbs, dtype=bool)
    mask = np.zeros(num_prbs, dtype=bool)
    attempts = 0
    # Añadir bloques aleatorios hasta cubrir target (pueden solaparse)
    while mask.sum() < target and attempts < max(1, target * 10):
        start = rng.integers(0, num_prbs)
        idxs = (np.arange(start, start + block_size) % num_prbs)
        mask[idxs] = True
        attempts += 1
    return mask

# ============================================================
# ===================   FUNCIONES DE PLOT   ==================
# ============================================================

def save_mask_plot(mask, label, outpath):
    """
    Dibuja la máscara jam/libre con colores discretos y guarda PNG.
    """
    m = mask.astype(int)[np.newaxis, :]  # 1xP
    cmap = ListedColormap(["#1f77b4", "#d62728"])  # azul=libre(0), rojo=jam(1)
    plt.figure(figsize=(10, 1.6))
    plt.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    plt.yticks([0], [label])
    plt.xticks(
        ticks=np.linspace(0, m.shape[1]-1, min(m.shape[1], 11), dtype=int),
        labels=[str(int(x)) for x in np.linspace(0, m.shape[1]-1, min(m.shape[1], 11))]
    )
    plt.xlabel("Índice de PRB")
    plt.title(f"Máscara de jamming — {label} (azul=libre, rojo=jam)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def save_snr_with_mask_plot(snr_prbs_2d, mask, label, outpath, agg_kind="mean"):
    """
    Dibuja SNR agregada por PRB como un mapa de calor (1xP) y superpone la máscara de jamming.
    agg_kind: "mean" o "max" sobre el eje de UEs.
    - SNR agregada se muestra con colormap ("viridis").
    - PRBs jammeados se pintan en rojo translúcido (alpha ~0.55).
    - Además, se dibuja un borde rojo alrededor de bloques contiguos jammeados (muy visible).
    """
    # === 1. Agregar SNR por PRB ===
    if agg_kind == "mean":
        snr_agg = snr_prbs_2d.mean(axis=0)  # (P,)
        agg_name = "media"
    elif agg_kind == "max":
        snr_agg = snr_prbs_2d.max(axis=0)   # (P,)
        agg_name = "máximo"
    else:
        raise ValueError("agg_kind debe ser 'mean' o 'max'")

    # === 2. Crear figura base ===
    plt.figure(figsize=(12, 2.4))
    im = plt.imshow(snr_agg[np.newaxis, :], aspect="auto", cmap="viridis")
    cbar = plt.colorbar(im)
    cbar.set_label(f"SNR {agg_name} por PRB (dB)")

    # === 3. Superponer capa roja translúcida donde jam=True ===
    jam_alpha = np.where(mask, 0.55, 0.0).astype(float)  # alpha más alto para destacar
    overlay = np.zeros((1, mask.size, 4))
    overlay[..., 0] = 1.0   # canal rojo
    overlay[..., 3] = jam_alpha
    plt.imshow(overlay, aspect="auto")

    # === 4. Dibujar borde rojo alrededor de tramos contiguos jammeados ===
    def contiguous_runs(b):
        """Devuelve lista de (start, length) para runs de True consecutivos en un array booleano."""
        runs = []
        i, n = 0, len(b)
        while i < n:
            if b[i]:
                j = i
                while j < n and b[j]:
                    j += 1
                runs.append((i, j - i))
                i = j
            else:
                i += 1
        return runs

    for start, length in contiguous_runs(mask):
        # Rectangle: esquina inferior izquierda en (x=start-0.5, y=-0.5)
        # width=length PRBs, height=1 fila (porque la imagen es 1xP)
        rect = Rectangle((start - 0.5, -0.5), width=length, height=1.0,
                         fill=False, edgecolor="red", linewidth=1.5)
        plt.gca().add_patch(rect)

    # === 5. Ejes, ticks y título ===
    plt.yticks([0], [label])
    xticks = np.linspace(0, mask.size-1, min(mask.size, 11), dtype=int)
    plt.xticks(xticks, [str(int(x)) for x in xticks])
    plt.xlabel("Índice de PRB")
    plt.title(f"SNR {agg_name} por PRB con jamming (rojo) — {label}")

    # === 6. Añadir leyenda para indicar qué significa el rojo ===
    jam_patch = Line2D([0], [0], color="red", lw=6, alpha=0.55)
    plt.legend([jam_patch], ["PRB jammeado"], loc="upper right", framealpha=0.9)

    # === 7. Guardar y cerrar ===
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def save_snr_per_ue_plot(snr_prbs_2d, ue_index, label, outpath):
    """
    Dibuja la SNR por PRB para un UE concreto (sin overlay de jamming).

    Args:
        snr_prbs_2d: np.ndarray con shape (num_users, num_prbs)
        ue_index: int, índice del UE a visualizar
        label: str, texto que aparecerá en el título
        outpath: str, ruta completa del archivo PNG a guardar
    """
    num_users, num_prbs = snr_prbs_2d.shape
    if ue_index < 0 or ue_index >= num_users:
        raise ValueError(f"Índice de UE fuera de rango: {ue_index} (num_users={num_users})")

    # === 1. Extraer SNR del UE ===
    snr_ue = snr_prbs_2d[ue_index, :]  # (P,)

    # === 2. Crear figura ===
    plt.figure(figsize=(12, 3))
    plt.plot(np.arange(num_prbs), snr_ue, color="#1f77b4", linewidth=1.8)
    plt.fill_between(np.arange(num_prbs), snr_ue, alpha=0.15, color="#1f77b4")

    # === 3. Etiquetas y estilo ===
    plt.xlabel("Índice de PRB")
    plt.ylabel("SNR (dB)")
    plt.title(f"SNR por PRB — UE {ue_index} ({label})")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    # === 4. Guardar figura ===
    plt.savefig(outpath, dpi=150)
    plt.close()

# ============================================================
# ==============   EXPERIMENTOS + PLOTS (PNG)   =============
# ============================================================

def experiment_and_plots(
    config_path: str = CONFIG_PATH,
    num_prbs: int = NUM_PRBS_DEFAULT,
    users_list=USERS_LIST_DEFAULT,
    jam_fracs=JAM_FRACS_DEFAULT,
    trials_per_point: int = TRIALS_PER_POINT,
    demand_mode: str = DEMAND_MODE,
    seed: int = RANDOM_SEED,
):
    # --- Rutas y ficheros (incluimos MODE y JAM_MODE en el nombre) ---
    cfg = load_config(project_path(config_path))
    results_base = project_path(cfg.get("results_path", "NATWORK/scripts/results"))
    images_base  = project_path(cfg.get("images_path",  "NATWORK/Images"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"SIM_MC_{MODE}_{JAM_MODE}_{SCHEDULER}_{ts}"
    out_dir  = os.path.join(results_base, tag)
    figs_dir = os.path.join(images_base,  tag)
    ensure_dir(out_dir); ensure_dir(figs_dir)

    # Config del canal desde YAML (sección "channel") + asegurar prb_bandwidth_hz consistente
    channel_cfg = make_channel_config_from_dict(cfg.get("channel", {}))
    # Fuerza que el ancho por PRB case con el simulador actual
    channel_cfg = ChannelConfig(
        **{**channel_cfg.__dict__, "prb_bandwidth_hz": B_PRB_HZ}
    )

    rows = []
    agg = {}
    jf_max = float(np.max(jam_fracs))
    mid_index = len(jam_fracs) // 2
    jf_mid = float(jam_fracs[mid_index])

    box_accum = {}

    # Guardaremos (del primer trial) snr y mask para jf_mid y jf_max
    mask_example_mid = None
    mask_example_max = None
    snr_example_mid = None
    snr_example_max = None

    rng = np.random.default_rng(seed)

    for num_users in users_list:
        for jf in jam_fracs:
            gm_list = []
            for t in range(trials_per_point):
                # --- Topología por ensayo ---
                # Semilla distinta por ensayo para reproducibilidad y diversidad espacial
                seed_topo = int(rng.integers(0, 2**31 - 1))
                ues_xy = generate_ue_positions(num_ues=num_users, area_size_m=AREA_SIZE_M, seed=seed_topo)
                gnb_xy = get_gnb_xy(area_size_m=AREA_SIZE_M, gnb_xy=GNB_XY)

                # --- Canal físico -> SNR por UE y PRB ---
                # Pasamos "rng" de la simulación para que shadowing/jitter cambien por ensayo de forma controlada
                snr_prbs_2d = compute_snr_matrix(
                    ues_xy=ues_xy,
                    gnb_xy=gnb_xy,
                    num_prbs=num_prbs,
                    cfg=channel_cfg,
                    rng=rng,
                )

                # --- Demanda según MODE ---
                if MODE == "per_ue_fixed":
                    if demand_mode == "random_uniform":
                        user_rates = rng.uniform(DEMAND_MIN_MBPS, DEMAND_MAX_MBPS, size=num_users)
                    else:
                        user_rates = np.full(num_users, DEMAND_FIXED_MBPS, dtype=float)

                elif MODE == "total_fixed":
                    weights = rng.random(num_users) + 1e-12
                    weights /= weights.sum()
                    user_rates = weights * TOTAL_DEMAND_MBPS

                elif MODE == "rho":
                    if demand_mode == "random_uniform":
                        user_rates_raw = rng.uniform(DEMAND_MIN_MBPS, DEMAND_MAX_MBPS, size=num_users)
                    else:
                        user_rates_raw = np.full(num_users, DEMAND_FIXED_MBPS, dtype=float)
                    total_capacity_no_jam = estimate_total_capacity_no_jam(num_prbs, num_users, snr_prbs_2d)
                    target_total = TARGET_LOAD_RHO * total_capacity_no_jam
                    scale = target_total / (user_rates_raw.sum() + 1e-12)
                    user_rates = user_rates_raw * scale
                else:
                    raise ValueError(f"MODE no soportado: {MODE}")

                # --- Generar máscara de jamming según JAM_MODE ---
                if JAM_MODE == "random":
                    jam_mask = generate_jamming_mask_random(num_prbs, jf, rng)
                elif JAM_MODE == "blocks":
                    jam_mask = generate_jamming_mask_blocks(num_prbs, jf, JAM_BLOCK_SIZE, rng)
                else:
                    raise ValueError(f"JAM_MODE no soportado: {JAM_MODE}")

                # Guardar ejemplo (primer trial) para jf_mid y jf_max
                if t == 0 and jf == jf_mid and mask_example_mid is None:
                    mask_example_mid = jam_mask.copy()
                    snr_example_mid = snr_prbs_2d.copy()
                if t == 0 and jf == jf_max and mask_example_max is None:
                    mask_example_max = jam_mask.copy()
                    snr_example_max = snr_prbs_2d.copy()

                # --- Ensayo ---
                out = run_one_trial(num_prbs, num_users, user_rates, snr_prbs_2d, jam_mask,
                    sched_name=SCHEDULER, pf_beta=PF_BETA)
                gm_list.append(out["global_maintained"])

                rows.append({
                    "mode": MODE,
                    "jam_mode": JAM_MODE,
                    "scheduler": SCHEDULER,                 # <-- nuevo
                    "pf_beta": PF_BETA if SCHEDULER=="PF" else "",  # <-- por comodidad
                    "num_users": num_users,
                    "jam_frac": jf,
                    "trial": t,
                    "percent_prbs_jammed": out["percent_prbs_jammed"],
                    "global_maintained": out["global_maintained"],
                    "sum_demand_mbps": float(out["demanded_mbps"].sum()),
                    "sum_achieved_mbps": float(out["achieved_mbps"].sum()),
                })

                if jf == jf_max:
                    key = (num_users, jf_max)
                    box_accum.setdefault(key, []).extend(out["maintained_user"].tolist())

            agg[(num_users, jf)] = gm_list
            mean_g = float(np.mean(gm_list)); std_g = float(np.std(gm_list))
            print(f"[MODE={MODE} JAM={JAM_MODE}] U={num_users:>3} Jam={jf*100:5.1f}% -> "
                  f"Atendida media={mean_g*100:5.1f}% (±{std_g*100:4.1f}%)")

    # --- Guardar CSV ---
    cfg = load_config(project_path(config_path))
    results_base = project_path(cfg.get("results_path", "NATWORK/scripts/results"))
    csv_path = os.path.join(out_dir, "sim_rows.csv")
    if rows:
        keys = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
        print("CSV guardado en:", csv_path)
    else:
        print("[WARN] No hay filas para CSV")

    # ============================
    # ========== PLOTS ===========
    # ============================

    # 1) Curvas: % PRBs jammeados vs % demanda atendida (media)
    plt.figure()
    for U in users_list:
        xs_pct, ys_pct, yerr_pct = [], [], []
        for jf in jam_fracs:
            vals = np.array(agg[(U, jf)])          # 0..1
            xs_pct.append(jf * 100.0)              # %
            ys_pct.append(np.mean(vals) * 100.0)   # %
            yerr_pct.append(np.std(vals) * 100.0)  # %
        xs = np.array(xs_pct); ys = np.array(ys_pct); yerr = np.array(yerr_pct)
        plt.plot(xs, ys, marker="o", label=f"Nº de usuarios = {U}")
        plt.fill_between(xs, ys - yerr, ys + yerr, alpha=0.2)
    plt.xlabel("% de PRBs jammeados")
    plt.ylabel("% de demanda atendida (media)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.ylim(0, 100)
    plt.tight_layout()
    path_curve = os.path.join(figs_dir, f"curve_{MODE}_{JAM_MODE}_pctjam_vs_pctserved.png")
    plt.savefig(path_curve, dpi=150)

    # 2) Heatmap: jam_frac x num_users -> media % atendida
    mat = np.zeros((len(users_list), len(jam_fracs)), dtype=float)
    for iU, U in enumerate(users_list):
        for jJ, jf in enumerate(jam_fracs):
            mat[iU, jJ] = np.mean(agg[(U, jf)]) * 100.0
    plt.figure()
    im = plt.imshow(mat, aspect="auto", origin="lower")
    cbar = plt.colorbar(im); cbar.set_label("% de demanda atendida (media)")
    plt.xticks(np.arange(len(jam_fracs)), [f"{jf*100:.0f}%" for jf in jam_fracs], rotation=45)
    plt.yticks(np.arange(len(users_list)), [f"{U}" for U in users_list])
    plt.xlabel("% de PRBs jammeados")
    plt.ylabel("Nº de usuarios")
    plt.title(f"Demanda atendida (media) — modo: {MODE}  jamming: {JAM_MODE}")
    plt.tight_layout()
    path_heatmap = os.path.join(figs_dir, f"heatmap_{MODE}_{JAM_MODE}_pctserved.png")
    plt.savefig(path_heatmap, dpi=150)

    # 3) Histograma: distribución en jam_frac máximo
    vals_hist_pct = []
    for U in users_list:
        vals_hist_pct.extend(np.array(agg[(U, jf_max)]) * 100.0)
    plt.figure()
    plt.hist(vals_hist_pct, bins=20)
    plt.xlabel("% de demanda atendida (global)")
    plt.ylabel("Frecuencia")
    plt.title(f"Distribución para {int(jf_max*100)}% PRBs jammeados — {JAM_MODE}")
    plt.tight_layout()
    path_hist = os.path.join(figs_dir, f"hist_{MODE}_{JAM_MODE}_pctserved_at_{int(jf_max*100)}pctjam.png")
    plt.savefig(path_hist, dpi=150)

    # 4) Boxplot: % atendida por usuario (equidad) en jam_frac máximo
    data_box, labels_box = [], []
    for U in users_list:
        key = (U, jf_max)
        if key in box_accum and len(box_accum[key]) > 0:
            data_box.append(np.array(box_accum[key]) * 100.0)
            labels_box.append(f"U={U}")
    if data_box:
        plt.figure()
        plt.boxplot(data_box, tick_labels=labels_box, showfliers=False)
        plt.ylabel("% de demanda atendida por usuario")
        plt.title(f"Equidad por usuario @ {int(jf_max*100)}% PRBs jammeados — {JAM_MODE}")
        plt.ylim(0, 100)
        plt.tight_layout()
        path_box = os.path.join(figs_dir, f"box_{MODE}_{JAM_MODE}_user_pctserved_at_{int(jf_max*100)}pctjam.png")
        plt.savefig(path_box, dpi=150)

    # 5) PRB mask plots: dos imágenes (jf_mid y jf_max), con colores discretos
    if mask_example_mid is not None:
        path_mid_mask = os.path.join(figs_dir, f"prb_mask_{MODE}_{JAM_MODE}_at_{int(jf_mid*100)}pctjam.png")
        save_mask_plot(mask_example_mid, f"jam={int(jf_mid*100)}% ({JAM_MODE})", path_mid_mask)
        print("Máscara intermedia guardada en:", path_mid_mask)

    if mask_example_max is not None:
        path_max_mask = os.path.join(figs_dir, f"prb_mask_{MODE}_{JAM_MODE}_at_{int(jf_max*100)}pctjam.png")
        save_mask_plot(mask_example_max, f"jam={int(jf_max*100)}% ({JAM_MODE})", path_max_mask)
        print("Máscara máxima guardada en:", path_max_mask)

    # 6) SNR+mask plots: dos imágenes (jf_mid y jf_max), SNR agregada + overlay de jamming
    if mask_example_mid is not None and snr_example_mid is not None:
        path_mid_snr = os.path.join(
            figs_dir,
            f"prb_snr_{SNR_AGG_KIND}_{MODE}_{JAM_MODE}_at_{int(jf_mid*100)}pctjam.png"
        )
        save_snr_with_mask_plot(snr_example_mid, mask_example_mid,
                                f"jam={int(jf_mid*100)}% ({JAM_MODE})",
                                path_mid_snr, agg_kind=SNR_AGG_KIND)
        print("SNR+mask intermedio guardado en:", path_mid_snr)

    if mask_example_max is not None and snr_example_max is not None:
        path_max_snr = os.path.join(
            figs_dir,
            f"prb_snr_{SNR_AGG_KIND}_{MODE}_{JAM_MODE}_at_{int(jf_max*100)}pctjam.png"
        )
        save_snr_with_mask_plot(snr_example_max, mask_example_max,
                                f"jam={int(jf_max*100)}% ({JAM_MODE})",
                                path_max_snr, agg_kind=SNR_AGG_KIND)
        print("SNR+mask máximo guardado en:", path_max_snr)

    # === Plot adicional: SNR por PRB de un UE concreto (para validar TDL) ===
    ue_idx = 0  # o el que quieras visualizar
    path_mid_snr_ue = os.path.join(figs_dir, f"snr_per_ue{ue_idx}.png")
    save_snr_per_ue_plot(snr_prbs_2d = snr_example_mid, ue_index = ue_idx, label = "", outpath = path_mid_snr_ue)
    print(f"SNR por PRB del UE {ue_idx} guardado en:", path_mid_snr_ue)

    # Rutas
    print("\nImágenes guardadas en:", figs_dir)
    print(" -", path_curve)
    print(" -", path_heatmap)
    print(" -", path_hist)
    if data_box:
        print(" -", path_box)
    if mask_example_mid is not None:
        print(" -", path_mid_mask)
    if mask_example_max is not None:
        print(" -", path_max_mask)
    if mask_example_mid is not None and snr_example_mid is not None:
        print(" -", path_mid_snr)
    if mask_example_max is not None and snr_example_max is not None:
        print(" -", path_max_snr)

    return csv_path, figs_dir

# ============================================================
# =========================  MAIN  ===========================
# ============================================================

if __name__ == "__main__":
    _ = experiment_and_plots(
        config_path=CONFIG_PATH,
        num_prbs=NUM_PRBS_DEFAULT,
        users_list=USERS_LIST_DEFAULT,
        jam_fracs=JAM_FRACS_DEFAULT,
        trials_per_point=TRIALS_PER_POINT,
        demand_mode=DEMAND_MODE,
        seed=RANDOM_SEED,
    )
