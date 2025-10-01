# sim_action_jamming.py
# ------------------------------------------------------------
# Simulación Monte Carlo de action + jamming (bloques contiguos opcionales)
# - Modos de demanda: "rho", "per_ue_fixed", "total_fixed"
# - Modos de jamming: "random" (PRBs i.i.d.) o "blocks" (bloques contiguos)
# - Guarda CSV y 4 PNGs en carpetas nombradas con MODE y JAM_MODE
# ------------------------------------------------------------

import os
import csv
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

from NATWORK.scripts.src.Action.action_scheduler import SimpleScheduler
from NATWORK.scripts.src.utils.config import load_config

# ============================================================
# ===============   HIPERPARÁMETROS VISIBLES   ===============
# ============================================================

# --- Selector de experimento (demanda) ---
MODE = "rho"   # options: "rho" | "per_ue_fixed" | "total_fixed"

# --- Selector de jamming ---
JAM_MODE = "blocks"   # options: "random" | "blocks"
JAM_BLOCK_SIZE = 4    # tamaño en PRBs de cada bloque (only for JAM_MODE == "blocks")

# --- Sistema / escenario ---
NUM_PRBS_DEFAULT   = 50
USERS_LIST_DEFAULT = (5, 10, 20)
JAM_FRACS_DEFAULT  = np.linspace(0.0, 0.7, 8)
TRIALS_PER_POINT   = 200
RANDOM_SEED        = 42

# --- Carga objetivo (solo si MODE == "rho") ---
TARGET_LOAD_RHO    = 0.80  # e.g., 0.8 => in jam=0 the system is loaded ~80%

# --- Demanda por UE (if MODE == "per_ue_fixed") ---
DEMAND_MODE        = "random_uniform"      # "random_uniform" | "fixed"
DEMAND_MIN_MBPS    = 1.0
DEMAND_MAX_MBPS    = 10.0
DEMAND_FIXED_MBPS  = 10.0

# --- Demanda total (if MODE == "total_fixed") ---
TOTAL_DEMAND_MBPS  = 100.0  # total demand to split among UEs

# --- Modelo de canal (SNR por UE/PRB, en dB) ---
SNR_USER_MIN_DB    = 5.0
SNR_USER_MAX_DB    = 25.0
SNR_PRB_JITTER_STD = 1.5
SNR_CLIP_DB        = (-10.0, 40.0)

# --- Físico PRB ---
B_PRB_HZ           = 180e3  # 12 * 15 kHz

# --- Config de proyecto (rutas) ---
CONFIG_PATH        = "NATWORK/scripts/src/utils/config/config.yaml"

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
# ===============   CORE: UN ENSAYO CON SCHED   ==============
# ============================================================

def run_one_trial(num_prbs, num_users, user_rates, snr_prbs_2d, jam_mask):
    """
    Ejecuta un ensayo: scheduler asigna PRBs (descartando jammed).
    """
    assert snr_prbs_2d.shape == (num_users, num_prbs)
    sched = SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs_2d)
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
    # Añadir bloques aleatorios hasta cubrir target
    while mask.sum() < target and attempts < target * 10:
        start = rng.integers(0, num_prbs)
        # indices with wrap-around
        idxs = (np.arange(start, start + block_size) % num_prbs)
        mask[idxs] = True
        attempts += 1
    # Si hemos excedido, eso está bien; el objetivo es aproximar target.
    return mask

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
    out_dir   = os.path.join(results_base, f"SIM_ACTION_{MODE}_{JAM_MODE}_{ts}")
    figs_dir  = os.path.join(images_base,  f"SIM_ACTION_{MODE}_{JAM_MODE}_{ts}")
    ensure_dir(out_dir); ensure_dir(figs_dir)

    rows = []
    agg = {}
    jf_max = float(np.max(jam_fracs))
    box_accum = {}

    rng = np.random.default_rng(seed)

    for num_users in users_list:
        for jf in jam_fracs:
            gm_list = []
            for t in range(trials_per_point):
                # --- Canal ---
                base_snr_ues = rng.uniform(SNR_USER_MIN_DB, SNR_USER_MAX_DB, size=num_users)
                snr_prbs_2d = np.vstack([
                    base_snr_ues[u] + rng.normal(0, SNR_PRB_JITTER_STD, size=num_prbs)
                    for u in range(num_users)
                ])
                snr_prbs_2d = np.clip(snr_prbs_2d, SNR_CLIP_DB[0], SNR_CLIP_DB[1])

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

                # --- Ensayo ---
                out = run_one_trial(num_prbs, num_users, user_rates, snr_prbs_2d, jam_mask)
                gm_list.append(out["global_maintained"])

                rows.append({
                    "mode": MODE,
                    "jam_mode": JAM_MODE,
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
    # ========   PLOTS   =========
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

    # Rutas
    print("\nImágenes guardadas en:", figs_dir)
    print(" -", path_curve)
    print(" -", path_heatmap)
    print(" -", path_hist)
    if data_box:
        print(" -", path_box)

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
