# sim_action_jamming.py
import os
import csv
import json
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

from NATWORK.scripts.src.Action.action_scheduler import SimpleScheduler
from NATWORK.scripts.src.utils.config import load_config

# ====== Utilidades de rutas ======
def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# ====== Modelo capacidad por PRB (Shannon ideal) ======
B_PRB = 180e3  # Hz (12 * 15kHz)

def prb_capacity_mbps_from_snr_db(snr_db):
    snr_lin = 10 ** (np.array(snr_db) / 10.0)
    C = B_PRB * np.log2(1.0 + snr_lin)  # bits/s
    return C / 1e6  # Mbps

# ====== Núcleo de un ensayo ======
def run_one_trial(num_prbs, num_users, user_rates, snr_prbs_2d, jam_mask):
    assert snr_prbs_2d.shape == (num_users, num_prbs)
    sched = SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs_2d)
    sched.update_params(jam_mask, num_users, user_rates, snr_prbs_2d)
    assignments = sched.schedule()

    achieved = np.zeros(num_users, dtype=float)
    for ue, prb_list in assignments.items():
        if len(prb_list) == 0:
            continue
        snr_db_for_prbs = snr_prbs_2d[ue, prb_list]
        caps = prb_capacity_mbps_from_snr_db(snr_db_for_prbs)
        achieved[ue] = float(np.sum(caps))

    demanded = np.array(user_rates, dtype=float)
    maintained_user = np.minimum(achieved / (demanded + 1e-12), 1.0)
    global_maintained = np.sum(np.minimum(achieved, demanded)) / (np.sum(demanded) + 1e-12)
    percent_prbs_jammed = 100.0 * (jam_mask.sum() / float(num_prbs))

    return {
        "percent_prbs_jammed": percent_prbs_jammed,
        "global_maintained": float(global_maintained),
        "maintained_user": maintained_user,      # (U,)
        "achieved_mbps": achieved,               # (U,)
        "demanded_mbps": demanded,               # (U,)
    }

# ====== Experimento con barridos y plots ======
def experiment_and_plots(
    config_path: str,
    num_prbs=50,
    users_list=(5, 10, 20),
    jam_fracs=np.linspace(0.0, 0.7, 8),
    trials_per_point=200,
    demand_mode="random_uniform",
    seed=42,
):
    # --- Cargar config para rutas ---
    cfg = load_config(project_path(config_path))
    results_base = project_path(cfg.get("results_path", "NATWORK/scripts/results"))
    images_base  = project_path(cfg.get("images_path",  "NATWORK/Images"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir   = os.path.join(results_base, f"SIM_ACTION_{ts}")
    figs_dir  = os.path.join(images_base,  f"SIM_ACTION_{ts}")
    ensure_dir(out_dir); ensure_dir(figs_dir)

    # --- Datos acumulados ---
    rows = []  # para CSV
    # para plots:
    # medias y std de global_maintained por (num_users, jam_frac)
    agg = {}  # key=(U, jf) -> list of global_maintained
    # para boxplot por usuario (en el jam_frac máximo)
    jf_max = float(np.max(jam_fracs))
    box_accum = {}  # key=(U, jf) -> list of maintained_user values (across trials y usuarios)

    rng = np.random.default_rng(seed)

    for num_users in users_list:
        for jf in jam_fracs:
            gm_list = []
            for t in range(trials_per_point):
                # SNR por UE y PRB: base aleatoria por UE + ruido leve por PRB
                base_snr_ues = rng.uniform(5, 25, size=num_users)  # dB
                snr_prbs_2d = np.vstack([
                    base_snr_ues[u] + rng.normal(0, 1.5, size=num_prbs)
                    for u in range(num_users)
                ])
                snr_prbs_2d = np.clip(snr_prbs_2d, -10.0, 40.0)

                # demandas
                if demand_mode == "random_uniform":
                    user_rates = rng.uniform(1.0, 10.0, size=num_users)  # Mbps
                else:
                    user_rates = np.full(num_users, 10.0)

                # máscara de jamming (aleatoria por PRB)
                jam_mask = (rng.random(num_prbs) < jf)

                out = run_one_trial(num_prbs, num_users, user_rates, snr_prbs_2d, jam_mask)
                gm_list.append(out["global_maintained"])

                rows.append({
                    "num_users": num_users,
                    "jam_frac": jf,
                    "trial": t,
                    "percent_prbs_jammed": out["percent_prbs_jammed"],
                    "global_maintained": out["global_maintained"],
                    "sum_demand_mbps": float(out["demanded_mbps"].sum()),
                    "sum_achieved_mbps": float(out["achieved_mbps"].sum()),
                })

                # acumular maintained_user en el jam_frac máximo para boxplot
                if jf == jf_max:
                    key = (num_users, jf_max)
                    if key not in box_accum:
                        box_accum[key] = []
                    box_accum[key].extend(out["maintained_user"].tolist())

            agg[(num_users, jf)] = gm_list
            mean_g = float(np.mean(gm_list))
            std_g  = float(np.std(gm_list))
            print(f"U={num_users:>3}  jam_frac={jf:.2f}  ->  mean={mean_g:.3f}  std={std_g:.3f}")

    # --- Guardar CSV ---
    csv_path = os.path.join(out_dir, "sim_rows.csv")
    if len(rows) > 0:
        keys = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("CSV guardado en:", csv_path)
    else:
        print("[WARN] No hay filas para CSV")

    # --- Curvas jam_frac vs mean(global_maintained) por num_users ---
    plt.figure()
    for U in users_list:
        xs, ys, yerr = [], [], []
        for jf in jam_fracs:
            vals = agg[(U, jf)]
            xs.append(jf)
            ys.append(np.mean(vals))
            yerr.append(np.std(vals))
        xs = np.array(xs); ys = np.array(ys); yerr = np.array(yerr)
        plt.plot(xs, ys, marker="o", label=f"U={U}")
        plt.fill_between(xs, ys - yerr, ys + yerr, alpha=0.2)
    plt.xlabel("Fracción de PRBs jammeados (jam_frac)")
    plt.ylabel("Fracción de tasa mantenida (media)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    path_curve = os.path.join(figs_dir, "curve_jamfrac_vs_maintained.png")
    plt.savefig(path_curve, dpi=150)

    # --- Heatmap ---
    # construir matriz (len(users_list) x len(jam_fracs)) de medias
    mat = np.zeros((len(users_list), len(jam_fracs)), dtype=float)
    for iU, U in enumerate(users_list):
        for jJ, jf in enumerate(jam_fracs):
            mat[iU, jJ] = np.mean(agg[(U, jf)])
    plt.figure()
    plt.imshow(mat, aspect="auto", origin="lower")
    plt.colorbar(label="media(fracción de tasa mantenida)")
    plt.xticks(ticks=np.arange(len(jam_fracs)), labels=[f"{jf:.2f}" for jf in jam_fracs], rotation=45)
    plt.yticks(ticks=np.arange(len(users_list)), labels=[str(U) for U in users_list])
    plt.xlabel("jam_frac")
    plt.ylabel("num_users")
    plt.title("Media de fracción de tasa mantenida")
    plt.tight_layout()
    path_heatmap = os.path.join(figs_dir, "heatmap_maintained.png")
    plt.savefig(path_heatmap, dpi=150)

    # --- Histograma de global_maintained en jam_frac máximo (sobre todos los U) ---
    vals_hist = []
    for U in users_list:
        vals_hist.extend(agg[(U, jf_max)])
    plt.figure()
    plt.hist(vals_hist, bins=20)
    plt.xlabel("global_maintained")
    plt.ylabel("Frecuencia")
    plt.title(f"Distribución (jam_frac={jf_max:.2f})")
    plt.tight_layout()
    path_hist = os.path.join(figs_dir, f"hist_maintained_at_max_jamfrac_{jf_max:.2f}.png")
    plt.savefig(path_hist, dpi=150)

    # --- Boxplot de maintained_user en jam_frac máximo por num_users ---
    data_box = []
    labels_box = []
    for U in users_list:
        key = (U, jf_max)
        if key in box_accum and len(box_accum[key]) > 0:
            data_box.append(box_accum[key])
            labels_box.append(f"U={U}")
    if len(data_box) > 0:
        plt.figure()
        plt.boxplot(data_box, labels=labels_box, showfliers=False)
        plt.ylabel("maintained_user")
        plt.title(f"Desigualdad por usuario (jam_frac={jf_max:.2f})")
        plt.tight_layout()
        path_box = os.path.join(figs_dir, f"box_maintained_user_at_max_jamfrac_{jf_max:.2f}.png")
        plt.savefig(path_box, dpi=150)

    # --- Informe de rutas ---
    print("\nImágenes guardadas en:", figs_dir)
    print(" -", path_curve)
    print(" -", path_heatmap)
    print(" -", path_hist)
    if len(data_box) > 0:
        print(" -", path_box)

    return csv_path, figs_dir

# ====== Entrypoint ======
if __name__ == "__main__":
    # Ajusta si quieres otros parámetros
    _ = experiment_and_plots(
        config_path="NATWORK/scripts/src/utils/config/config.yaml",
        num_prbs=50,
        users_list=(5, 10, 20),
        jam_fracs=np.linspace(0.0, 0.7, 8),
        trials_per_point=200,
        demand_mode="random_uniform",
        seed=42,
    )
