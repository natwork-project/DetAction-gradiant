# -*- coding: utf-8 -*-
"""
compare_schedulers.py
-----------------------------------------
Comparativa básica entre:
- RR  : SimpleScheduler (vuestro)
- MAX : Max-Throughput (greedy por PRB)
- PF  : Proportional Fair (greedy r_kp / Rbar_k)

Lee todo de config_action.yaml (sin parámetros por terminal).
Guarda CSV y JSON con resultados.

Requisitos de import:
- NATWORK.scripts.src.utils.config.load_config
- NATWORK.scripts.src.Action.topology.{generate_ue_positions, get_gnb_xy}
- NATWORK.scripts.src.Action.channel_models.{ChannelConfig, make_channel_config_from_dict, compute_snr_matrix}
- NATWORK.scripts.src.Action.action_scheduler.SimpleScheduler
"""

import os
import csv
import json
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt 

# ==== Imports de vuestro proyecto ====
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.Action.topology import generate_ue_positions, get_gnb_xy
from NATWORK.scripts.src.Action.channel_models import (
    ChannelConfig,
    make_channel_config_from_dict,
    compute_snr_matrix,
)
from NATWORK.scripts.src.Action.action_scheduler import SimpleScheduler

# -------------------------------------
CONFIG_ACTION_PATH = "NATWORK/scripts/src/utils/config/config_action.yaml"
B_PRB_HZ = 180e3  # consistente con el resto
EPS = 1e-12

# ===== Utilidades =====
def prb_capacity_mbps_from_snr_db(snr_db: np.ndarray, bw_prb_hz = B_PRB_HZ) -> np.ndarray:
    snr_lin = 10.0 ** (np.array(snr_db) / 10.0)
    return (bw_prb_hz * np.log2(1.0 + snr_lin)) / 1e6  # Mbps

def jain_index(x: np.ndarray) -> float:
    s = np.sum(x)
    s2 = np.sum(x ** 2)
    n = len(x)
    if n == 0:
        return 0.0
    return float((s * s) / (n * (s2 + EPS)))

def gen_jam_mask_random(num_prbs: int, jam_frac: float, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(num_prbs) < jam_frac)

def gen_jam_mask_blocks(num_prbs: int, jam_frac: float, block_size: int, rng: np.random.Generator) -> np.ndarray:
    target = int(round(jam_frac * num_prbs))
    if target <= 0:
        return np.zeros(num_prbs, dtype=bool)
    mask = np.zeros(num_prbs, dtype=bool)
    attempts = 0
    while mask.sum() < target and attempts < max(1, target * 10):
        start = rng.integers(0, num_prbs)
        idxs = (np.arange(start, start + block_size) % num_prbs)
        mask[idxs] = True
        attempts += 1
    return mask

# ===== Implementaciones locales para este script =====
def schedule_max_throughput(jam_mask: np.ndarray, snr_prbs_u_p: np.ndarray, bw_prb_hz) -> dict:
    U, P = snr_prbs_u_p.shape
    free_prbs = np.where(~jam_mask)[0]
    assign = {u: [] for u in range(U)}
    if free_prbs.size == 0:
        return assign
    caps = prb_capacity_mbps_from_snr_db(snr_prbs_u_p[:, free_prbs], bw_prb_hz)  # (U, |F|)
    best_users = np.argmax(caps, axis=0)
    for prb_idx_local, u in enumerate(best_users):
        assign[int(u)].append(int(free_prbs[prb_idx_local]))
    return assign

class PFState:
    def __init__(self, num_users: int, init_rbar: float = 1e-3):
        self.rbar = np.full(num_users, init_rbar, dtype=float)
    def update_rbar(self, achieved_per_user_mbps: np.ndarray, beta: float = 0.01):
        self.rbar = (1.0 - beta) * self.rbar + beta * achieved_per_user_mbps

def schedule_proportional_fair(jam_mask: np.ndarray,
                               snr_prbs_u_p: np.ndarray,
                               pf_state: PFState,
                               bw_prb_hz,
                               beta: float = 0.01) -> dict:
    U, P = snr_prbs_u_p.shape
    free_prbs = np.where(~jam_mask)[0]
    assign = {u: [] for u in range(U)}
    if free_prbs.size == 0:
        return assign
    caps = prb_capacity_mbps_from_snr_db(snr_prbs_u_p[:, free_prbs], bw_prb_hz)  # (U, |F|)
    denom = np.maximum(pf_state.rbar[:, None], EPS)
    metric = caps / denom
    best_users = np.argmax(metric, axis=0)
    for prb_idx_local, u in enumerate(best_users):
        assign[int(u)].append(int(free_prbs[prb_idx_local]))
    return assign

# ===== Métricas =====
def compute_slot_metrics(assignments: dict,
                         snr_prbs_u_p: np.ndarray,
                         user_demand_mbps: np.ndarray,
                         jam_mask: np.ndarray,
                         bw_prb_hz) -> dict:
    U, P = snr_prbs_u_p.shape
    achieved = np.zeros(U, dtype=float)
    used_prbs = set()
    for u, prb_list in assignments.items():
        if not prb_list:
            continue
        snr_db_for_prbs = snr_prbs_u_p[u, prb_list]
        caps_mbps = prb_capacity_mbps_from_snr_db(snr_db_for_prbs, bw_prb_hz)
        achieved[u] = float(np.sum(caps_mbps))
        used_prbs.update(prb_list)
    demanded = np.array(user_demand_mbps, dtype=float)
    served_global = float(np.sum(np.minimum(achieved, demanded)) / (np.sum(demanded) + EPS))
    jain = jain_index(achieved)
    util = float(len(used_prbs) / max(1, np.sum(~jam_mask)))
    return {
        "achieved_per_user_mbps": achieved,
        "sum_achieved_mbps": float(np.sum(achieved)),
        "jain": jain,
        "global_maintained": served_global,
        "utilization_free_prbs": util,
    }

# ===== Núcleo del experimento simple =====
def run_simple_from_yaml(cfg_action_path: str = CONFIG_ACTION_PATH):
    cfg = load_config(cfg_action_path)

    # -- Rutas --
    results_base = cfg.get("results_path", "NATWORK/scripts/results")
    images_base  = cfg.get("images_path", "NATWORK/Images")  # >>> nuevo

    # -- Canal (desde YAML) --
    ch_dict = cfg.get("channel", {})
    ch_cfg_tmp = make_channel_config_from_dict(ch_dict)

    # Fuerza tipos numéricos por si vienen como strings del YAML
    bw = float(ch_dict.get("prb_bandwidth_hz", B_PRB_HZ))
    nf = float(ch_dict.get("noise_figure_db", ch_cfg_tmp.noise_figure_db))

    ch_cfg = ChannelConfig(
        **{
            **ch_cfg_tmp.__dict__,
            "prb_bandwidth_hz": bw,
            "noise_figure_db": nf,  # opcional, por si acaso
        }
    )

    # -- Topología --
    topo = cfg.get("topology", {})
    area = float(topo.get("area_size_m", 100.0))
    gnb_xy_cfg = topo.get("gnb_xy", None)

    # -- Experimento --
    exp = cfg.get("experiment", {})
    num_prbs  = int(exp.get("num_prbs", 150))
    num_users = int(exp.get("num_users", 10))
    seed      = int(exp.get("seed", 42))
    jam       = exp.get("jam", {})
    jam_mode  = str(jam.get("mode", "blocks"))
    jam_frac  = float(jam.get("frac", 0.3))
    jam_block = int(jam.get("block_size", 4))
    demand    = exp.get("demand", {})
    demand_mode = str(demand.get("mode", "backlogged"))
    min_mbps    = float(demand.get("min_mbps", 1.0))
    max_mbps    = float(demand.get("max_mbps", 10.0))
    fixed_mbps  = float(demand.get("fixed_mbps", 10.0))
    sched_list  = list(exp.get("schedulers", ["RR", "MAX", "PF"]))
    pf_params   = exp.get("pf", {})
    pf_rbar_init = float(pf_params.get("rbar_init", 1e-3))
    pf_beta      = float(pf_params.get("beta", 0.01))

    # >>> Nuevo: nº de slots desde YAML (por defecto 1)
    n_slots   = int(exp.get("n_slots", 1))  # >>>

    rng = np.random.default_rng(seed)

    # -- Topología aleatoria reproducible --
    ues_xy = generate_ue_positions(num_ues=num_users, area_size_m=area,
                                   seed=int(rng.integers(0, 2**31 - 1)))
    gnb_xy = get_gnb_xy(area_size_m=area, gnb_xy=gnb_xy_cfg)

    # -- Demandas (constantes durante todos los slots) --
    if demand_mode == "random_uniform":
        user_rates = rng.uniform(min_mbps, max_mbps, size=num_users)
    elif demand_mode == "fixed":
        user_rates = np.full(num_users, fixed_mbps, dtype=float)
    else:  # backlogged
        user_rates = np.full(num_users, 1e9, dtype=float)

    # -- Máscara de jamming (fijamos una por campaña para aislar el efecto del PF) --
    if jam_mode == "random":
        jam_mask = gen_jam_mask_random(num_prbs, jam_frac, rng)
    elif jam_mode == "blocks":
        jam_mask = gen_jam_mask_blocks(num_prbs, jam_frac, jam_block, rng)
    else:
        raise ValueError("jam.mode desconocido (use 'random' o 'blocks').")

    # -- Acumuladores multi-slot (series y promedios) --
    per_slot = {name: {"sum": [], "jain": [], "served": [], "util": []}
                for name in ["RR", "MAX", "PF"] if name in sched_list}

    # -- Estados por scheduler --
    pf_state = PFState(num_users=num_users, init_rbar=pf_rbar_init) if "PF" in sched_list else None

    # ===== Bucle de slots =====
    for t in range(n_slots):
        # -- Canal -> SNR por UE/PRB (permitimos variación temporal con la semilla rng) --
        snr_u_p = compute_snr_matrix(ues_xy=ues_xy, gnb_xy=gnb_xy,
                                     num_prbs=num_prbs, cfg=ch_cfg, rng=rng)
        assert snr_u_p.shape == (num_users, num_prbs)

        # -- RR (vuestro)
        if "RR" in sched_list:
            rr_sched = SimpleScheduler(num_users, user_rates, num_prbs, snr_u_p)
            rr_sched.update_params(jam_mask, num_users, user_rates, snr_u_p)
            rr_assign = rr_sched.schedule()
            rr_m = compute_slot_metrics(rr_assign, snr_u_p, user_rates, jam_mask, ch_cfg.prb_bandwidth_hz)
            per_slot["RR"]["sum"].append(rr_m["sum_achieved_mbps"])
            per_slot["RR"]["jain"].append(rr_m["jain"])
            per_slot["RR"]["served"].append(rr_m["global_maintained"])
            per_slot["RR"]["util"].append(rr_m["utilization_free_prbs"])

        # -- MAX (local)
        if "MAX" in sched_list:
            max_assign = schedule_max_throughput(jam_mask, snr_u_p, ch_cfg.prb_bandwidth_hz)
            max_m = compute_slot_metrics(max_assign, snr_u_p, user_rates, jam_mask, ch_cfg.prb_bandwidth_hz)
            per_slot["MAX"]["sum"].append(max_m["sum_achieved_mbps"])
            per_slot["MAX"]["jain"].append(max_m["jain"])
            per_slot["MAX"]["served"].append(max_m["global_maintained"])
            per_slot["MAX"]["util"].append(max_m["utilization_free_prbs"])

        # -- PF (local, con estado)
        if "PF" in sched_list:
            pf_assign = schedule_proportional_fair(jam_mask, snr_u_p, pf_state,
                                                   bw_prb_hz=ch_cfg.prb_bandwidth_hz, beta=pf_beta)
            pf_m = compute_slot_metrics(pf_assign, snr_u_p, user_rates, jam_mask, ch_cfg.prb_bandwidth_hz)
            pf_state.update_rbar(pf_m["achieved_per_user_mbps"], beta=pf_beta)  # actualización de media móvil
            per_slot["PF"]["sum"].append(pf_m["sum_achieved_mbps"])
            per_slot["PF"]["jain"].append(pf_m["jain"])
            per_slot["PF"]["served"].append(pf_m["global_maintained"])
            per_slot["PF"]["util"].append(pf_m["utilization_free_prbs"])

    # -- Agregar resultados (media sobre slots) --
    results = {}
    for name in per_slot.keys():
        sums   = np.array(per_slot[name]["sum"], dtype=float)
        jains  = np.array(per_slot[name]["jain"], dtype=float)
        served = np.array(per_slot[name]["served"], dtype=float)
        utils  = np.array(per_slot[name]["util"], dtype=float)
        results[name] = {
            "sum_achieved_mbps": float(np.mean(sums)),
            "jain": float(np.mean(jains)),
            "global_maintained": float(np.mean(served)),
            "utilization_free_prbs": float(np.mean(utils)),
            "std_sum_achieved_mbps": float(np.std(sums)),
            "std_jain": float(np.std(jains)),
            "std_global_maintained": float(np.std(served)),
            "std_utilization_free_prbs": float(np.std(utils)),
        }

    # >>> Nuevo: carpeta de imágenes según nomenclatura pedida
    ts_img = datetime.now().strftime("%Y%m%d_%H%M%S")  # >>> YYYYMMDD_HHMMSS
    folder_name = f"COMP_SCH_{demand_mode}_{jam_frac:.2f}_{ts_img}"  # >>> 
    figs_dir = os.path.join(images_base, folder_name)  # >>>
    os.makedirs(figs_dir, exist_ok=True)  # >>>

    # >>> Nuevo: generación de 4 figuras de series temporales (una por métrica)
    def plot_metric(metric_key: str, ylabel: str, filename: str):
        plt.figure(figsize=(10, 4))
        x = np.arange(1, n_slots + 1, dtype=int)
        for name, style in zip(["RR", "MAX", "PF"], ["-o", "-s", "-^"]):
            if name in per_slot:
                y = np.array(per_slot[name][metric_key], dtype=float)
                plt.plot(x, y, style, linewidth=1.5, markersize=3, label=name)
        plt.xlabel("Slot")
        plt.ylabel(ylabel)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(figs_dir, filename), dpi=150)
        plt.close()

    plot_metric("sum",   "Throughput total (Mbps)", "timeseries_sum.png")        # >>>
    plot_metric("jain",  "Índice de Jain (fairness)", "timeseries_jain.png")     # >>>
    plot_metric("served","% demanda atendida (fracción)", "timeseries_served.png")  # >>>
    plot_metric("util",  "Utilización PRBs libres (fracción)", "timeseries_util.png")  # >>>

    # -- Salidas --
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(results_base, f"COMPARE_SCHED_SIMPLE_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    # CSV (medias)
    csv_path = os.path.join(out_dir, "compare_simple.csv")
    cols = ["scheduler",
            "sum_achieved_mbps", "jain", "global_maintained", "utilization_free_prbs",
            "std_sum_achieved_mbps", "std_jain", "std_global_maintained", "std_utilization_free_prbs"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name in ["RR", "MAX", "PF"]:
            if name in results:
                m = results[name]
                w.writerow({
                    "scheduler": name,
                    "sum_achieved_mbps": m["sum_achieved_mbps"],
                    "jain": m["jain"],
                    "global_maintained": m["global_maintained"],
                    "utilization_free_prbs": m["utilization_free_prbs"],
                    "std_sum_achieved_mbps": m["std_sum_achieved_mbps"],
                    "std_jain": m["std_jain"],
                    "std_global_maintained": m["std_global_maintained"],
                    "std_utilization_free_prbs": m["std_utilization_free_prbs"],
                })

    # JSON detallado (incluye timeseries por slot)
    json_path = os.path.join(out_dir, "compare_simple_details.json")
    details = {
        "config_used": {
            "cfg_action_path": CONFIG_ACTION_PATH,
            "experiment": exp,
            "topology": topo,
            "channel": ch_dict,
            "n_slots": n_slots,
        },
        "metrics_avg": results,
        "metrics_timeseries": per_slot,
        "figs_dir": figs_dir,  # >>> dónde se guardaron las imágenes
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    # Resumen (medias)
    def fmt(m):
        return (f"sum={m['sum_achieved_mbps']:.2f} Mbps (±{m['std_sum_achieved_mbps']:.2f}) | "
                f"Jain={m['jain']:.3f} (±{m['std_jain']:.3f}) | "
                f"served={m['global_maintained']*100:.1f}% (±{m['std_global_maintained']*100:.1f}%) | "
                f"util={m['utilization_free_prbs']*100:.1f}% (±{m['std_utilization_free_prbs']*100:.1f}%)")
    print("=== Compare Schedulers (simple, YAML-driven) ===")
    for name in ["RR", "MAX", "PF"]:
        if name in results:
            print(f"{name}: {fmt(results[name])}")
    print("\nCSV:", csv_path)
    print("JSON:", json_path)
    print("IMAGES DIR:", figs_dir)  # >>>

    return csv_path, json_path

if __name__ == "__main__":
    run_simple_from_yaml(CONFIG_ACTION_PATH)
