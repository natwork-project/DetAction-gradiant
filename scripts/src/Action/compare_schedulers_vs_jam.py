# compare_schedulers_vs_jam.py
# ------------------------------------------------------------
# Comparador RR / MAX / PF vs % de jamming (Monte Carlo, multi-slot)
# Lee parámetros de config_action.yaml
# ------------------------------------------------------------

import os
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.Action.topology import generate_ue_positions, get_gnb_xy
from NATWORK.scripts.src.Action.channel_models import (
    ChannelConfig, make_channel_config_from_dict, compute_snr_matrix
)
from NATWORK.scripts.src.Action.action_scheduler import SimpleScheduler, MaxThroughputScheduler, PFScheduler

# Rutas y helpers
def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# Capacidad por PRB (Shannon)
def prb_capacity_mbps_from_snr_db(snr_db, prb_bw_hz: float):
    snr_lin = 10 ** (np.asarray(snr_db) / 10.0)
    c_bits_s = prb_bw_hz * np.log2(1.0 + snr_lin)
    return c_bits_s / 1e6  # Mbps

# Jamming masks
def jam_mask_random(num_prbs, jam_frac, rng):
    return (rng.random(num_prbs) < jam_frac)

def jam_mask_blocks(num_prbs, jam_frac, block_size, rng):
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

# Capacidad sin jamming (cota superior libre de scheduler)
# Da la referencia C₀ del canal (sin jam) para un snapshot:
# suma, PRB a PRB, de la mejor capacidad entre UEs (upper bound independiente del scheduler).
def total_capacity_upper_bound_no_jam(snr_prbs_2d, prb_bw_hz: float) -> float:
    # snr_prbs_2d: (U, P) en dB
    # Capacidad por PRB si asignas ese PRB al mejor UE para ese PRB
    caps_per_prb_best = prb_capacity_mbps_from_snr_db(np.max(snr_prbs_2d, axis=0), prb_bw_hz)
    return float(np.sum(caps_per_prb_best))

# Crear scheduler
def make_scheduler(name: str, num_users: int, user_rates, num_prbs: int, snr_prbs_2d, beta: float):
    name = name.upper()
    if name == "RR":
        return SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs_2d)
    elif name == "MAX":
        return MaxThroughputScheduler(num_users, user_rates, num_prbs, snr_prbs_2d)
    elif name == "PF":
        return PFScheduler(num_users, user_rates, num_prbs, snr_prbs_2d, beta=beta)
    else:
        raise ValueError(f"Scheduler no soportado: {name}")

# Correr un slot (medir throughput):
def run_one_slot(sched, jam_mask, snr_prbs_2d, prb_bw_hz: float):
    # Actualiza estado de entrada del scheduler para este slot
    U, P = snr_prbs_2d.shape
    sched.update_params(jam_mask, U, sched.user_rates, snr_prbs_2d)
    assignments = sched.schedule()

    achieved = np.zeros(U, dtype=float)
    for u, prb_list in assignments.items():
        if len(prb_list) == 0:
            continue
        snr_db = snr_prbs_2d[u, prb_list]
        caps = prb_capacity_mbps_from_snr_db(snr_db, prb_bw_hz)
        achieved[u] = float(np.sum(caps))
    return achieved  # Mbps por UE en este slot

# Simulación Monte Carlo multi-slot (mantiene el estado PF)
def simulate_schedulers_vs_jam(config_path: str):
    cfg = load_config(project_path(config_path))

    # --- Rutas
    results_base = project_path(cfg.get("results_path", "NATWORK/scripts/results"))
    images_base  = project_path(cfg.get("images_path",  "NATWORK/Images"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"SIM_CMP_JAM_SCHED_{ts}"
    out_dir  = os.path.join(results_base, tag)
    figs_dir = os.path.join(images_base,  tag)
    ensure_dir(out_dir); ensure_dir(figs_dir)

    # --- Canal desde YAML
    channel_cfg = make_channel_config_from_dict(cfg.get("channel", {}))
    prb_bw_hz = channel_cfg.prb_bandwidth_hz

    # --- Topología / experimento
    topo = cfg.get("topology", {})
    area_size_m = float(topo.get("area_size_m", 100.0))
    gnb_xy = topo.get("gnb_xy", None)

    exp = cfg.get("experiment", {})
    n_slots   = int(exp.get("n_slots", 200))
    num_prbs  = int(exp.get("num_prbs", 150))
    num_users = int(exp.get("num_users", 10))
    seed      = int(exp.get("seed", 42))
    trials    = int(exp.get("trials_per_point", 200))

    jam = exp.get("jam", {})
    jam_mode  = jam.get("mode", "blocks")
    jam_fracs = jam.get("fracs", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    block_sz  = int(jam.get("block_size", 4))

    dem = exp.get("demand", {})
    dem_mode  = dem.get("mode", "backlogged")  # "backlogged" | "random_uniform" | "fixed"
    dem_min   = float(dem.get("min_mbps", 1.0))
    dem_max   = float(dem.get("max_mbps", 10.0))
    dem_fixed = float(dem.get("fixed_mbps", 10.0))
    dem_rho   = float(dem.get("rho", 0.80))    # (solo backlogged)
    dem_split = dem.get("split", "equal")

    sched_list = [s.upper() for s in exp.get("schedulers", ["RR", "MAX", "PF"])]
    pf_cfg = exp.get("pf", {})
    pf_beta = float(pf_cfg.get("beta", 0.1))

    rng_master = np.random.default_rng(seed)

    # Resultados: por scheduler, vector de medias y std para cada jam_frac
    stats = {name: {"mean": [], "std": []} for name in sched_list}      # % demanda
    tput_stats = {name: {"mean": [], "std": []} for name in sched_list} # throughput total

    # C0 stats (capacidad ideal física)
    c0_stats = {
        "no_jam":  {"mean": [], "std": []},   # C0_t sin aplicar jamming
        "with_jam": {"mean": [], "std": []},  # C0_t_jam usando solo PRBs libres
    }

    for jf in jam_fracs:
        pct_served_trials_per_sched = {name: [] for name in sched_list}
        Ttot_trials_per_sched = {name: [] for name in sched_list}

        # Listas para C0 medio por trial (promedio en slots)
        C0_nojam_trials = []   # referencia ideal sin jam (por slot)
        C0_jam_trials   = []   # referencia ideal con jam (por slot, solo PRBs libres)

        for _trial in range(trials):
            # --- Topología aleatoria por trial
            seed_topo = int(rng_master.integers(0, 2**31 - 1))
            ues_xy = generate_ue_positions(num_ues=num_users, area_size_m=area_size_m, seed=seed_topo)
            gxy = get_gnb_xy(area_size_m=area_size_m, gnb_xy=gnb_xy)

            # --- Slot 0 SIN jamming para estimar C0 (upper bound para construir demanda)
            snr_nojam = compute_snr_matrix(
                ues_xy=ues_xy, gnb_xy=gxy, num_prbs=num_prbs, cfg=channel_cfg, rng=rng_master
            )
            C0 = total_capacity_upper_bound_no_jam(snr_nojam, prb_bw_hz)

            # --- Construye demanda por UE
            if dem_mode == "backlogged":
                total_target = dem_rho * C0
                if dem_split == "random_dirichlet":
                    w = rng_master.random(num_users) + 1e-12
                    w = w / w.sum()
                else:
                    w = np.ones(num_users, dtype=float) / num_users
                user_rates = w * total_target
            elif dem_mode == "random_uniform":
                user_rates = rng_master.uniform(dem_min, dem_max, size=num_users)
            elif dem_mode == "fixed":
                user_rates = np.full(num_users, dem_fixed, dtype=float)
            else:
                raise ValueError(f"Demand mode no soportado: {dem_mode}")

            # --- Prepara un scheduler por algoritmo (con su estado PF independiente)
            sched_objs = {
                name: make_scheduler(name, num_users, user_rates, num_prbs, snr_nojam, beta=pf_beta)
                for name in sched_list
            }

            # --- Acumuladores de throughput medio por UE (sobre slots)
            achieved_sum = {name: np.zeros(num_users, dtype=float) for name in sched_list}

            # --- Acumuladores de C0 por slot para este trial
            C0_nojam_sum = 0.0
            C0_jam_sum   = 0.0

            # --- Bucle de slots
            for _slot in range(n_slots):
                # Canal “dinámico” por slot
                snr_u_p = compute_snr_matrix(
                    ues_xy=ues_xy, gnb_xy=gxy, num_prbs=num_prbs, cfg=channel_cfg, rng=rng_master
                )

                # Máscara de jam por slot
                if jam_mode == "random":
                    jam_mask = jam_mask_random(num_prbs, jf, rng_master)
                elif jam_mode == "blocks":
                    jam_mask = jam_mask_blocks(num_prbs, jf, block_sz, rng_master)
                else:
                    raise ValueError(f"JAM mode no soportado: {jam_mode}")

                # --- C0_t sin jam (ideal físico ignorando jam)
                C0_t = total_capacity_upper_bound_no_jam(snr_u_p, prb_bw_hz)
                C0_nojam_sum += C0_t

                # --- C0_t_jam (ideal físico considerando solo PRBs libres)
                snr_free = snr_u_p[:, ~jam_mask]  # (U, P_free)
                if snr_free.size > 0:
                    C0_t_jam = total_capacity_upper_bound_no_jam(snr_free, prb_bw_hz)
                else:
                    C0_t_jam = 0.0
                C0_jam_sum += C0_t_jam

                # Corre cada scheduler en este slot
                for name, sched in sched_objs.items():
                    slot_ach = run_one_slot(sched, jam_mask, snr_u_p, prb_bw_hz)
                    achieved_sum[name] += slot_ach

            # --- C0 medio por trial (promedio temporal sobre slots)
            C0_avg_nojam = C0_nojam_sum / float(n_slots)
            C0_avg_jam   = C0_jam_sum   / float(n_slots)
            C0_nojam_trials.append(C0_avg_nojam)
            C0_jam_trials.append(C0_avg_jam)

            # --- KPI por trial: % demanda total atendida + throughput total
            for name in sched_list:
                achieved_avg = achieved_sum[name] / float(n_slots)  # Mbps por UE (promedio temporal)
                demanded = user_rates

                # % de demanda atendida
                pct = float(np.sum(np.minimum(achieved_avg, demanded))) / float(np.sum(demanded) + 1e-12)
                pct_served_trials_per_sched[name].append(pct)

                # Throughput total en la celda
                Ttot = float(np.sum(achieved_avg))
                Ttot_trials_per_sched[name].append(Ttot)
                print(name, "pct=", pct, " Ttot=", Ttot)

        # --- Agrega (media, std) sobre trials para este jf (schedulers)
        for name in sched_list:
            # % demanda atendida
            vals_pct = np.array(pct_served_trials_per_sched[name]) * 100.0  # a %
            stats[name]["mean"].append(float(vals_pct.mean()))
            stats[name]["std"].append(float(vals_pct.std()))

            # Throughput total (Mbps)
            vals_tput = np.array(Ttot_trials_per_sched[name])
            tput_stats[name]["mean"].append(float(vals_tput.mean()))
            tput_stats[name]["std"].append(float(vals_tput.std()))

        # --- Agrega (media, std) para C0 (ideal físico)
        vals_c0_nojam = np.array(C0_nojam_trials)
        vals_c0_jam   = np.array(C0_jam_trials)
        c0_stats["no_jam"]["mean"].append(float(vals_c0_nojam.mean()))
        c0_stats["no_jam"]["std"].append(float(vals_c0_nojam.std()))
        c0_stats["with_jam"]["mean"].append(float(vals_c0_jam.mean()))
        c0_stats["with_jam"]["std"].append(float(vals_c0_jam.std()))

        print(f"Jam={jf*100:.1f}% -> " + "  ".join(
            [f"{nm}: {stats[nm]['mean'][-1]:.1f}% ±{stats[nm]['std'][-1]:.1f}%" for nm in sched_list]
        ))

    # --- Plot: % jam vs % demanda atendida (una curva por scheduler)
    xs = np.array(jam_fracs) * 100.0
    plt.figure()
    for name in sched_list:
        ys = np.array(stats[name]["mean"])
        yerr = np.array(stats[name]["std"])
        plt.plot(xs, ys, marker="o", label=name)
        plt.fill_between(xs, ys - yerr, ys + yerr, alpha=0.2)
    plt.xlabel("% de PRBs jammeados")
    plt.ylabel("% de demanda atendida (media)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(title="Scheduler")
    plt.ylim(0, 100)
    plt.tight_layout()

    curve_path = os.path.join(figs_dir, "curve_pctjam_vs_pctserved_by_scheduler.png")
    plt.savefig(curve_path, dpi=150)
    plt.close()
    print("Imagen de porcentaje de demanda guardada en:", curve_path)

    # --- Plot: % jam vs throughput total (una curva por scheduler + C0)
    xs = np.array(jam_fracs) * 100.0
    plt.figure()
    # Schedulers
    for name in sched_list:
        ys = np.array(tput_stats[name]["mean"])      # Mbps
        yerr = np.array(tput_stats[name]["std"])     # Mbps
        plt.plot(xs, ys, marker="o", label=name)
        plt.fill_between(xs, ys - yerr, ys + yerr, alpha=0.2)

    # C0 ideal sin jam (misma estadística de canal, sin aplicar máscara)
    ys_c0_nojam = np.array(c0_stats["no_jam"]["mean"])
    plt.plot(xs, ys_c0_nojam, linestyle="--", label="C0 ideal sin jam")

    # C0 ideal con jam (solo PRBs libres)
    ys_c0_jam = np.array(c0_stats["with_jam"]["mean"])
    plt.plot(xs, ys_c0_jam, linestyle=":", label="C0 ideal con jam")

    plt.xlabel("% de PRBs jammeados")
    plt.ylabel("Throughput total medio (Mbps)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(title="Scheduler / C0")
    plt.tight_layout()

    curve_path_tput = os.path.join(figs_dir, "curve_pctjam_vs_totalthroughput_by_scheduler_and_C0.png")
    plt.savefig(curve_path_tput, dpi=150)
    plt.close()
    print("Imagen de throughput guardada en:", curve_path_tput)

    return stats, curve_path, figs_dir


if __name__ == "__main__":
    CONFIG_PATH = "NATWORK/scripts/src/utils/config/config_action.yaml"
    _stats, _curve, _figs = simulate_schedulers_vs_jam(CONFIG_PATH)
