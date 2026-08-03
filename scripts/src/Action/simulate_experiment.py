from NATWORK.scripts.src.Action.action_scheduler import SimpleScheduler
import numpy as np

def path_loss_db(dist_m, f_GHz, sigma_db=4):
    d_km = dist_m/1e3
    z = np.random.randn()*sigma_db
    return 20*np.log10(d_km) + 20*np.log10(f_GHz) + 92.45 + z



if __name__ == "__main__":

    num_prbs = 50
    N_ues = 10
    area_size = 1000  # metros

    # Generar posiciones de UEs en un cuadrado de 1 km × 1 km
    ues_xy = np.random.rand(N_ues, 2) * area_size  # (m, m)
    gNB_xy = np.array([area_size/2, area_size/2]) #gNB centrada

    #Calcular SNR para cada UE
    Pt_dbm = 43
    B_prb = 180e3 # 12 subcarriers * 15kHz SCS
    NF = 7
    noise_floor = -174 + 10*np.log10(B_prb) + NF  # ≈ -99 dBm
    snr_ues = []
    for ue in ues_xy:
        dist = np.linalg.norm(ue - gNB_xy)
        pl = path_loss_db(dist, f_GHz=3.5)
        Pr = Pt_dbm - pl
        snr_ues.append(Pr - noise_floor)

    snr_ues = np.array(snr_ues)  # SNR por UE

    # SNR plana por UE (cada fila = UE; columnas = PRBs)
    snr_prbs_2d = np.vstack([
        np.full(num_prbs, snr_ues[u]) for u in range(N_ues)
    ])

    # Fijar user rates
    user_rates = np.random.uniform(5, 50, size=N_ues)  # Mbps demandados

    # Obtener prbs simulados
    jamming_mask = np.zeros(num_prbs, dtype=bool)

    #Asignar prbs a UEs
    sched = SimpleScheduler(N_ues, user_rates, num_prbs, snr_prbs_2d)
    sched.update_params(jamming_mask, N_ues, user_rates, snr_prbs_2d)
    assignments = sched.schedule()

    print("Asignaciones:")
    for u, prbs in assignments.items():
        print(f"  UE {u}: {prbs}")




