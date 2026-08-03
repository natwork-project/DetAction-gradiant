import numpy as np
import os, json
import yaml                      
import matplotlib.pyplot as plt 

CONFIG_ACTION_PATH = "NATWORK/scripts/src/utils/config/config_action.yaml"
EPS = 1e-9  # evita divisiones por cero

class Scheduler:
    def __init__(self, num_users, user_rates, num_prbs, snr_prbs):
        # Aquí guardas las SNRs, demandas, etc. iniciales
        self.num_users = num_users
        self.total_num_prbs = num_prbs
        self.user_rates = user_rates
        self.snr_prbs = snr_prbs
        # Inicializa jamming_mask a todo False (ningún PRB jammeado)
        self.jamming_mask = np.zeros(self.total_num_prbs, dtype=bool)

    def update_params(self, new_jamming_mask, new_num_users, new_user_rates, new_snr_prbs):
        if len(new_jamming_mask) != self.total_num_prbs:
            raise ValueError("jamming_mask tamaño incorrecto (debe ser num_prbs)")

        if len(new_user_rates) != new_num_users:
            raise ValueError("user_rates tamaño incorrecto (debe ser num_users)")

        # snr_prbs puede ser (P,) o (U,P)
        if new_snr_prbs.ndim == 1:
            if len(new_snr_prbs) != self.total_num_prbs:
                raise ValueError("snr_prbs 1D debe tener longitud = num_prbs")
        elif new_snr_prbs.ndim == 2:
            if new_snr_prbs.shape != (new_num_users, self.total_num_prbs):
                raise ValueError("snr_prbs 2D debe ser (num_users, num_prbs)")
        else:
            raise ValueError("snr_prbs debe ser 1D o 2D")

        # Si todo es correcto, actualiza los valores
        self.jamming_mask = new_jamming_mask
        self.num_users = new_num_users
        self.user_rates = new_user_rates
        self.snr_prbs = new_snr_prbs


    def schedule(self, users, prb_quality):
        # Algoritmo de asignación (Round Robin, PF, etc.)
        # Devuelve la asignación de PRBs a usuarios
        raise NotImplementedError("Subclase debe implementar schedule()")


class SimpleScheduler(Scheduler):
    def schedule(self):
        # Descartar PRBs jammeados
        available_prbs_idx = np.where(~self.jamming_mask)[0]  # Índices de PRBs no jammeados

        if len(available_prbs_idx) == 0:
            # No hay PRBs libres, no se puede asignar nada
            return {}

        # Ordenar usuarios por tasa demandada (mayor primero)
        sorted_users = np.argsort(self.user_rates)[::-1]

        # Asignar PRBs a usuarios (Round Robin sobre usuarios ordenados)
        assignments = {user: [] for user in range(self.num_users)}

        # Caso 1: snr_prbs 1D (común)
        if self.snr_prbs.ndim == 1:
            prb_snr = self.snr_prbs[available_prbs_idx]
            prbs_sorted = available_prbs_idx[np.argsort(prb_snr)[::-1]]
            for i, prb in enumerate(prbs_sorted):
                u = sorted_users[i % self.num_users]
                assignments[u].append(int(prb))
            return assignments

        # Caso 2: snr_prbs 2D (por UE y PRB)
        used = set()
        # Submatriz sólo de PRBs libres: shape (U, PRB)
        snr_sub = self.snr_prbs[:, available_prbs_idx]

        # Round Robin: para cada usuario, elige su mejor PRB libre
        keep = True
        while keep:
            keep = False
            for u in sorted_users:
                remaining_mask = np.array([p not in used for p in available_prbs_idx])
                if not remaining_mask.any():
                    break
                s = snr_sub[u, :]
                s_masked = np.where(remaining_mask, s, -np.inf)
                best_local = int(np.argmax(s_masked))
                if np.isneginf(s_masked[best_local]):
                    continue
                prb_global = int(available_prbs_idx[best_local])
                assignments[u].append(prb_global)
                used.add(prb_global)
                keep = True

        return assignments  # Diccionario: usuario -> lista de PRBs asignados

class MaxThroughputScheduler(Scheduler):
    """
    Greedy por PRB:
      Para cada PRB libre p, asigna p al usuario u que maximiza la métrica instantánea.
      Métrica por defecto: SNR (o capacidad si prefieres).
    """
    def schedule(self):
        available_prbs_idx = np.where(~self.jamming_mask)[0]
        if len(available_prbs_idx) == 0:
            return {}

        assignments = {user: [] for user in range(self.num_users)}

        if self.snr_prbs.ndim == 1:
            # No hay variación por usuario: MAX es indiferente -> RR simple para evitar sesgos
            for i, prb in enumerate(available_prbs_idx):
                u = i % self.num_users
                assignments[u].append(int(prb))
            return assignments

        # 2D (U,P): elegir para cada PRB el usuario con mejor SNR (o capacidad)
        snr_sub = self.snr_prbs[:, available_prbs_idx]  # (U, |F|)
        best_users = np.argmax(snr_sub, axis=0)         # (|F|,)
        for prb_local, u in enumerate(best_users):
            assignments[int(u)].append(int(available_prbs_idx[prb_local]))
        return assignments

class PFScheduler(Scheduler):
    """
    Proportional Fair (PF) scheduler con retroalimentación intra-slot.

    Idea básica:
      - Para cada PRB libre, asignar al usuario que maximiza:
            métrica_{u,p} = SE_{u,p} / (rbar_u + t_u)
        donde:
          * SE_{u,p} es la eficiencia espectral (o capacidad) del usuario u en el PRB p.
          * rbar_u es el throughput medio histórico (EMA) del usuario u.
          * t_u es el throughput acumulado por el usuario u dentro del slot actual (se actualiza
            cada vez que ese usuario gana un PRB).

      - Asignamos PRBs de uno en uno (greedy iterativo) y, tras cada asignación, actualizamos
        t_u del usuario ganador para que su métrica disminuya en las siguientes rondas.
        Esto evita que un único usuario se lleve “en bloque” muchos PRBs y, en la práctica,
        eleva el fairness respecto a MAX manteniendo buena eficiencia.

      - Al final del slot, actualizamos rbar con un EMA:
            rbar_u <- (1 - beta) * rbar_u + beta * t_u

    Parámetros:
      - beta (float): factor del EMA de rbar. Valores típicos: 0.01 - 0.1
    """
    def __init__(self, num_users, user_rates, num_prbs, snr_prbs, beta: float = 0.01):
        super().__init__(num_users, user_rates, num_prbs, snr_prbs)
        self.beta = float(beta)
        # Inicialización de rbar:
        # Si tenemos SNR 2D al arrancar, usamos la SE media por usuario para evitar PF≈MAX en el primer slot.
        if snr_prbs.ndim == 2 and snr_prbs.shape == (num_users, num_prbs):
            se0 = se_from_snr_db(snr_prbs)               # (U,P)
            self.rbar = np.maximum(se0.mean(axis=1), EPS) # media por usuario (>=EPS)
        else:
            self.rbar = np.full(num_users, EPS, dtype=float)

    def update_params(self, new_jamming_mask, new_num_users, new_user_rates, new_snr_prbs):
        super().update_params(new_jamming_mask, new_num_users, new_user_rates, new_snr_prbs)
        # Si cambia U, re-dimensionamos rbar. Si hay SNR 2D, re-inicializamos con su media; si no, EPS.
        if len(self.rbar) != new_num_users:
            if new_snr_prbs.ndim == 2 and new_snr_prbs.shape == (new_num_users, self.total_num_prbs):
                se0 = se_from_snr_db(new_snr_prbs)
                self.rbar = np.maximum(se0.mean(axis=1), EPS)
            else:
                self.rbar = np.full(new_num_users, EPS, dtype=float)

    def schedule(self):
        # 1) PRBs libres (no jammeados)
        free_prbs = np.where(~self.jamming_mask)[0]
        if free_prbs.size == 0:
            return {}

        assignments = {u: [] for u in range(self.num_users)}

        # Caso simple: SNR 1D (no distingue por usuario) -> “RR PF-like” (quien tenga menor rbar primero).
        if self.snr_prbs.ndim == 1:
            order = np.argsort(self.rbar)  # usuarios con menor rbar primero
            for i, p in enumerate(free_prbs):
                u = int(order[i % self.num_users])
                assignments[u].append(int(p))
            # Actualizar rbar con la SE observada en este slot (agregada por usuario)
            se_1d = se_from_snr_db(self.snr_prbs)  # (P,)
            slot_r = np.zeros(self.num_users, dtype=float)
            for u in range(self.num_users):
                if assignments[u]:
                    slot_r[u] = se_1d[assignments[u]].sum()
            self.rbar = (1.0 - self.beta) * self.rbar + self.beta * slot_r
            return assignments

        # Caso general: SNR 2D -> PF iterativo con retroalimentación intra-slot
        se = se_from_snr_db(self.snr_prbs)  # (U,P)

        # 2) Throughput acumulado temporal en el slot para cada usuario (t_u)
        temp_tput = np.zeros(self.num_users, dtype=float)

        # 3) Para romper sesgos posicionales y empates, barajamos el orden de PRBs y desempatamos aleatorio
        rng = np.random.default_rng(123)
        prb_order = free_prbs.copy()
        rng.shuffle(prb_order)

        # 4) Asignamos PRBs uno a uno
        for p in prb_order:
            # Denominador PF: rbar + throughput temporal ya ganado en el slot
            denom = np.maximum(self.rbar + temp_tput, EPS)  # (U,)
            metric = se[:, p] / denom                       # (U,)

            # Empates: elegir aleatoriamente entre los mejores
            max_val = metric.max()
            best_users = np.where(metric == max_val)[0]
            u = int(rng.choice(best_users))

            # Asignar y actualizar el throughput temporal del ganador
            assignments[u].append(int(p))
            temp_tput[u] += se[u, p]

        # 5) Al final del slot, actualizar rbar con EMA
        self.rbar = (1.0 - self.beta) * self.rbar + self.beta * temp_tput

        return assignments


def se_from_snr_db(snr_db):
    """Espectro de eficiencia aproximado: log2(1 + SNR_linear)."""
    snr_lin = np.power(10.0, snr_db / 10.0)
    return np.log2(1.0 + snr_lin)

def jain_index(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    num = np.square(np.sum(x))
    den = len(x) * np.sum(np.square(x))
    # Convención: si todo es cero (den==0), devolvemos 0.0 (equidad no definida)
    return 0.0 if den == 0.0 else float(num / den)

def load_paths_from_yaml(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    data_path    = cfg.get("data_path", "NATWORK/data")
    results_path = cfg.get("results_path", "NATWORK/scripts/results")
    images_path  = cfg.get("images_path", "NATWORK/Images")
    os.makedirs(images_path, exist_ok=True)
    return data_path, results_path, images_path

def save_scheduler_plots(slots,
                         rr_mean_tput, max_mean_tput, pf_mean_tput,
                         rr_jfi_list,  max_jfi_list,  pf_jfi_list,
                         images_path, filename="scheduler_metrics.png"):
    """Guarda una figura con (arriba) throughput medio por usuario y (abajo) JFI por slot."""
    import matplotlib.pyplot as plt
    import os
    os.makedirs(images_path, exist_ok=True)

    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Throughput medio por usuario
    axs[0].plot(slots, rr_mean_tput,  label="RR")
    axs[0].plot(slots, max_mean_tput, label="MAX")
    axs[0].plot(slots, pf_mean_tput,  label="PF")
    axs[0].set_ylabel("Eficiencia espectral media (bit/s/Hz por usuario)")
    axs[0].set_title("Evolución por slot")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend()

    # Jain Fairness Index
    axs[1].plot(slots, rr_jfi_list,  label="RR")
    axs[1].plot(slots, max_jfi_list, label="MAX")
    axs[1].plot(slots, pf_jfi_list,  label="PF")
    axs[1].set_ylabel("Jain Fairness Index")
    axs[1].set_xlabel("Slot")
    axs[1].grid(True, alpha=0.3)

    out_path = os.path.join(images_path, filename)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\n✅ Imagen guardada en: {out_path}")
    return out_path


if __name__ == "__main__":

    # --- CARGAR RUTAS DE CONFIG ---
    data_path, results_path, images_path = load_paths_from_yaml(CONFIG_ACTION_PATH)

    #1 - CARGAR OUTPUT DE INFERENCIA
    infer_meta_path = os.path.join(results_path, "INFER_20251001_120523", "metadata.json")
    with open(infer_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mask_path  = meta["arrays"]["mask_path"]
    probs_path = meta["arrays"]["probs_path"]  # opcional

    mask = np.load(mask_path).astype(bool)     # (P,) True=jamming
    # probs = np.load(probs_path).astype(np.float32)  # (P,) opcional (futuro)

    P = mask.shape[0]

    # --- Parámetros simples y reproducibles para debug ---
    num_prbs = 100
    jamming_percent = 0
    seed = 123
    num_users = 10
    n_slots = 500
    rng = np.random.default_rng(seed)
    mask = rng.random(num_prbs) < jamming_percent  # True = jamming
    #burn_in = 50 #Para el PF, tiempo que tarda en estabilizarse
    beta = 0.03 # beta alto =>reacciona más rápido, sube varianza y es menos suave. Con un canal estable usar beta [0.01,0.05], con uno dinámico [0.05,0.1]

    # Inicialización fija para el primer slot
    user_rates = np.array([8, 15, 6])
    snr_prbs = np.random.randint(5, 30, size=(num_users, num_prbs))

    rr_scheduler  = SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs) #Round Robin
    max_scheduler = MaxThroughputScheduler(num_users, user_rates, num_prbs, snr_prbs) #Max
    pf_scheduler  = PFScheduler(num_users, user_rates, num_prbs, snr_prbs, beta=0.03)  #PF

    # --- ARRAYS PARA MÉTRICAS POR SLOT ---
    rr_mean_tput, max_mean_tput, pf_mean_tput = [], [], []
    rr_jfi_list,  max_jfi_list,  pf_jfi_list  = [], [], []

    print("\n--- Slot 0 (inicial) ---")
    print(f"User rates: {user_rates}")
    print(f"SNRs: {snr_prbs}")
    print(f"PRBs con jamming: {np.where(mask)[0]}")

    # Asignación inicial (usando los valores fijos)
    rr_assign  = rr_scheduler.schedule()
    max_assign = max_scheduler.schedule()
    pf_assign  = pf_scheduler.schedule()  

    # Throughput inicial
    rr_tput  = np.zeros(num_users)
    max_tput = np.zeros(num_users)
    pf_tput  = np.zeros(num_users)        
    se = se_from_snr_db(snr_prbs)  # (U,P)

    for u in range(num_users):
        rr_tput[u]  = se[u, rr_assign[u]].sum()   if rr_assign[u]  else 0.0
        max_tput[u] = se[u, max_assign[u]].sum()  if max_assign[u] else 0.0
        pf_tput[u]  = se[u, pf_assign[u]].sum()   if pf_assign[u]  else 0.0  

    rr_jfi  = jain_index(rr_tput)
    max_jfi = jain_index(max_tput)
    pf_jfi  = jain_index(pf_tput)  

    rr_mean_tput.append(rr_tput.sum()  / num_users)
    max_mean_tput.append(max_tput.sum()/ num_users)
    pf_mean_tput.append(pf_tput.sum()  / num_users)

    rr_jfi_list.append(jain_index(rr_tput))
    max_jfi_list.append(jain_index(max_tput))
    pf_jfi_list.append(jain_index(pf_tput))

    print(f"[RR]  Jain fairness index: {rr_jfi:.3f}")
    print(f"[MAX] Jain fairness index: {max_jfi:.3f}")
    print(f"[PF]  Jain fairness index: {pf_jfi:.3f}")  

    print("\n[RR] Asignación de PRBs a usuarios:")
    for u, prbs in rr_assign.items():
        print(f"  Usuario {u}: {list(map(int, prbs))}")
    print(f"[RR] SE total por usuario: {np.round(rr_tput, 3)} | Total: {rr_tput.sum():.3f}")

    print("\n[MAX] Asignación de PRBs a usuarios:")
    for u, prbs in max_assign.items():
        print(f"  Usuario {u}: {list(map(int, prbs))}")
    print(f"[MAX] SE total por usuario: {np.round(max_tput, 3)} | Total: {max_tput.sum():.3f}")

    print("\n[PF] Asignación de PRBs a usuarios:")  # >>> PF
    for u, prbs in pf_assign.items():               # >>> PF
        print(f"  Usuario {u}: {list(map(int, prbs))}")  # >>> PF
    print(f"[PF] SE total por usuario: {np.round(pf_tput, 3)} | Total: {pf_tput.sum():.3f}")  # >>> PF

    # --- Bucle principal (slots 1...N) ---
    for slot in range(n_slots):
        # Simulamos cambios aleatorios en SNR y tasas 
        user_rates = np.random.randint(5, 20, size=num_users)
        snr_prbs = np.random.randint(5, 30, size=(num_users, num_prbs))
        jamming_mask = mask

        # Validación
        assert len(jamming_mask) == num_prbs, "La máscara de jamming debe tener longitud = num_prbs"
        if snr_prbs.ndim == 1:
            assert len(snr_prbs) == num_prbs, "snr_prbs 1D debe tener longitud = num_prbs"
        elif snr_prbs.ndim == 2:
            assert snr_prbs.shape == (num_users, num_prbs), "snr_prbs 2D debe ser (num_users, num_prbs)"

        # Actualizamos parámetros del scheduler para este slot
        rr_scheduler.update_params(jamming_mask, num_users, user_rates, snr_prbs)
        max_scheduler.update_params(jamming_mask, num_users, user_rates, snr_prbs)
        pf_scheduler.update_params(jamming_mask, num_users, user_rates, snr_prbs) 

        print(f"\n--- Slot {slot + 1} ---")
        print(f"User rates: {user_rates}")
        print(f"SNRs: {snr_prbs}")
        print(f"PRBs con jamming: {np.where(jamming_mask)[0]}")

        # Asignación
        rr_assign  = rr_scheduler.schedule()
        max_assign = max_scheduler.schedule()
        pf_assign  = pf_scheduler.schedule()  

        # Throughput estimado por usuario
        rr_tput  = np.zeros(num_users)
        max_tput = np.zeros(num_users)
        pf_tput  = np.zeros(num_users)  
        se = se_from_snr_db(snr_prbs)

        for u in range(num_users):
            rr_tput[u]  = se[u, rr_assign[u]].sum()   if rr_assign[u]  else 0.0
            max_tput[u] = se[u, max_assign[u]].sum()  if max_assign[u] else 0.0
            pf_tput[u]  = se[u, pf_assign[u]].sum()   if pf_assign[u]  else 0.0  

        # Fairness
        rr_jfi  = jain_index(rr_tput)
        max_jfi = jain_index(max_tput)
        pf_jfi  = jain_index(pf_tput)  

        # Guardar métricas por slot
        rr_mean_tput.append(rr_tput.sum()  / num_users)
        max_mean_tput.append(max_tput.sum()/ num_users)
        pf_mean_tput.append(pf_tput.sum()  / num_users)

        rr_jfi_list.append(jain_index(rr_tput))
        max_jfi_list.append(jain_index(max_tput))
        pf_jfi_list.append(jain_index(pf_tput))

        print(f"[RR]  Jain fairness index: {rr_jfi:.3f}")
        print(f"[MAX] Jain fairness index: {max_jfi:.3f}")
        print(f"[PF]  Jain fairness index: {pf_jfi:.3f}")  

        # Impresión
        print("\n[RR] Asignación de PRBs a usuarios:")
        for u, prbs in rr_assign.items():
            print(f"  Usuario {u}: {list(map(int, prbs))}")
        print(f"[RR] SE total por usuario: {np.round(rr_tput, 3)} | Total: {rr_tput.sum():.3f}")

        print("\n[MAX] Asignación de PRBs a usuarios:")
        for u, prbs in max_assign.items():
            print(f"  Usuario {u}: {list(map(int, prbs))}")
        print(f"[MAX] SE total por usuario: {np.round(max_tput, 3)} | Total: {max_tput.sum():.3f}")

        print("\n[PF] Asignación de PRBs a usuarios:")  
        for u, prbs in pf_assign.items():               
            print(f"  Usuario {u}: {list(map(int, prbs))}")  
        print(f"[PF] SE total por usuario: {np.round(pf_tput, 3)} | Total: {pf_tput.sum():.3f}")  

    slots = np.arange(len(rr_mean_tput))  # incluye Slot 0
    save_scheduler_plots(slots,
                        rr_mean_tput, max_mean_tput, pf_mean_tput,
                        rr_jfi_list,  max_jfi_list,  pf_jfi_list,
                        images_path, filename="scheduler_metrics.png")

    print("\nSimulación completada.")
