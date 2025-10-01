import numpy as np
import os, json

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



class OptimizedScheduler(Scheduler):
    def schedule(self, users, prb_quality):
        # Implementación más compleja
        pass

if __name__ == "__main__":

    #1 - CARGAR OUTPUT DE INFERENCIA
    # Ruta a los metadatos de inferencia
    infer_meta_path = "./NATWORK/scripts/results/INFER_20251001_120523/metadata.json"

    with open(infer_meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mask_path  = meta["arrays"]["mask_path"]
    probs_path = meta["arrays"]["probs_path"]  # opcional, por ahora no lo usamos

    mask = np.load(mask_path).astype(bool)     # (P,) True=jamming
    # probs = np.load(probs_path).astype(np.float32)  # (P,) opcional (futuro)

    P = mask.shape[0]

    # 2) Parámetros de ejemplo para probar scheduling
    num_prbs = P
    num_users = 3
    n_slots = 5

    # Inicialización fija para el primer slot
    user_rates = np.array([8, 15, 6])
    snr_prbs = np.random.randint(5, 30, size=num_prbs)

    scheduler = SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs)

    for slot in range(n_slots):
        # Simulamos cambios aleatorios en SNR y tasas
        user_rates = np.random.randint(5, 20, size=num_users)
        snr_prbs = np.random.randint(5, 30, size=num_prbs)
        jamming_mask = mask

        #Validación
        assert len(jamming_mask) == num_prbs, "La máscara de jamming debe tener longitud = num_prbs"
        if snr_prbs.ndim == 1:
            assert len(snr_prbs) == num_prbs, "snr_prbs 1D debe tener longitud = num_prbs"
        elif snr_prbs.ndim == 2:
            assert snr_prbs.shape[1] == num_prbs, "snr_prbs 2D debe ser (num_users, num_prbs)"


        # Actualizamos parámetros del scheduler para este slot
        scheduler.update_params(jamming_mask, num_users, user_rates, snr_prbs)

        print(f"\n--- Slot {slot + 1} ---")
        print(f"User rates: {user_rates}")
        print(f"SNRs: {snr_prbs}")
        print(f"PRBs con jamming: {np.where(jamming_mask)[0]}")

        # Asignación
        assignments = scheduler.schedule()

        print("Asignación de PRBs a usuarios:")
        for user, prbs in assignments.items():
            prb_list = [int(x) for x in prbs]
            print(f"  Usuario {user}: PRBs asignados -> {prb_list}")

    print("\nSimulación completada.")
