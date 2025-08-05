import numpy as np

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
        # Comprobación 1: Tamaño del jamming_mask
        if len(new_jamming_mask) != self.total_num_prbs:
            raise ValueError(f"El tamaño de 'jamming_mask' ({len(new_jamming_mask)}) debe ser igual a 'total_num_prbs' ({self.total_num_prbs})")
        # Comprobación 2: Tamaño de user_rates
        if len(new_user_rates) != new_num_users:
            raise ValueError(f"El tamaño de 'user_rates' ({len(new_user_rates)}) debe ser igual a 'num_users' ({new_num_users})")
        # Comprobación 3: Tamaño de snr_prbs
        if len(new_snr_prbs) != self.total_num_prbs:
            raise ValueError(f"El tamaño de 'snr_prbs' ({len(new_snr_prbs)}) debe ser igual a 'total_num_prbs' ({self.total_num_prbs})")
        # (Opcional) Comprobar que no hay más usuarios que PRBs
        if new_num_users > self.total_num_prbs:
            print("ADVERTENCIA: Hay más usuarios que PRBs disponibles.")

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
        # 1. Descartar PRBs jammeados
        available_prbs_idx = np.where(~self.jamming_mask)[0]  # Índices de PRBs no jammeados

        if len(available_prbs_idx) == 0:
            # No hay PRBs libres, no se puede asignar nada
            return {}

        # 2. Ordenar PRBs por SNR (mayor SNR primero)
        prb_snr = self.snr_prbs[available_prbs_idx]
        sorted_prbs = available_prbs_idx[np.argsort(prb_snr)[::-1]]  # Índices ordenados

        # 3. Ordenar usuarios por tasa demandada (mayor primero)
        sorted_users = np.argsort(self.user_rates)[::-1]

        # 4. Asignar PRBs a usuarios (Round Robin sobre usuarios ordenados)
        assignments = {user: [] for user in range(self.num_users)}

        for i, prb in enumerate(sorted_prbs):
            user = sorted_users[i % self.num_users]
            assignments[user].append(prb)

        return assignments  # Diccionario: usuario -> lista de PRBs asignados



class OptimizedScheduler(Scheduler):
    def schedule(self, users, prb_quality):
        # Implementación más compleja
        pass

if __name__ == "__main__":
    import numpy as np

    num_users = 3
    num_prbs = 6
    n_slots = 5

    # Inicialización fija para el primer slot
    user_rates = np.array([8, 15, 6])
    snr_prbs = np.array([10, 25, 8, 22, 14, 16])

    scheduler = SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs)

    for slot in range(n_slots):
        # Simulamos cambios aleatorios en SNR y tasas
        user_rates = np.random.randint(5, 20, size=num_users)
        snr_prbs = np.random.randint(5, 30, size=num_prbs)
        # Simulamos jamming: cada PRB tiene un 30% de probabilidad de estar jammeado
        jamming_mask = np.random.rand(num_prbs) < 0.3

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

        # Puedes pausar para ver cada slot
        # input("Pulsa Enter para el siguiente slot...")

    print("\nSimulación completada.")
