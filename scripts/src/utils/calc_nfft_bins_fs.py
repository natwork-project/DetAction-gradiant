def bins_per_prb(fs: float, nfft: int, scs_hz: float) -> float:
    df = fs / nfft
    return (12.0 * scs_hz) / df

def nfft_for_target_bins(fs: float, scs_hz: float, target_bins: int) -> int:
    # NFFT = target_bins * fs / (12*SCS)
    return int(round(target_bins * fs / (12.0 * scs_hz)))

def fs_for_target_bins(nfft: int, scs_hz: float, target_bins: int) -> float:
    # fs = target_bins * 12*SCS / NFFT
    return target_bins * (12.0 * scs_hz) / nfft

# Ejemplos:
# 1) Con fs=34.56e6, SCS=15k, ¿qué NFFT da 8192 bins/PRB?
#    NFFT = ~1_572_864 (exacto)
# 2) Con NFFT=1_572_864 y SCS=15k, ¿qué fs necesito para 8192?
#    fs = 34.56e6
# 3) ¿Cuántos bins/PRB tengo con tu config?
#    bins_per_prb(34.56e6, 1_572_864, 15e3) -> 8192.0
