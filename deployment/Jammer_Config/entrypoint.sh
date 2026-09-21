#!/usr/bin/env bash
#
# Thin wrapper around jam_waveform.py (a small python3-uhd script) driven
# entirely by environment variables (see config.env). uhd_siggen is not
# shipped by this UHD version's Ettus PPA package, and its replacement
# (tx_waveforms) has no noise-waveform support, hence the custom script.
# Supports either continuous jamming or a real wall-clock ON/OFF duty cycle
# (ON_SECONDS/OFF_SECONDS), unlike sample-count based timing.
set -euo pipefail

: "${USRP_ARGS:?Set USRP_ARGS, e.g. type=b200 or serial=XXXXXXX}"
: "${FREQ:?Set FREQ in Hz, e.g. 1747500000}"

WAVEFORM="${WAVEFORM:-gaussian}"
ON_SECONDS="${ON_SECONDS:-0}"           # 0 = continuous jamming (no duty cycling)
OFF_SECONDS="${OFF_SECONDS:-0}"

case "$WAVEFORM" in
    gaussian|uniform|const|sine|sweep|2tone) ;;
    *)
        echo "[jammer] Unknown WAVEFORM='${WAVEFORM}' (expected gaussian|uniform|const|sine|sweep|2tone)" >&2
        exit 1
        ;;
esac

CMD=(python3 /opt/jammer/jam_waveform.py)

log() { echo "[jammer] $*"; }

# El ciclo de trabajo lo aplica jam_waveform.py dentro de su bucle de transmision,
# que recibe ON_SECONDS/OFF_SECONDS por entorno. Antes se hacia aqui matando y
# relanzando el proceso en cada pasada, pero el B210 tarda ~2.9 s en inicializarse:
# con ON_SECONDS por debajo de eso el proceso moria antes de llegar a emitir, y el
# jamming pulsado corto era sencillamente intesteable.
if [[ "${ON_SECONDS}" == "0" ]]; then
    log "Continuous jamming: ${CMD[*]}"
else
    log "Periodic jamming: ${ON_SECONDS}s ON / ${OFF_SECONDS}s OFF -- ${CMD[*]}"
fi

exec "${CMD[@]}"
