#!/usr/bin/env python3
"""Generates a waveform and transmits it continuously through a USRP."""

import os
import signal
import time
import sys

import numpy as np
import uhd


def env(name, default=None, cast=str):
    value = os.environ.get(name)
    if not value:
        if default is None:
            sys.exit(f"[jam_waveform] Missing required environment variable: {name}")
        value = default
    return cast(value)


def build_buffer(waveform, n, samp_rate, amplitude, wave_freq, wave2_freq):
    t = np.arange(n) / samp_rate
    if waveform == "gaussian":
        buf = np.random.normal(0, 1, n) + 1j * np.random.normal(0, 1, n)
        buf *= amplitude / np.sqrt(2)
    elif waveform == "uniform":
        buf = np.random.uniform(-1, 1, n) + 1j * np.random.uniform(-1, 1, n)
        buf *= amplitude
    elif waveform == "const":
        buf = np.full(n, amplitude, dtype=np.complex128)
    elif waveform == "sine":
        buf = amplitude * np.exp(2j * np.pi * wave_freq * t)
    elif waveform == "2tone":
        buf = (amplitude / 2) * (
            np.exp(2j * np.pi * wave_freq * t) + np.exp(2j * np.pi * wave2_freq * t)
        )
    elif waveform == "sweep":
        span = wave_freq if wave_freq else samp_rate / 4
        instant_freq = np.linspace(-span, span, n)
        phase = 2 * np.pi * np.cumsum(instant_freq) / samp_rate
        buf = amplitude * np.exp(1j * phase)
    else:
        sys.exit(f"[jam_waveform] Unknown WAVEFORM='{waveform}'")
    return buf.astype(np.complex64)


def main():
    usrp_args = env("USRP_ARGS")
    freq = env("FREQ", cast=float)
    samp_rate = env("SAMP_RATE", "40e6", float)
    gain = env("GAIN", "60", float)
    amplitude = env("AMPLITUDE", "0.8", float)
    antenna = env("ANTENNA", "TX/RX")
    waveform = env("WAVEFORM", "gaussian")
    wave_freq = env("WAVEFORM_FREQ", "0", float)
    wave2_freq = float(os.environ.get("WAVEFORM2_FREQ") or 0.0)
    # Seconds of samples pre-generated and looped, rather than regenerated
    # every call -- regenerating tens of millions of random samples per
    # second in Python can't keep up with high sample rates and causes
    # underruns. A longer buffer means less audible/visible periodicity.
    buffer_seconds = env("BUFFER_SECONDS", "1.0", float)
    # Ciclo de trabajo. Se aplica DENTRO del bucle de transmision, conmutando el
    # buffer por ceros, en vez de matar y relanzar el proceso: el B210 tarda ~2.9 s
    # en inicializarse, asi que reiniciandolo no se pueden generar periodos ON por
    # debajo de ese tiempo -- con ON_SECONDS=2 el proceso moria antes de emitir.
    on_seconds = env("ON_SECONDS", "0", float)
    off_seconds = env("OFF_SECONDS", "0", float)
    period = on_seconds + off_seconds

    usrp = uhd.usrp.MultiUSRP(usrp_args)
    usrp.set_tx_rate(samp_rate)
    usrp.set_tx_freq(uhd.types.TuneRequest(freq))
    usrp.set_tx_gain(gain)
    usrp.set_tx_antenna(antenna)

    streamer = usrp.get_tx_stream(uhd.usrp.StreamArgs("fc32", "sc16"))

    n = max(int(samp_rate * buffer_seconds), 1000)
    buf = build_buffer(waveform, n, samp_rate, amplitude, wave_freq, wave2_freq)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    print(
        f"[jam_waveform] {waveform} @ {freq / 1e6:.3f} MHz, "
        f"{samp_rate / 1e6:.3f} Msps, gain={gain} dB, ampl={amplitude}",
        flush=True,
    )

    if period > 0:
        print(
            f"[jam_waveform] duty cycle {on_seconds:g}s ON / {off_seconds:g}s OFF",
            flush=True,
        )

    # El buffer se envia por trozos para poder conmutar ON/OFF con resolucion fina:
    # enviandolo entero solo se podria conmutar cada BUFFER_SECONDS (1 s por
    # defecto), y lo que interesa probar son pulsos mas cortos que la ventana de
    # analisis del detector.
    chunk = max(int(samp_rate * 0.01), 1024)          # ~10 ms
    zeros = np.zeros(chunk, dtype=np.complex64)

    metadata = uhd.types.TXMetadata()
    metadata.start_of_burst = True
    metadata.end_of_burst = False
    pos = 0
    t0 = time.monotonic()
    emitting = True
    while not stop["flag"]:
        if period > 0:
            now_on = ((time.monotonic() - t0) % period) < on_seconds
            if now_on != emitting:
                print(f"[jam_waveform] {'ON' if now_on else 'OFF'}", flush=True)
                emitting = now_on
        if emitting:
            end = min(pos + chunk, len(buf))
            out = buf[pos:end]
            pos = 0 if end >= len(buf) else end
        else:
            # Ceros en vez de parar el flujo: mantiene el streamer vivo y sin
            # underruns. Queda la fuga del oscilador local, asi que el OFF no es
            # un silencio perfecto, pero si una caida de decenas de dB.
            out = zeros
        streamer.send(out, metadata)
        metadata.start_of_burst = False

    metadata.end_of_burst = True
    streamer.send(np.zeros(1, dtype=np.complex64), metadata)
    print("[jam_waveform] Stopped", flush=True)


if __name__ == "__main__":
    main()
