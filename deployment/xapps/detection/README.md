# detaction-xapp - detector de jamming por PRB

Recibe IQ por ZMQ, decide si hay jamming y en qué PRB, y publica el veredicto en
JSON para la xApp handover

## Estructura

```
detaction/
  config.py      parámetros de rejilla, normalización y punto de operación
  preprocess.py  IQ -> ventanas STFT -> fragmentos de 1 PRB
  model.py       arquitectura, para cargar .pth y exportar a ONNX
  detector.py    main
  message.py     el mensaje que se publica
xapp_detection.py  la xApp: ZMQ -> detector -> ZMQ
tools/             comprobaciones de paridad
models/            best_model.pth y mean_var_step_1.0.json
```

## Despliegue

Con `deployment/ue` ya levantado, y el flowgraph publicando IQ en
`tcp://0.0.0.0:5555`:

```bash
docker compose up --build
```

## El mensaje

Uno por ciclo de decisión (~4 s), **siempre**, aunque no haya nada que reportar.
Se publica por ZMQ PUB en el 5556; el suscriptor va con prefijo vacío.

```json
{
  "status": "ok",              // ok | no_signal | error
  "handover": true,            // la accion, para la xApp de traspaso
  "jammed": true,
  "n_prb_jammed": 19,
  "prb_first": 17, "prb_last": 35,
  "center_freq_hz": 3.9e9, "bandwidth_hz": 6840000,
  "severity": 0.362,           // pico de la fraccion de votos, 0..1
  "vote_fraction": [...],      // 51 valores: la evidencia en crudo
  "prb_mask": [...],
  "timestamp": ..., "n_windows": 65, "seconds_analysed": 1.48,
  "sample_rate_hz": 23040000.0, "tuner_freq_hz": 3.9e9,
  "vote_threshold": 0.2, "model_run": "9dcfc310", "detail": ""
}
```

## Punto de operación

Parametros ajustables: Umbral por fragmento 0.44, umbral de votos 0.20. Un PRB se marca si su fracción de votos supera el segundo; `jammed` es que se marque alguno.

El detector descarta las ventanas en las que el canal está vacío (margen mínimo de
11 dB sobre la banda de guarda, en al menos el 50 % de las ventanas).

## Modelo

`best_model.pth`, MLflow `9dcfc310`, AUC 0.9493. Informe completo en
`Data_DetAction_Lab/LAST_TEST/report/`.
