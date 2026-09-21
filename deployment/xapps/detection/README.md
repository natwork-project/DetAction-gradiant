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

Uno por ciclo de decisión (~2,3 s de media), **siempre**, aunque no haya nada que
reportar. Se publica por ZMQ PUB en el 5556; el suscriptor va con prefijo vacío.

La captura va solapada con el cálculo en un hilo aparte, de forma que el ciclo
siguiente no espera a rellenar la ventana. Se desactiva con `--no-pipeline`, que
devuelve el comportamiento en serie y añade un tiempo muerto igual a `--seconds`
en cada ciclo.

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

## Cuando sale `no_signal` con trafico en marcha

`no_signal` no es "no llegan muestras" —si no llegara IQ no se publicaria nada—
sino que la puerta de senal presente ha descartado las ventanas. Para ver por que,
la sonda mide sobre el mismo flujo lo mismo que mide la puerta:

```bash
docker exec -it detaction_xapp python tools/probe_channel.py --seconds 2
```

Da la tasa de muestreo real del emisor (delata un `--sr` desajustado respecto al
`samp_rate` del flowgraph), el nivel en dBFS, el margen canal/guarda ventana a
ventana, un barrido de bandas de guarda alternativas y el perfil espectral.

El orden para interpretarlo:

1. **Tasa medida distinta del `--sr`.** El detector remuestrea con la razon
   equivocada y la guarda deja de caer donde se calibro. Se arregla igualando los
   dos numeros, no tocando la puerta.
2. **Margen por debajo de ~5 dB en todas las guardas medibles.** El canal esta
   vacio de verdad: es cadena de radio (frecuencia central, atenuaciones del RF
   matrix, antena, cableado), no detector.
3. **Margen intermedio y una guarda alternativa mucho mejor.** La guarda actual
   esta midiendo la banda de rechazo del filtro en vez de ruido. Cuidado: por
   encima de la Nyquist de la fuente el margen sale inflado y no significa nada;
   el barrido lo marca.

La puerta se puede mover sin reentrenar —no cambia lo que ve la red, solo que
ventanas se analizan— con los mismos valores en la sonda y en la xApp:

```bash
python xapp_detection.py ... --guard 9.3e6 10.0e6 --margin-db 11 --min-frac 0.5
```

El cociente canal/guarda se queda ciego ante un jammer ancho desplazado, que sube
las dos zonas a la vez. Para eso está el segundo criterio, en OR con el anterior:
potencia absoluta en el canal por encima del suelo de ruido. El suelo se mide una
vez con la celda parada —`tools/probe_channel.py` lo imprime— y hay que rehacerlo
si cambia la ganancia del USRP o la atenuación de la matriz RF:

```bash
python xapp_detection.py ... --noise-floor -55.6 --abs-margin 20
```

`--no-gate` la desactiva entera, y solo sirve para depurar: sin ella, con la celda
en reposo salen 28 PRB marcados con severidad 1.000. No es el espurio de continua
—anular su bin o excluir el PRB central no cambia nada—, sino que el modelo es
exactamente invariante a escala: `norm_window_relative` divide cada ventana por la
mediana de potencia de sus PRB, así que el ruido del receptor amplificado es
indistinguible de una señal real. Por eso la puerta es estructuralmente necesaria.

## Modelo

`best_model.pth`, MLflow `9dcfc310`, AUC 0.9493. Informe completo en
`Data_DetAction_Lab/LAST_TEST/report/`.
