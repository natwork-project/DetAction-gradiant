# detaction-xapp — detector de jamming, paquete autónomo

Inferencia del detector de jamming por PRB, extraída del entorno de entrenamiento para
poder desplegarse por su cuenta, sin arrastrar MongoDB, scikit-learn ni matplotlib —que
`infer_prb_jamming.py` importa de forma transitiva y no necesita para nada.

Contiene dos cosas: el **paquete de inferencia** (`detaction/`), verificado contra los
resultados de la validación de laboratorio, y la **xApp** (`xapp_detection.py`) que lo
alimenta por ZMQ y publica el veredicto para la xApp de traspaso.

Se despliega en **kratos**, junto al receptor USRP, para que el flujo de IQ no cruce la
red.

## Estructura

```
deployment/xapps/detection/
Dockerfile  docker-compose.yaml
detaction/
  config.py      parámetros de la rejilla, normalización y punto de operación
  preprocess.py  IQ -> ventanas STFT -> fragmentos de 1 PRB  (numpy + scipy)
  model.py       arquitectura, solo para cargar .pth y exportar a ONNX
  detector.py    la tubería completa, con motor torch u onnx
  message.py     el mensaje que se publica: accion, resumen y evidencia
xapp_detection.py  la xApp: ZMQ -> detector -> ZMQ
tools/
  check_preprocess_parity.py el preprocesado portado frente al original
  check_parity.py            el detector completo frente a los resultados de referencia
models/     best_model.pth y mean_var_step_1.0.json
```

## Despliegue

Igual que el resto del banco de pruebas, con docker. **El compose de `deployment/ue`
tiene que estar levantado antes**: la xApp se une a su red para alcanzar al sniffer.

```bash
cd deployment/xapps/detection
docker compose up --build
```

La primera construccion tarda unos minutos porque instala PyTorch (~750 MB en su
variante de solo CPU). El codigo y el modelo se montan por volumen, asi que despues
basta con `docker compose restart` para recoger un cambio.

Los parametros de arranque estan en el `command` del compose. Para probar otra
configuracion sin editarlo:

```bash
docker compose run --rm detection python xapp_detection.py --sub ... --seconds 3
```

### Sin docker

```bash
pip install -r requirements-runtime.txt      # numpy, scipy, pyzmq, torch
python xapp_detection.py --sub tcp://127.0.0.1:5555 --pub tcp://0.0.0.0:5556
```

El modelo (`models/best_model.pth`, 43 KB) y sus estadísticas de normalización van
versionados, así que no hay nada que descargar: el despliegue es clonar e instalar.

**Alternativa ligera.** PyTorch son 750 MB frente a los 58 de onnxruntime, y
`detector.py` acepta `backend="onnx"`. La herramienta de exportación no se versiona
aquí; si algún día hiciera falta una imagen ligera o retomar la vía del acelerador, hay
que escribir el `torch.onnx.export` correspondiente. Ambos motores dieron resultados
idénticos cuando se comprobó.

## Puesta en marcha

### Sobre los dos ficheros de `models/`

`best_model.pth` son los pesos. `mean_var_step_1.0.json` son la media y la desviación del
conjunto de entrenamiento, y **es igual de imprescindible**: la configuración tiene
`norm_fragments` activo, así que a cada fragmento se le aplica un z-score con esos
valores. Sin ese fichero el modelo recibe datos en otra escala y **devuelve resultados
plausibles pero equivocados** — el peor tipo de fallo. El paquete se niega a arrancar si
falta.

Ambos proceden del run de MLflow `9dcfc310`, donde `train.py` los sube como artefactos.

### Comprobar la paridad

Si se toca algo del camino de inferencia, hay que volver a pasar estas dos pruebas.
Primero el preprocesado, que no necesita ni pesos ni GPU:

```bash
python tools/check_preprocess_parity.py --repo /ruta/COM-NATWORK-PR-01531-DetAction
```

Y después el detector completo, contra los resultados guardados de la validación:

```bash
python tools/check_parity.py \
    --model models/best_model.pth --backend torch \
    --stats models/mean_var_step_1.0.json \
    --captures  /ruta/Data_DetAction_Lab/UPLOAD_D2 \
    --reference /ruta/Data_DetAction_Lab/report_infer_d2
```

Debe reproducir las 51 probabilidades por PRB de cada captura. **Mientras esto no pase,
no tiene sentido montar nada de streaming**: un fallo posterior sería imposible de
atribuir a una capa o a la otra.

Si `--backend torch` supera la prueba y `--backend onnx` no, el problema está en la
exportación y no en el portado.

## Uso

```python
from detaction import JammingDetector, DetectorConfig, FragmentStats
from detaction.preprocess import load_iq

det = JammingDetector(
    "models/best_model.pth",
    stats=FragmentStats.from_json("models/mean_var_step_1.0.json"),
    backend="torch",
)

res = det.run(load_iq("captura.cfile"), sample_rate_hz=20e6)

res.jammed          # True si algún PRB supera el umbral
res.mask            # (51,) bool, qué PRB están comprometidos
res.vote_fraction   # (51,) fracción de ventanas que votan jamming
res.band_edges()    # (primero, último) PRB marcado
```

## Modo continuo (xApp)

`xapp_detection.py` recibe IQ por ZMQ, acumula el tiempo de senal configurado, pasa el
detector y publica el resultado.

La fuente es el flowgraph del sniffer. `capt_UL.grc` tiene hoy la cadena
`USRP -> selector -> file sink`; para alimentar la xApp hay que anadir un bloque
**ZMQ PUB Sink** como salida mas del selector, escuchando en `tcp://0.0.0.0:5555`.
Debe ser `0.0.0.0` y no `127.0.0.1`: con esta ultima solo seria accesible dentro del
propio contenedor del sniffer.

Por defecto la xApp analiza **sin solape**, que es lo correcto en flujo continuo. El
solape del 75 % es la configuracion del analisis offline —pensada para exprimir
capturas de 0.1 s— y en streaming cuadruplica el coste sin cambiar el veredicto. Se
puede forzar con `--overlap` para comparar.

**Patron de mensajeria.** SUB a la entrada y PUB a la salida, y en ambos casos a
proposito: con PULL un detector lento bloquearia al emisor, y bloquear a GNU Radio con
un USRP conectado provoca perdida de muestras. Con SUB se descartan mensajes cuando no
se llega, que aqui es correcto — la interferencia persiste, asi que analizar una
fraccion del flujo da la misma respuesta y protege la captura.

### Coste de calculo

Medido sobre 1.5 s de senal, en una CPU de ocho nucleos:

| configuracion | calculo | frente a tiempo real |
|---|---|---|
| Fuente a 20 Msps, solape 75 % | 12.0 s | x0.13 |
| Fuente a 23.04 Msps, solape 75 % | 9.7 s | x0.15 |
| **Fuente a 23.04 Msps, sin solape** | **2.5 s** | **x0.60** |

Dos decisiones explican el salto, y conviene entender por que:

- **Entregar la senal ya a 23.04 Msps.** Evita el remuestreo 144/125, que por si solo
  consume un nucleo entero. Es un parametro de la fuente.
- **Quitar el solape (`hop = nfft`).** El 75 % era un recurso para exprimir capturas de
  0.1 s en el analisis offline. En flujo continuo no aporta: las ventanas solapadas
  estan correlacionadas, asi que dan menos informacion independiente de la que parece,
  y cuadruplican el coste. El veredicto no cambia — medido: PRB 17-35 con solape frente
  a 17-36 sin el.

Aun asi queda en x0.60, es decir, **no llega a tiempo real en una CPU**. Reparto del
coste: STFT 62 %, modelo 32 %, normalizacion 6 %. Las FFT ya van por lotes con
`scipy.fft` y todos los nucleos, que dio un factor 3.

Opciones para cerrar la brecha, si hiciera falta:

1. **Analizar por rafagas.** Con x0.60 se analiza el 60 % del flujo y se decide cada
   ~2.5 s. Para detectar una interferencia que persiste es perfectamente valido, y es
   lo que hace el codigo tal cual esta.
2. **GPU.** Tanto la FFT como el modelo son triviales en GPU; ambos motores aceptan
   `--device cuda`.

### Latencia

Con ventanas de 22.8 ms sin solape, reunir las ~65 ventanas de 1.5 s de senal, mas 2.5 s
de calculo, dan una **decision cada 4 s aproximadamente**. Para alimentar una decision de
traspaso es holgado.

### Transporte

A 23.04 Msps en `complex64` son ~184 MB/s. Sobre localhost no hay problema; sobre red
conviene enviar `int16` (la mitad) o colocar la xApp junto al receptor. **El receptor
USRP esta en kratos** (`deployment/ue/`), asi que ahi es donde tiene sentido desplegar
ambas xApps para que el flujo de IQ no cruce la red.

## Condicion de senal presente

El detector no evalua ventanas en las que el canal esta vacio. Sin esta condicion, con
la celda en reposo el espurio de continua del receptor —que sobresale 18 dB del ruido
cuando no hay 5G que lo tape— se clasifica como jamming: es un tono real, y el modelo
esta entrenado para detectar tonos.

Se descarto **enmascarar el bin de continua**, que era la solucion evidente, porque
dejaria al sistema ciego ante un jammer de tono continuo centrado — que es un ataque
real y de los mas simples de montar. En su lugar se exige que la potencia dentro del
canal supere a la de la banda de guarda por `signal_margin_db`, y que eso ocurra en al
menos `min_valid_fraction` de las ventanas.

Medido sobre las capturas de validacion:

| situacion | margen canal/guarda | ventanas validas | resultado |
|---|---|---|---|
| Trafico real | 31 dB | 95-100 % | se evalua |
| Jammer, con o sin trafico | 15-28 dB | 100 % | se evalua |
| Solo senalizacion | 6 dB (rafagas de 17) | 19 % | sin senal |
| Celda en reposo | 6 dB | 0 % | sin senal |

Un jammer real con la celda ociosa **si se detecta**, porque sube la potencia del canal;
el espurio, al ocupar un solo bin de 524 288, no mueve la media. La comprobacion clave:
`jam_const` —el jammer de tono continuo, situado exactamente en continua— se detecta con
certeza 1.000.

## El mensaje

Se publica uno por ciclo de decisión, **siempre**, incluso cuando no hay nada: si solo se
emitiera al detectar, el consumidor no podría distinguir «no hay jamming» de «el detector
se ha caído».

```json
{
  "status": "ok",              // ok | no_signal | error
  "handover": true,            // la accion, para la xApp de traspaso
  "jammed": true,
  "n_prb_jammed": 19,
  "prb_first": 17, "prb_last": 35,
  "center_freq_hz": 3.9e9, "bandwidth_hz": 6840000,
  "severity": 0.362,           // pico de la fraccion de votos
  "vote_fraction": [...],      // 51 valores: la evidencia en crudo
  "prb_mask": [...],
  "timestamp": ..., "n_windows": 65, "seconds_analysed": 1.48,
  "model_run": "9dcfc310"
}
```

Lleva tres capas a propósito: la **acción** (traspasar o no), el **resumen** (dónde y con
qué severidad) y la **evidencia** (las 51 fracciones de voto). Publicar la evidencia
permite que el consumidor aplique su propia política sin volver a pasar el modelo, y
publicar la acción por separado evita que cada consumidor reimplemente el criterio.

El `model_run` es el identificador de MLflow. Cuesta nada y significa que, ante un
resultado dudoso dentro de seis meses, se puede saber exactamente qué modelo lo produjo.

## Punto de operación

| parámetro | valor | por qué |
|---|---|---|
| Umbral por fragmento | 0.44 | óptimo de F1 en la validación sintética |
| Umbral de votos | **0.20** | 43 % de margen sobre la peor captura limpia |

Se descartó 0.15, que detecta 1.1 dB más abajo, porque deja solo un 7 % de margen sobre
**un único máximo observado en cinco capturas**. Con esa muestra no se puede justificar
tanta estrechez, y el coste de equivocarse es asimétrico: una falsa alarma dispara un
traspaso innecesario, mientras que no ver un jammer 1 dB por debajo del límite apenas
tiene consecuencias. Bajarlo más adelante, con más capturas limpias, será una decisión
con respaldo.

## Pendiente

- **Interfaz con la xApp de traspaso.** Hoy se publica JSON por ZMQ. Si acaba pasando por
  el RIC, el formato lo manda la interfaz E2 y esto iría dentro del *payload*.
- **La xApp de extracción.** Probablemente no necesita codigo nuevo: `capt_UL.grc` ya
  tiene la cadena `USRP -> selector -> file sink`, y GNU Radio trae un bloque ZMQ PUB
  Sink que se añade como una salida más del selector que ya existe.

## Procedencia

Modelo `best_model.pth`, MLflow `9dcfc310`. AUC 0.9493 en validación sintética. Validado
en el laboratorio ORAN los días 29 y 30 de julio de 2026 sobre 28 capturas propias:
precisión y especificidad 1.000 en todo el rango medido, seis de seis formas de onda
detectadas, umbral de detección entre +0.8 y +1.9 dB de relación jammer/señal. El
informe completo está en `Data_DetAction_Lab/LAST_TEST/report/`.
