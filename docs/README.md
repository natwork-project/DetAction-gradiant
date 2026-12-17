# Deployment of DetAction network

## Main directory
The directory to run the deployment is ./deployment/

## Organization
Bring the pieces up in this order — each one depends on the previous:

1. `rf-matrix/` — attenuations
2. `network/` — 5G core and gNB (ALEX)
3. `ue/` — UE and sniffer (KRATOS). Creates the `ue_default` network
4. Quectel — attach the modem, generate traffic (KRATOS)
5. `xapps/detection/` — joins `ue_default`, so `ue/` must already be up (KRATOS)
6. `Jammer_Config/` — the stimulus, whenever you want to jam (GUYBRUSH)

## RF Matrix configuration
Configure attenuations:
```shell
cd rf-matrix/
./config_rf_matrix.sh
```

## Network deployment

Start containers (Terminal 1):
```shell
cd network/
docker compose up -d
```

SIM registration and AMF logs (Terminal 1):
```shell
cd core5g/
# run this right after the up: the modem attaches as soon as the gNB radiates,
# and if the SIMs are not in yet it gets reject [11] and has to be reset
./register_subscribers.sh
# needs a TTY: over a non-interactive SSH it fails silently and registers nothing
docker exec mongo mongo open5gs --quiet --eval 'db.subscribers.count()'   # must be 7
docker logs -f amf
```

To stop and remove the network (Terminal 1):
```
docker compose down -v
```

Any `down` wipes the subscribers: run `register_subscribers.sh` again after the
next `up`.

## UE and Sniffer deployment

Start containers (Terminal 1):
```shell
cd ue/
docker compose up -d
```

To stop and remove the containers (Terminal 1):
```
docker compose down -v
```

## Quectel

Configure Quectel (Terminal 1):
```shell
docker exec -it quectel_modem bash
cd python_at/
# the subscribers must be registered by now, or the AMF answers reject [11] and
# the modem stops searching. Recover with: poetry run python at_reset.py
poetry run python at_testbed_77.py
```

Connect the Quectel (Terminal 2):
```shell
docker exec -it quectel_modem bash
./start_quectel.sh
# wait for: udhcpc: lease of 10.45.0.25 obtained
```

The address is set unconditionally, so check the link before generating traffic:
```shell
docker exec quectel_modem ping -c3 -I wwan0 10.45.0.1
```

To generate UL traffic (Terminal 1)
```shell
iperf3 -c 10.45.0.1 -u -b 20M -t 60
```

See metric report in real time (Terminal 1):
```shell
poetry run python periodic_signal_quality5g.py
```

## Sniffer

Web Server (GNU Radio GUI):
- Go to http://10.100.0.9:6080/vnc.html with credentials
- You can open GNUradio and manage the USRP with the terminal as well
- GNUradio flowgraphs must be saved at app/gnuradio_files
- Open `capt_UL.grc` in GNU Radio Companion and press play: the flowgraph
  does not start with the container, and the xApp gets nothing until it runs

`capt_UL.grc` already carries the **ZMQ PUB Sink** the xApp feeds from, on
`tcp://0.0.0.0:5555`. It must be `0.0.0.0` and not `127.0.0.1`, or the xApp
container cannot reach it. It runs at 23.04 Msps (USRP master clock 46.08 MHz);
keep that in sync with `--sr` in the xApp compose.

## Jamming (B210, GUYBRUSH)

Build the image once (Terminal 1):
```shell
cd Jammer_Config/
./build.sh
```

Edit `config.env` (waveform, `FREQ`, `SAMP_RATE`, `GAIN`, duty cycle), then transmit:
```shell
./run.sh
```

Stop with `Ctrl-C`. See `Jammer_Config/README.md` for the parameters.

Reference configuration: `gaussian`, 3900 MHz, 10 Msps, gain 70, continuous.

## Detection xApp

Requires the `ue/` compose to be up: the xApp joins its network to reach the
sniffer by container name, and the flowgraph must already have the ZMQ PUB Sink.

Start the xApp (Terminal 1):
```shell
cd xapps/detection/
docker compose up -d --build
```

It publishes one JSON verdict per decision cycle on port **5556**, which is the
interface for the handover xApp. Follow the verdicts in real time:
```shell
docker logs -f detaction_xapp
```

The compose runs the ONNX model (`--backend onnx`). After retraining, regenerate
it with `tools/export_onnx.py` or the xApp keeps using the old weights silently.

With no UL traffic the verdict is `no_signal`. Start the iperf to get a
`sin jamming` baseline before switching the jammer on.

To stop and remove the xApp (Terminal 1):
```
docker compose down
```

See `xapps/detection/README.md` for more details.

## Handover (reAction)

The `reaction` container switches band on its own after `CONSECUTIVE` verdicts in
a row ask for a handover (2 by default), and then ignores further verdicts for
`GUARD_SECONDS` (45 by default). The guard is needed because the sniffer stays on
the old band and keeps reporting the jammer after the UE has already moved.
Follow it with `docker logs -f reaction`. To force it:
```shell
docker exec reaction /gnb/do_handover.sh
```

## License

Developed by Centro Tecnolóxico de Telecomunicacións de Galicia (GRADIANT) (c) 2026.

See the LICENSE file for further information.
